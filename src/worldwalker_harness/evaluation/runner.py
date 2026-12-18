from worldwalker_harness.source_identity import source_digest
import argparse
from contextlib import contextmanager, ExitStack
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import tempfile
from threading import BoundedSemaphore
import time
import uuid
from urllib.request import Request, ProxyHandler, build_opener
from worldwalker_harness.simulators.four_views import TOOL_VIEW_SETTINGS
from worldwalker_harness.evaluation.workspace import REPO, new_workspace, archive, sha256, prompt_template
from worldwalker_harness.evaluation.recovery import allocate_attempt, prepare_run, import_results, load_results
from worldwalker_harness.evaluation.model_gateway import model_gateway
from worldwalker_harness.evaluation.agent_models import DEFAULT_AGENT_PROFILE
from worldwalker_harness.evaluation.config import CONTROLLER_CONFIG, STRICT_ISOLATION, TOOL_SETTINGS
from worldwalker_harness.paths import ARTIFACTS
from worldwalker_harness.evaluation.in_place_recovery import RecoveryBackup, backup_retryable
from worldwalker_harness.evaluation.benchmarks import DATASETS, JOINT, OBJECTNAV, full_validation, vln_rows
DEFAULT_ARTIFACTS = ARTIFACTS
NODE = os.environ.get('VLN_NODE', 'node')

def request(url, token, data=None, *, timeout=15):
    headers = {'X-VLN-Batch-Token': token}
    if data is not None:
        data = json.dumps(data).encode()
        headers['Content-Type'] = 'application/json'
    with build_opener(ProxyHandler({})).open(Request(url, headers=headers, data=data), timeout=timeout) as response:
        return json.load(response)

def live_group(group):
    for file in Path('/proc').glob('[0-9]*/stat'):
        try:
            fields = file.read_text().rsplit(')', 1)[1].split()
            if int(fields[2]) == group and fields[0] != 'Z':
                return True
        except (OSError, ValueError, IndexError):
            continue
    return False

def stop(process):
    if process is None:
        return
    for sig, seconds in ((signal.SIGTERM, 5), (signal.SIGKILL, 5)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        deadline = time.monotonic() + seconds
        while live_group(process.pid) and time.monotonic() < deadline:
            process.poll()
            time.sleep(0.1)
        if not live_group(process.pid):
            break
    process.wait(timeout=5)
    if live_group(process.pid):
        raise RuntimeError('episode process group still writing after shutdown')

def finish_agent_exit(workspace, returncode, url, token):
    try:
        report = json.loads((workspace / '.runtime/agent-result.json').read_text())
    except (OSError, ValueError):
        return 'agent_exit_without_report'
    gateway_length_error = returncode == 1 and report.get('termination') == 'error' and (report.get('lastStopReason') == 'length')
    if returncode == 0 and report.get('termination') in ('length', 'context_length') or gateway_length_error:
        from worldwalker_harness.evaluation.model_failure import length_evidence, context_evidence, REASON, CONTEXT_REASON
        reason = CONTEXT_REASON if report['termination'] == 'context_length' else REASON
        sessions = list((workspace / '.runtime/sessions').glob('*.jsonl'))
        try:
            if len(sessions) != 1:
                raise ValueError('ambiguous agent session')
            evidence = (context_evidence if reason == CONTEXT_REASON else length_evidence)(workspace, sessions[0])
        except (OSError, ValueError, TypeError):
            return 'agent_context_length' if reason == CONTEXT_REASON else 'agent_length'
        request(url + '/batch-model-failure', token, {'reason': reason, 'evidence': evidence})
        return reason
    if returncode != 0 or report.get('termination') not in ('normal', 'tool_limit'):
        return 'agent_' + report.get('termination', 'error')
    request(url + '/batch-finish', token, {})
    return 'agent_tool_limit' if report['termination'] == 'tool_limit' else 'agent_completed'

def rolling_results(rows, workers, execute):
    queued = iter(rows)
    submitted = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = set()

        def refill():
            nonlocal submitted
            while len(pending) < workers:
                row = next(queued, None)
                if row is None:
                    break
                pending.add(pool.submit(execute, row))
                submitted += 1
        refill()
        yield ([], len(pending), len(rows) - submitted)
        while pending:
            done, pending = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
            refill()
            yield ([future.result() for future in done], len(pending), len(rows) - submitted)

def episode_expired(started, timeout, now=None):
    return timeout > 0 and (time.monotonic() if now is None else now) - started >= timeout

def reject_episode(local, destination, result, message):
    diagnostics = destination.parent / ('.' + destination.name + '.diagnostics')
    diagnostics.mkdir()
    for relative in ('controller.log', 'agent-events.jsonl', 'controller/evaluator.json', 'workspace/.runtime/tool-registration.json', 'workspace/.runtime/agent-result.json'):
        source = local / relative
        if source.is_file() and (not source.is_symlink()):
            target = diagnostics / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
    (diagnostics / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    shutil.rmtree(local)
    raise RuntimeError(message + '; diagnostics: ' + str(diagnostics))

def episode(row, args, run, destination):
    render_url = args.objectnav_render_url if row['dataset'] == 'objectnav' and getattr(args, 'objectnav_render_url', None) else args.render_url
    from worldwalker_harness.evaluation.agent_models import model_choice
    selected = model_choice(args.agent_profile)
    local = Path(tempfile.mkdtemp(prefix='vln-episode-', dir=args.local_root))
    workspace = local / 'workspace'
    template = new_workspace(run, workspace, args.tool_setting, isolation=args.isolation)
    controller_output = local / 'controller'
    controller_output.mkdir()
    token = uuid.uuid4().hex
    from worldwalker_harness.evaluation.service_env import service_env
    env = service_env(os.environ, args.model_url, args.controller_model_url, render_url)
    for key in ('RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'MASTER_ADDR', 'MASTER_PORT', 'LOCAL_WORLD_SIZE'):
        env.pop(key, None)
    env.update(VLN_BATCH_TOKEN=token, VLN_BATCH_OUTPUT=str(controller_output), VLN_BATCH_MODEL_URL=args.model_url, VLN_BATCH_CONTROLLER_MODEL_URL=args.controller_model_url, VLN_BATCH_MODEL_PROVIDER=selected['provider'], VLN_BATCH_MODEL_ID=selected['model_id'], VLN_HABITAT_RENDER_URL=render_url, VLN_BATCH_SEED=str(row['seed']), VLN_RENDER_MODE=args.render_mode, VLN_BATCH_INSTRUCTION=row['instruction'], VLN_BATCH_MAX_TOOL_CALLS=str(args.max_tool_calls), VLN_BATCH_TOOL_SETTING=args.tool_setting, VLN_BATCH_THINKING_LEVEL=args.thinking_level, VLN_BATCH_ISOLATION=args.isolation, VLN_BATCH_WORKSPACE=str(workspace), DEMO_CONFIG=str(REPO / 'configs/simulator.yaml'), DEMO_DEFAULT_MODEL='qwen35b', DEMO_DEFAULT_MODE='think', DEMO_MAX_TOOL_CALLS='10', DEMO_BACKEND='rxr' if row['dataset'] == 'rxr' else 'habitat', RXR_LANGUAGES='en,en-IN,en-US', RXR_ROLES=row['role'], DEMO_SYSPROMPT_FILE=str(local / 'unused-prompt'), PYTHONDONTWRITEBYTECODE='1', TMPDIR=str(local / 'tmp'), XDG_CACHE_HOME=str(local / 'cache'), OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
    if row['dataset'] == 'objectnav':
        from worldwalker_harness.evaluation.objectnav_batch import controller_environment
        env.update(controller_environment(row, controller_output, render_url))
    for key in ('HF_HOME', 'TRITON_CACHE_DIR', 'TORCHINDUCTOR_CACHE_DIR', 'CUDA_CACHE_PATH', 'PYTORCH_KERNEL_CACHE_PATH', 'TORCH_EXTENSIONS_DIR', 'VLLM_CACHE_ROOT'):
        env[key] = str(local / 'cache' / key.lower())
    for key in ('TMPDIR', 'XDG_CACHE_HOME', 'HF_HOME', 'TRITON_CACHE_DIR', 'TORCHINDUCTOR_CACHE_DIR', 'CUDA_CACHE_PATH', 'PYTORCH_KERNEL_CACHE_PATH', 'TORCH_EXTENSIONS_DIR', 'VLLM_CACHE_ROOT'):
        Path(env[key]).mkdir(parents=True, exist_ok=True)
    controller = agent = None
    result = dict(row, state='failed', reason='initialization', template=template, tool_setting=args.tool_setting, thinking_level=args.thinking_level, navigation_success=False, model=selected['model_id'], model_provider=selected['provider'], model_url=args.upstream_model_url, render_url=render_url, render_mode=args.render_mode, controller_model='Qwen3.6-35B', controller_model_url=args.controller_model_url, isolation=STRICT_ISOLATION if args.isolation == STRICT_ISOLATION else 'private-user-mount-pid-namespaces-readonly-host', habitat_config=env['DEMO_CONFIG'], habitat_config_sha256=sha256(Path(env['DEMO_CONFIG']).read_bytes()), protocol='workspace_only_public_https_proxy' if args.isolation == STRICT_ISOLATION else 'external_reads_and_network_allowed')
    if row['dataset'] == 'objectnav':
        result.update(source_camera=dict(row['camera']), camera=None, camera_profile=None)
    if selected.get('checkpoint_model'):
        from worldwalker_harness.deployment.dlc.checkpoints import checkpoint_identity
        result['checkpoint'] = checkpoint_identity(selected)
    result['started_at'] = time.time()
    started = time.monotonic()
    startup_slot = False
    print(json.dumps({'episode': row['logical_id'], 'phase': 'controller_queued'}), flush=True)
    try:
        args.startup_gate.acquire()
        startup_slot = True
        with socket.socket() as listener:
            listener.bind(('127.0.0.1', 0))
            port = listener.getsockname()[1]
            url = f'http://127.0.0.1:{port}'
            env['PI_VLN_URL'] = url
            env['VLN_BATCH_LISTEN_FD'] = str(listener.fileno())
            result['startup_queue_seconds'] = round(time.monotonic() - started, 3)
            print(json.dumps({'episode': row['logical_id'], 'phase': 'controller_start', 'startup_queue_seconds': result['startup_queue_seconds']}), flush=True)
            command = ['bash', str(REPO / 'scripts/console.sh'), str(port), '--split', row['split'], '--scene', ('rxr-' if row['dataset'] == 'rxr' else '') + row['scene'], '--episode_id', row['episode_id'], '--out', str(controller_output)]
            with (local / 'controller.log').open('w') as log:
                controller = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True, pass_fds=(listener.fileno(),))
        deadline = time.monotonic() + 900
        while True:
            if controller.poll() is not None:
                raise RuntimeError(f'private controller exited {controller.returncode}')
            try:
                evaluation = request(url + '/batch-result', token)
            except (OSError, ValueError):
                evaluation = {}
            if evaluation.get('state') == 'failed':
                result.update(evaluation)
                raise RuntimeError('private evaluator rejected episode: ' + str(evaluation.get('reason')))
            try:
                state = request(url + '/status', token)
                frame = request(url + '/frame-snapshot', token)
                if frame.get('ok') and state.get('status') == 'idle':
                    expected_scene = row['scene']
                    if str(frame['source']['episode_id']) != row['episode_id'] or not frame['source']['scene'].endswith(expected_scene):
                        raise RuntimeError('private controller loaded the wrong episode')
                    break
            except (OSError, ValueError):
                pass
            if time.monotonic() >= deadline:
                raise TimeoutError('private controller readiness timed out')
            time.sleep(1)
        if args.tool_setting in TOOL_VIEW_SETTINGS:
            from worldwalker_harness.simulators.four_views import BATCH_SNAPSHOT_TIMEOUT, validate_snapshot
            observed = request(url + '/four-view-snapshot?setting=' + args.tool_setting, token,
                               timeout=BATCH_SNAPSHOT_TIMEOUT)
            validate_snapshot(observed, args.tool_setting, frame['source'], state['episode_generation'])
            frame = observed
        actual = request(url + '/batch-config', token)
        from worldwalker_harness.evaluation.camera_metadata import record_camera
        record_camera(result, row, actual)
        if row['dataset'] == 'rxr':
            geometry = actual.get('geometry') or {}
            if any((abs(geometry.get(k, -1) - v) > 1e-05 for k, v in dict(agent_height=0.88, agent_radius=0.18, navmesh_height=0.88, navmesh_radius=0.18).items())):
                raise RuntimeError('RxR collision body/navmesh differs from official dataset dimensions')
        expected = CONTROLLER_CONFIG
        if any((actual['config'].get(key) != value for key, value in expected.items())):
            raise RuntimeError('controller configuration differs from the evaluation settings')
        endpoint, model_id = actual['model_endpoint']
        expected_url = args.controller_model_url
        if endpoint.rstrip('/').removesuffix('/v1') != expected_url.rstrip('/').removesuffix('/v1') or model_id != 'Qwen3.6-35B':
            raise RuntimeError('private controller model routing mismatch')
        (controller_output / 'initial-frame.json').write_text(json.dumps(frame, ensure_ascii=False, indent=2))
        (controller_output / 'runtime-config.json').write_text(json.dumps(actual, ensure_ascii=False, indent=2))
        args.startup_gate.release()
        startup_slot = False
        if row.get('reference_image'):
            from worldwalker_harness.runtime.task_reference import prepare_reference_prompt
            env['VLN_BATCH_INSTRUCTION'] = prepare_reference_prompt(workspace, row['reference_image'], env['VLN_BATCH_INSTRUCTION'])
        command = agent_command(args.isolation)
        with (local / 'agent-events.jsonl').open('w') as log:
            agent = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=workspace, start_new_session=True)
        print(json.dumps({'episode': row['logical_id'], 'phase': 'agent_started', 'pid': agent.pid}), flush=True)
        agent_started = time.monotonic()
        while agent.poll() is None:
            evaluation = request(url + '/batch-result', token)
            if evaluation.get('state') in ('finished', 'failed'):
                result.update(evaluation)
                break
            if episode_expired(agent_started, args.timeout):
                result['reason'] = 'timeout'
                break
            time.sleep(1)
        if result['state'] != 'finished' and result['reason'] != 'timeout' and (agent.poll() is not None):
            result['reason'] = finish_agent_exit(workspace, agent.returncode, url, token)
        for _ in range(180):
            evaluation = request(url + '/batch-result', token)
            if evaluation.get('state') in ('finished', 'failed'):
                result.update(evaluation)
                break
            if evaluation.get('state') != 'stop_requested':
                break
            time.sleep(1)
        if result['state'] != 'finished' and result['reason'] in ('agent_completed', 'agent_tool_limit', 'model_output_length', 'model_context_length'):
            result['reason'] = 'evaluation_not_finished'
        result['agent_returncode'] = agent.poll()
        if result['state'] == 'finished':
            try:
                agent.wait(timeout=20)
            except subprocess.TimeoutExpired:
                pass
    except Exception as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        if startup_slot:
            args.startup_gate.release()
        try:
            stop(agent)
        finally:
            stop(controller)
    result['elapsed_seconds'] = round(time.monotonic() - started, 3)
    result['finished_at'] = time.time()
    if agent is None and result.get('error'):
        reject_episode(local, destination, result, result['error'])
    agent_report = workspace / '.runtime/agent-result.json'
    if agent_report.exists():
        report = json.loads(agent_report.read_text())
        result.update(agent_termination=report.get('termination'), tool_calls=report.get('toolCalls'), agent_turns=report.get('turns'), max_tool_calls=args.max_tool_calls)
    result['protocol'] = 'workspace_only_public_https_proxy' if args.isolation == STRICT_ISOLATION else 'external_reads_and_network_allowed'
    registration_file = workspace / '.runtime/tool-registration.json'
    registration = json.loads(registration_file.read_text()) if registration_file.exists() else {}
    expected_tools = {'vln_observe', 'vln_move'}
    registered_vln_tools = {name for name in registration.get('activeTools', []) if name.startswith('vln_')}
    if registration.get('toolSetting') != args.tool_setting or registered_vln_tools != expected_tools:
        reject_episode(local, destination, result, result.get('error') or ('agent tool registration missing' if not registration_file.exists() else 'agent loaded tools different from requested setting'))
    if args.isolation == STRICT_ISOLATION and registration.get('isolation') != STRICT_ISOLATION:
        reject_episode(local, destination, result, 'agent isolation differs from requested protocol')
    sessions = list((workspace / '.runtime/sessions').glob('*.jsonl'))
    if len(sessions) == 1 and (not sessions[0].is_symlink()):
        shutil.copyfile(sessions[0], local / 'session.jsonl')
        result['session_file'] = 'session.jsonl'
    for cache in (local / 'tmp', local / 'cache', workspace / '.runtime/tmp', workspace / '.runtime/cache', workspace / '.tool-home/pip-cache', workspace / '.tool-home/matplotlib', workspace / '.tool-home/.cache'):
        if cache.is_symlink():
            cache.unlink()
        elif cache.is_dir():
            shutil.rmtree(cache)
    final_agents = workspace / 'AGENTS.md'
    agents_template = prompt_template(args.tool_setting)
    result['final_agents_sha256'] = sha256(final_agents.read_bytes()) if final_agents.is_file() and (not final_agents.is_symlink() or final_agents.resolve() == agents_template.resolve()) else None
    if final_agents.is_symlink():
        result['final_agents_symlink'] = os.readlink(final_agents)
    for attempt in range(3):
        try:
            archive(local, destination, result, agents_template=agents_template, project_config=REPO / 'configs/pi/WorldWalker')
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    shutil.rmtree(local)
    print(json.dumps({'episode': row['logical_id'], 'state': result['state'], 'reason': result['reason'], 'navigation_success': result['navigation_success'], 'archive': str(destination)}), flush=True)
    result['archive'] = str(destination)
    return result

def safe_episode(row, args, run):
    last = None
    for retry in range(2):
        if getattr(args, 'assignment_handle', None):
            args.assignment_handle.assert_active()
        destination = allocate_attempt(getattr(args, 'shared_archive_root', None) or run, row)
        try:
            return episode(row, args, run, destination)
        except Exception as exc:
            last = dict(row, state='failed', reason='infrastructure_error', navigation_success=False, error=f'{type(exc).__name__}: {exc}', archive=None)
            (destination.parent / ('.' + destination.name + '.error.json')).write_text(json.dumps(last) + '\n')
            print('VLN_EPISODE_ERROR ' + json.dumps(last), flush=True)
    return last

def agent_command(isolation):
    if isolation != STRICT_ISOLATION:
        raise ValueError('pi-agent requires strict tool isolation')
    return [NODE, str(REPO / 'src/worldwalker_harness/evaluation/agent.mjs')]

@contextmanager
def open_assignment(args, rows, configuration):
    if args.resume_from:
        raise ValueError('distributed archives cannot use resume_from imports')
    from worldwalker_harness.evaluation.distributed import assignment_open, load_assignment
    deadline = time.monotonic() + 120
    while True:
        meta, _ = load_assignment(args.assignment)
        if meta['state'] != 'submitting' or meta.get('job_id'):
            break
        if time.monotonic() >= deadline:
            raise ValueError('assignment submission receipt is not available')
        time.sleep(1)
    if not meta.get('job_id') or socket.gethostname() != meta['job_id'] + '-master-0':
        raise ValueError('shared writer must run inside its owning single-Pod task')
    with assignment_open(args.assignment, rows=rows, settings=configuration, task_id=meta['task_id'], job_id=meta['job_id']) as handle:
        yield handle

def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--manifest', type=Path, help='ObjectNav catalog JSON or assigned training manifest')
    parser.add_argument('--objectnav-render-url')
    parser.add_argument('--resume-from', type=Path)
    parser.add_argument('--shared-archive-root', type=Path)
    parser.add_argument('--assignment', type=Path)
    parser.add_argument('--datasets', default='r2r,rxr', choices=DATASETS)
    parser.add_argument('--split', choices=('val_unseen', 'val', 'train'))
    parser.add_argument('--render-mode', choices=('display', 'batch'), default='batch')
    parser.add_argument('--workers', type=int, default=32)
    parser.add_argument('--startup-workers', type=int, default=int(os.environ.get('VLN_CONTROLLER_STARTUP_WORKERS', '0')), help='maximum simultaneous cold controller starts, independent of episode concurrency')
    parser.add_argument('--timeout', type=int, default=0, help='optional episode wall-clock seconds; 0 disables')
    parser.add_argument('--max-tool-calls', type=int, default=100)
    parser.add_argument('--tool-setting', choices=TOOL_SETTINGS, default='single-view')
    parser.add_argument('--thinking-level', choices=('off', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'), default='medium')
    parser.add_argument('--isolation', choices=(STRICT_ISOLATION,), default=STRICT_ISOLATION)
    parser.add_argument('--model-url', required=True)
    parser.add_argument('--agent-profile', default=DEFAULT_AGENT_PROFILE, help='Agent model profile (default: %(default)s)')
    parser.add_argument('--checkpoint', type=Path, help='Local Hugging Face export for a Qwen test profile')
    parser.add_argument('--training-dataset', help='Training dataset label for a numbered checkpoint')
    parser.add_argument('--controller-model-url', required=True)
    parser.add_argument('--render-url', required=True)
    parser.add_argument('--local-root', default='/tmp/vln-batch')
    args = parser.parse_args()
    from worldwalker_harness.evaluation.agent_models import validate_thinking_level
    if not args.split:
        args.split = 'val' if args.datasets == 'hm3d_v2' else 'val_unseen'
    if args.startup_workers == 0:
        args.startup_workers = args.workers
    if args.workers < 1 or args.startup_workers < 1 or args.timeout < 0 or (args.max_tool_calls < 1):
        parser.error('workers must be positive; timeout must be >= 0 (0 disables)')
    from worldwalker_harness.evaluation.config import worker_limit
    if args.workers > worker_limit(args.agent_profile):
        parser.error(f'workers must not exceed {worker_limit(args.agent_profile)} for this model')
    run = args.run_dir.resolve()
    artifact_root = DEFAULT_ARTIFACTS.resolve()
    if not run.is_relative_to(artifact_root):
        parser.error('run-dir must be under ' + str(artifact_root))
    Path(args.local_root).mkdir(parents=True, exist_ok=True)
    if args.datasets == JOINT and not args.objectnav_render_url:
        parser.error('joint evaluation requires --objectnav-render-url')
    if args.split == 'train':
        if args.assignment:
            from worldwalker_harness.evaluation.distributed import load_assignment
            meta, rows = load_assignment(args.assignment)
            if not args.manifest or Path(meta['manifest']).resolve() != args.manifest.resolve():
                parser.error('training manifest differs from assignment')
            if any(row['split'] != 'train' or row['role'] != 'guide' or row['dataset'] not in args.datasets.split(',')
                   or (row['dataset'] == 'objectnav' and row['category'] not in OBJECTNAV) for row in rows):
                parser.error('invalid training assignment')
        elif args.datasets in ('r2r', 'rxr', 'r2r,rxr', 'rxr,r2r') and not args.manifest:
            rows = [row for dataset in args.datasets.split(',') for row in vln_rows(dataset, 'train')]
        else:
            parser.error('ObjectNav training rollouts require a distributed assignment')
    else:
        if args.assignment or args.shared_archive_root:
            parser.error('assignments are only available for training rollouts')
        if args.split != ('val' if args.datasets == 'hm3d_v2' else 'val_unseen'):
            parser.error('split does not match the benchmark')
        try:
            rows = full_validation(args.datasets, args.manifest)
        except (ValueError, OSError, KeyError) as exc:
            parser.error(str(exc))
    if args.training_dataset and not args.checkpoint:
        parser.error('--training-dataset requires --checkpoint')
    if args.checkpoint:
        from worldwalker_harness.deployment.dlc.checkpoints import bind_checkpoint, checkpoint_receipt
        try:
            receipt = checkpoint_receipt(args.agent_profile, args.checkpoint, args.training_dataset)
            bind_checkpoint(args.agent_profile, receipt)
        except (ValueError, OSError, KeyError) as exc:
            parser.error(str(exc))
    validate_thinking_level(args.agent_profile, args.thinking_level)
    if not rows or len({row['logical_id'] for row in rows}) != len(rows):
        raise ValueError('manifest empty or contains duplicate episode identities')
    for row in rows:
        for key in ('dataset', 'split', 'role', 'language', 'logical_id'):
            if not row[key] or any((c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in row[key])):
                raise ValueError('unsafe manifest component: ' + key)
    configuration = vars(args).copy()
    from worldwalker_harness.deployment.dlc.checkpoints import TEST_MODELS, checkpoint_identity
    if args.agent_profile in TEST_MODELS:
        from worldwalker_harness.evaluation.agent_models import model_choice
        configuration['checkpoint'] = checkpoint_identity(model_choice(args.agent_profile))
    configuration.update(image=os.environ.get('DOCKER_IMAGE_URL'), source_sha256=source_digest(REPO))
    with ExitStack() as run_context:
        if bool(args.shared_archive_root) != bool(args.assignment):
            raise ValueError('shared archives require a locked assignment')
        if args.assignment:
            from worldwalker_harness.evaluation.agent_models import model_choice
            gateway = bool(model_choice(args.agent_profile).get('gateway'))
            joint_train = args.datasets == 'r2r,rxr,objectnav' and args.split == 'train'
            if args.datasets != 'objectnav' and (not joint_train) or args.workers > (16 if gateway and (not joint_train) else 32):
                raise ValueError('distributed ObjectNav supports at most 16 workers')
            args.shared_archive_root = args.shared_archive_root.resolve()
            if not args.shared_archive_root.is_relative_to(artifact_root):
                raise ValueError('shared archives must be under configured artifacts')
            args.assignment_handle = run_context.enter_context(open_assignment(args, rows, configuration))
            if Path(args.assignment_handle.meta['archive_root']).resolve() != args.shared_archive_root:
                raise ValueError('assignment archive root mismatch')
        lock, template = prepare_run(run, rows, configuration)
        run_context.enter_context(lock)
        import_results(args.resume_from, run, rows)
        archive_run = args.shared_archive_root or run
        if args.shared_archive_root:
            from worldwalker_harness.evaluation.distributed import reusable_results
            saved, _ = reusable_results(archive_run, rows, configuration)
        else:
            saved = load_results(archive_run, rows, normal_only=True)
        backup = RecoveryBackup(archive_run)
        backup_retryable(archive_run, rows, saved, backup)
        metadata_backup = RecoveryBackup(run)
        if any((row['logical_id'] not in saved for row in rows)):
            for name in ('summary.json', 'report.json', 'progress.json', '_SUCCESS.json', 'exports'):
                metadata_backup.move(run / name)
        results = list(saved.values())
        remaining = [row for row in rows if row['logical_id'] not in saved]
        started = time.monotonic()
        remote_model_url = args.model_url
        args.upstream_model_url = remote_model_url
        from contextlib import nullcontext
        from worldwalker_harness.evaluation.agent_models import model_choice
        selected = model_choice(args.agent_profile)
        gate = nullcontext(remote_model_url) if selected.get('gateway') else model_gateway(remote_model_url, args.workers, run, initial=128 if args.agent_profile == 'qwen36-35b' else 32)
        args.startup_gate = BoundedSemaphore(min(args.startup_workers, args.workers))
        with gate as gateway:
            args.model_url = gateway
            for completed, in_flight, queued in rolling_results(remaining, args.workers, lambda row: safe_episode(row, args, run)):
                results.extend(completed)
                progress = dict(episodes=len(rows), archived=sum((bool(r.get('archive')) for r in results)), processed=len(results), archive_errors=sum((not r.get('archive') for r in results)), pending=in_flight + queued, workers=args.workers, startup_workers=args.startup_workers, in_flight=in_flight, queued=queued, successes=sum((r['navigation_success'] for r in results)), elapsed_seconds=round(time.monotonic() - started, 1))
                partial = run / '.progress.json.tmp'
                partial.write_text(json.dumps(progress) + '\n')
                partial.replace(run / 'progress.json')
                print('VLN_BATCH_PROGRESS ' + json.dumps(progress), flush=True)
        summary = dict(episodes=len(results), completed=sum((r['state'] == 'finished' for r in results)), successes=sum((r['navigation_success'] for r in results)), results=results)
        if not args.assignment:
            from worldwalker_harness.evaluation.report import report
            results_by_id = {r['logical_id']: r for r in results}
            summary['datasets'] = report(rows, results_by_id)
            metrics = dict(datasets=summary['datasets'], archives={lid: r.get('archive') for lid, r in results_by_id.items()})
            (run / 'report.json').write_text(json.dumps(metrics, indent=2) + '\n')
        (run / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
        (run / 'exports').mkdir(exist_ok=True)
        (run / 'exports/successful-episodes.jsonl').write_text(''.join((json.dumps(r, ensure_ascii=False) + '\n' for r in results if r['navigation_success'])))
        complete = len(results) == len(rows) and all(r.get('archive') for r in results)
        if args.split != 'train':
            complete = complete and all(group['score_final'] for group in summary['datasets'].values())
        if not complete:
            (run / '_SUCCESS.json').unlink(missing_ok=True)
            return 1
        (run / '_SUCCESS.json').write_text(json.dumps({'archive_complete': True, 'episodes': len(results)}) + '\n')
        return 0
if __name__ == '__main__':
    raise SystemExit(main())
