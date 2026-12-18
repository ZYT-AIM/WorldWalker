"""Supervise a registered primary model or single-GPU sidecar in one service."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from worldwalker_harness.paths import REPO
from worldwalker_harness.deployment.dlc.layout import model_config, secondary_model_config
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from urllib.request import ProxyHandler, build_opener


def command(config):
    return ['bash', str((REPO / 'serving' / config['launcher']))]


def checked_info(info, config):
    expected = dict(served_model_name=config['model_id'], tp_size=config['tp_size'],
                    context_length=config['context_length'], disable_radix_cache=False,
                    speculative_algorithm=None, enable_cache_report=True)
    if config.get('dp_size'):
        expected['dp_size'] = config['dp_size']
    if 'mem_fraction_static' in config:
        expected['mem_fraction_static'] = config['mem_fraction_static']
    for key in ('disable_fast_image_processor', 'mm_max_concurrent_calls', 'mem_fraction_static',
                'tokenizer_worker_num'):
        if key in config and config.get('direct_policy'):
            expected[key] = config[key]
    if config.get('checkpoint_model') and Path(info.get('model_path') or '').resolve() != Path(config['model_path']).resolve():
        raise ValueError('effective SGLang checkpoint path mismatch')
    if config.get('direct_policy'):
        expected.update(enable_dp_attention=False, reasoning_parser=None, tool_call_parser=None)
        if Path(info.get('model_path') or '').resolve() != Path(config['model_path']).resolve():
            raise ValueError('effective SGLang model path mismatch')
    for key, value in expected.items():
        if key not in info or info[key] != value:
            raise ValueError(f'effective SGLang setting mismatch: {key}')
    if config.get('chat_template'):
        expected_path = REPO / 'serving' / config['chat_template']
        if Path(info.get('chat_template') or '').resolve() != expected_path.resolve():
            raise ValueError('effective SGLang chat template mismatch')


class FatalWorkerLog:
    markers = (b'Fatal Python error:', b'Watchdog caught collective operation timeout:',
               b'Process group watchdog thread terminated with exception:',
               b'Scheduler hit an exception:', b'Received sigquit from a child process.')

    def __init__(self, path):
        self.path = Path(path)
        self.offset = self.path.stat().st_size if self.path.exists() else 0
        self.tail = b''
        self.last_request_progress_at = None

    def check(self):
        with self.path.open('rb') as stream:
            stream.seek(self.offset)
            while chunk := stream.read(65536):
                data = self.tail + chunk
                for marker in self.markers:
                    if marker in data:
                        raise RuntimeError('SGLang worker crashed: ' + marker.decode())
                for marker in (b'Prefill batch,', b'Decode batch,'):
                    if data.find(marker, max(0, len(self.tail)-len(marker)+1)) >= 0:
                        self.last_request_progress_at = datetime.now(timezone.utc).isoformat()
                self.tail = data[-256:]
            self.offset = stream.tell()


def run(config, run_dir):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    env = dict(os.environ)
    if config.get('cuda_visible_devices'):
        env['CUDA_VISIBLE_DEVICES'] = config['cuda_visible_devices']
    local = tempfile.TemporaryDirectory(prefix='vln-sglang-', dir='/tmp')
    for key in ('TMPDIR', 'XDG_CACHE_HOME', 'HF_HOME', 'TRITON_CACHE_DIR',
                'TORCHINDUCTOR_CACHE_DIR', 'CUDA_CACHE_PATH', 'PYTORCH_KERNEL_CACHE_PATH',
                'TORCH_EXTENSIONS_DIR', 'FLASHINFER_WORKSPACE_BASE', 'SGLANG_CACHE_DIR'):
        path = Path(local.name)/key.lower()
        path.mkdir()
        env[key] = str(path)
    env['NO_PROXY'] = env['no_proxy'] = 'localhost,127.0.0.1,0.0.0.0,::1,' + env.get('NO_PROXY', '')
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['VLN_SGLANG_LOCAL_CACHE'] = local.name
    env['VLN_SGLANG_PYTHON'] = sys.executable
    env['VLN_SGLANG_SERVED_MODEL'] = config['model_id']
    env['VLN_SGLANG_MODEL_PATH'] = config['model_path']
    for key, name in (('tp_size', 'TP_SIZE'), ('dp_size', 'DP_SIZE'), ('port', 'PORT'),
                      ('context_length', 'CONTEXT_LENGTH'), ('mem_fraction_static', 'MEM_FRACTION')):
        env['VLN_SGLANG_' + name] = str(config.get(key, 1) if key == 'dp_size' else config[key])
    env['VLN_SGLANG_CHAT_TEMPLATE'] = str(REPO / 'serving' / config['chat_template']) if config.get('chat_template') else ''
    from worldwalker_harness.deployment.dlc.checkpoints import checkpoint_identity
    checkpoint = checkpoint_identity(config)
    endpoint = f'http://127.0.0.1:{config["port"]}'
    opener = build_opener(ProxyHandler({}))
    def get(path):
        with opener.open(endpoint+path, timeout=10) as response:
            return json.load(response)
    def status(state, **extra):
        record = dict(state=state, updated_at=datetime.now(timezone.utc).isoformat(),
                      hostname=socket.gethostname(), supervisor_pid=os.getpid(), model_id=config['model_id'],
                      cuda_visible_devices=env.get('CUDA_VISIBLE_DEVICES'),
                      checkpoint=checkpoint, port=config['port'], tp_size=config['tp_size'], dp_size=config.get('dp_size', 1),
                      direct_policy=config.get('direct_policy'), thinking=config.get('thinking'), **extra)
        temporary = run_dir/'.status.json.tmp'
        temporary.write_text(json.dumps(record, indent=2)+'\n')
        temporary.replace(run_dir/'status.json')
        print('MODEL_HEALTH '+json.dumps(record), flush=True)
    process = None
    try:
        with (run_dir/'server.log').open('ab', buffering=0) as log:
            worker_log = FatalWorkerLog(run_dir/'server.log')
            process = subprocess.Popen(command(config), env=env, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            started = time.monotonic()
            ready = False
            while not stop.is_set():
                worker_log.check()
                if process.poll() is not None:
                    raise RuntimeError(f'SGLang exited with {process.returncode}; see server.log')
                try:
                    models = get('/v1/models')
                    if config['model_id'] not in [m['id'] for m in models.get('data', [])]:
                        raise ValueError('served model identity mismatch')
                    info = get('/server_info')
                    checked_info(info, config)
                    if not ready:
                        (run_dir/'server-info.json').write_text(json.dumps(info, indent=2)+'\n')
                    ready = True
                    worker_log.check()
                    status('ready', pid=process.pid, radix_cache=True, mtp=False,
                           last_request_progress_at=worker_log.last_request_progress_at)
                except OSError as exc:
                    worker_log.check()
                    if process.poll() is not None:
                        raise RuntimeError(f'SGLang exited with {process.returncode}; see server.log') from exc
                    status('degraded' if ready else 'starting', pid=process.pid, error=str(exc),
                           last_request_progress_at=worker_log.last_request_progress_at)
                    if not ready and time.monotonic()-started > 3600:
                        raise TimeoutError('SGLang startup exceeded one hour') from exc
                stop.wait(30)
    except Exception as exc:
        status('failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        if process is not None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            except ProcessLookupError:
                pass
        local.cleanup()
    status('stopped')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    profiles = json.loads((REPO / 'serving/model-profiles.json').read_text())
    parser.add_argument('--profile', required=True, choices=tuple(profiles))
    parser.add_argument('--layout', choices=('full', 'lean'))
    parser.add_argument('--resident-secondary', action='store_true',
                        help='Run the auxiliary 35B model on GPUs 8 and 9 with tensor parallelism 2 and the other 122B settings')
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    config = (secondary_model_config(REPO, args.profile, args.layout) if args.resident_secondary
              else model_config(REPO, args.profile, args.layout))
    if args.dry_run:
        print(json.dumps(command(config), indent=2))
    else:
        if args.run_dir is None:
            parser.error('--run-dir is required')
        run(config, args.run_dir)


if __name__ == '__main__':
    main()
