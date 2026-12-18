from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
import errno
import fcntl
import hashlib
import json
import os
import socket
from pathlib import Path
import time
import uuid
from worldwalker_harness.evaluation.agent_models import DEFAULT_AGENT_PROFILE
from worldwalker_harness.evaluation.config import LEGACY_ISOLATION
from worldwalker_harness.evaluation.report import report, validate_reuse_result
from worldwalker_harness.evaluation.model_failure import scored_result
from worldwalker_harness.evaluation.objectnav_batch import execution_order
from worldwalker_harness.evaluation.recovery import load_results
VERSION = 'independent-dlc-shards-v1'
TERMINAL = frozenset(('Stopped', 'Succeeded', 'Failed', 'Terminated', 'Canceled', 'Cancelled'))
DEFAULTS = dict(agent_profile=DEFAULT_AGENT_PROFILE, thinking_level='medium', tool_setting='standard', isolation=LEGACY_ISOLATION, render_mode='batch', timeout=0, max_tool_calls=100, checkpoint=None)

def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name('.' + path.name + '.' + uuid.uuid4().hex)
    try:
        with temporary.open('x') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)

def _encoded(rows):
    return ''.join((json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in rows)).encode()

def _digest(data):
    return hashlib.sha256(data).hexdigest()

def semantic_settings(settings):
    return {key: settings.get(key, default) for key, default in DEFAULTS.items()}

def _process_identity(pid):
    fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
    return (fields[0], fields[19])

def _owner_info(**extra):
    return dict(owner=uuid.uuid4().hex, hostname=socket.gethostname(), pid=os.getpid(), process_start=_process_identity(os.getpid())[1], boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(), pod_uid=os.environ.get('POD_UID'), pid_namespace=os.readlink('/proc/self/ns/pid'), created_at=time.time(), **extra)

def _owner_alive(owner):
    try:
        if owner['hostname'] != socket.gethostname() or owner['boot_id'] != Path('/proc/sys/kernel/random/boot_id').read_text().strip() or owner['pid_namespace'] != os.readlink('/proc/self/ns/pid'):
            return None
        if type(owner['pid']) is not int or owner['pid'] < 1 or (not owner.get('process_start')):
            return None
        try:
            state, started = _process_identity(owner['pid'])
        except FileNotFoundError:
            return False
        return started == owner['process_start'] and state != 'Z'
    except (OSError, KeyError, ValueError, IndexError, TypeError):
        return None

def _read_metadata(path):
    for attempt in range(4):
        try:
            return json.loads(Path(path).read_text())
        except OSError as exc:
            if exc.errno != errno.ESTALE or attempt == 3:
                raise
            time.sleep(0.01 * 2 ** attempt)

def _read_owner(path):
    try:
        value = _read_metadata(Path(path) / 'owner.json')
        return value if isinstance(value, dict) and value.get('owner') else None
    except (OSError, ValueError):
        return None

def _release_claim(path, token):
    path = Path(path)
    owner = _read_owner(path)
    if owner is None or owner['owner'] != token:
        return False
    try:
        (path / 'owner.json').unlink()
        path.rmdir()
        return True
    except FileNotFoundError:
        return False

def _recover_local_lock(path):
    recovery = path.with_name(path.name + '.recovering')
    try:
        recovery.mkdir()
    except FileExistsError:
        return False
    try:
        atomic_json(recovery / 'owner.json', _owner_info())
        owner = _read_owner(path)
        if owner is not None and _owner_alive(owner) is False:
            return _release_claim(path, owner['owner'])
        return False
    finally:
        (recovery / 'owner.json').unlink(missing_ok=True)
        recovery.rmdir()

@contextmanager
def shared_atomic_lock(path, *, timeout=300, poll=0.1):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout
    owner = _owner_info()
    recovery = path.with_name(path.name + '.recovering')
    while True:
        if not recovery.exists():
            try:
                path.mkdir()
            except FileExistsError:
                existing = _read_owner(path)
                if existing is not None and _owner_alive(existing) is False and _recover_local_lock(path):
                    continue
            else:
                if recovery.exists():
                    path.rmdir()
                else:
                    atomic_json(path / 'owner.json', owner)
                    break
        if time.monotonic() >= deadline:
            existing = _read_owner(path)
            raise TimeoutError(f'shared lock remains owned or uncertain: {path}; owner={existing}; verify the owner before removing its claim')
        time.sleep(poll)
    try:
        yield owner
    finally:
        _release_claim(path, owner['owner'])

@contextmanager
def _locked(root):
    directory = Path(root) / 'distributed'
    directory.mkdir(parents=True, exist_ok=True)
    with shared_atomic_lock(directory / '.dispatch.claim'):
        yield

@contextmanager
def _legacy_guard(root):
    with (Path(root) / '.runner.lock').open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('legacy runner is still active in the shared archive root') from None
        yield

def _present_rows(root, rows):
    base = Path(root) / 'episodes'
    present = {tuple(path.relative_to(base).parts) for path in base.glob('*/*/*/*/*')}
    keys = ('dataset', 'split', 'role', 'language', 'logical_id')
    return [row for row in rows if tuple((row[key] for key in keys)) in present]

def reusable_results(root, rows, settings, *, workers=1, verification='full'):
    if type(workers) is not int or workers < 1:
        raise ValueError('archive verification workers must be positive')
    accepted, rejected = ({}, [])
    if verification not in ('full', 'completion'):
        raise ValueError('unknown archive verification mode')

    def read(chunk):
        if verification == 'completion':
            from worldwalker_harness.evaluation.completion import load_completed
            return load_completed(root, chunk)
        return load_results(root, chunk, normal_only=True)
    present = _present_rows(root, rows)

    def process(chunk):
        accepted, rejected = ({}, [])
        loaded = read(chunk)
        for identity, result in loaded.items():
            try:
                metadata = result.pop('_completion_session_metadata', None)
                validate_reuse_result(result, dict(settings=settings), **dict(session_metadata=metadata) if metadata is not None else {})
                accepted[identity] = result
            except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
                rejected.append(dict(logical_id=identity, archive=result.get('archive'), error=str(exc)))
        return (accepted, rejected)
    if workers > 1 and len(present) > 1:
        count = min(workers, len(present))
        with ThreadPoolExecutor(count) as pool:
            parts = list(pool.map(process, [present[index::count] for index in range(count)]))
        found = {key: value for accepted, _ in parts for key, value in accepted.items()}
        errors = {item['logical_id']: item for _, rejected in parts for item in rejected}
        return ({row['logical_id']: found[row['logical_id']] for row in present if row['logical_id'] in found}, [errors[row['logical_id']] for row in present if row['logical_id'] in errors])
    return process(present)

def _source(root, rows, settings):
    directory = root / 'distributed'
    raw = _encoded(rows)
    meta = dict(version=VERSION, archive_root=str(root), episodes=len(rows), manifest_sha256=_digest(raw), settings=semantic_settings(settings))
    path = directory / 'run.json'
    if path.exists():
        if json.loads(path.read_text()) != meta:
            raise ValueError('distributed source manifest or semantic settings changed')
        if _digest((directory / 'manifest.jsonl').read_bytes()) != meta['manifest_sha256']:
            raise ValueError('distributed source manifest hash mismatch')
    else:
        legacy = root / 'run.json'
        if legacy.exists() and semantic_settings(json.loads(legacy.read_text())) != meta['settings']:
            raise ValueError('shared archive legacy semantic settings differ')
        original = root / 'manifest.jsonl'
        if original.exists():
            original_rows = [json.loads(line) for line in original.read_text().splitlines() if line.strip()]
            full = {row['logical_id']: row for row in rows}
            original_ids = [row['logical_id'] for row in original_rows]
            if len(set(original_ids)) != len(original_ids) or any((full.get(row['logical_id']) != row for row in original_rows)):
                raise ValueError('shared archive legacy manifest is not an exact subset')
        (directory / 'manifest.jsonl').write_bytes(raw)
        atomic_json(path, meta)
    return meta

def _platform_status(value):
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        if isinstance(value.get('data'), dict):
            value = value['data']
        return value.get('status') or value.get('taskStatus')
    return None

def _read_assignment(path):
    path = Path(path).resolve()
    meta = _read_metadata(path)
    root = Path(meta['archive_root']).resolve()
    if path != root / 'distributed' / meta['round_id'] / meta['shard_id'] / 'assignment.json':
        raise ValueError('assignment path does not match its owner')
    raw = (path.parent / 'manifest.jsonl').read_bytes()
    if _digest(raw) != meta['manifest_sha256']:
        raise ValueError('assignment manifest hash mismatch')
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if len(rows) != meta['episodes'] or len({r['logical_id'] for r in rows}) != len(rows):
        raise ValueError('assignment manifest count/identity mismatch')
    immutable = json.loads((path.parent.parent / 'round.json').read_text())
    expected = next((shard for shard in immutable['shards'] if shard['shard_id'] == meta['shard_id']), None)
    if not expected or any((meta[key] != expected[key] for key in ('episodes', 'manifest_sha256', 'assignment'))):
        raise ValueError('assignment differs from immutable round manifest')
    source = json.loads((root / 'distributed/run.json').read_text())
    if meta['settings'] != source['settings'] or meta['source_sha256'] != source['manifest_sha256']:
        raise ValueError('assignment source/settings mismatch')
    return (meta, rows)

def load_assignment(path):
    return _read_assignment(path)

def _reserved(root, status_lookup):
    reserved, checks = (set(), [])
    for path in sorted((root / 'distributed').glob('*/shard-*/assignment.json')):
        if path.parent.parent.name.startswith('.'):
            continue
        meta, rows = _read_assignment(path)
        if meta['state'] in ('released', 'cancelled'):
            continue
        status, error = (None, None)
        if status_lookup is not None and meta.get('task_id') and meta.get('job_id'):
            try:
                status = _platform_status(status_lookup(meta['task_id'], meta['job_id']))
            except Exception as exc:
                error = str(exc)
        released = False
        if status in TERMINAL:
            claim = path.parent / '.worker.claim'
            owner = _read_owner(claim)
            if claim.exists() and owner is None:
                error = 'terminal task has an incomplete worker claim; reconcile ownership before reclaim'
            elif owner is not None and any((owner.get(key) != meta[key] for key in ('task_id', 'job_id'))):
                error = 'worker claim task identity mismatch; refusing reclaim'
            elif owner is not None and _owner_alive(owner) is True:
                error = 'terminal task still has a provably live local worker'
            else:
                meta.update(state='released', released_at=time.time(), terminal_status=status)
                atomic_json(path, meta)
                if owner is not None:
                    _release_claim(claim, owner['owner'])
                released = True
        if not released:
            reserved.update((row['logical_id'] for row in rows))
        checks.append(dict(assignment=str(path), task_id=meta.get('task_id'), job_id=meta.get('job_id'), status=status, error=error, released=released))
    return (reserved, checks)

def prepare_dispatch(archive_root, rows, settings, *, jobs=16, status_lookup=None, recovery_ids=None):
    if type(jobs) is not int or jobs < 1:
        raise ValueError('jobs must be a positive integer')
    rows = execution_order(list(rows))
    if any(row.get("split") != "train" for row in rows):
        raise ValueError("Distributed assignments require training episodes")
    if rows and all((r.get('split') == 'train' for r in rows)) and ({r['dataset'] for r in rows} == {'r2r', 'rxr', 'objectnav'}):
        rows = sorted(rows, key=lambda r: (hashlib.sha256(f"joint-train-shuffle:20261015:{r['logical_id']}".encode()).digest(), r['logical_id']))
    identities = [row['logical_id'] for row in rows]
    if not rows or len(set(identities)) != len(rows):
        raise ValueError('distributed manifest must be nonempty with unique logical IDs')
    scope = set(identities) if recovery_ids is None else set(recovery_ids)
    if not scope or not scope.issubset(identities):
        raise ValueError('recovery scope must be nonempty and belong to the frozen source')
    for row in rows:
        for key in ('dataset', 'split', 'role', 'language', 'logical_id'):
            value = row.get(key)
            if not isinstance(value, str) or not value or any((c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in value)):
                raise ValueError('unsafe manifest component: ' + key)
    root = Path(archive_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with _legacy_guard(root), _locked(root):
        source = _source(root, rows, settings)
        reserved, checks = _reserved(root, status_lookup)
        candidates = [row for row in rows if row['logical_id'] in scope and row['logical_id'] not in reserved]
        accepted, rejected = reusable_results(root, candidates, source['settings'], workers=32, verification='completion')
        remaining = [row for row in candidates if row['logical_id'] not in accepted]
        late, late_rejected = reusable_results(root, remaining, source['settings'], workers=32, verification='completion')
        accepted.update(late)
        rejected = list({(item['logical_id'], item['archive']): item for item in rejected + late_rejected}.values())
        remaining = [row for row in remaining if row['logical_id'] not in accepted]
        round_id = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) + '-' + uuid.uuid4().hex[:12]
        round_dir = root / 'distributed' / round_id
        temporary_round = round_dir.with_name('.' + round_id + '.preparing')
        temporary_round.mkdir()
        result = dict(version=VERSION, archive_root=str(root), round_id=round_id, round_dir=str(round_dir), created_at=time.time(), source_sha256=source['manifest_sha256'], settings=source['settings'], episodes=len(rows), reused=len(accepted), reserved=len((reserved & scope) - accepted.keys()), pending=len(remaining), jobs=jobs, shards=[], rejected=rejected, previous_assignments=checks)
        if recovery_ids is not None:
            result.update(recovery_scope=sorted(scope), outside_scope=len(rows) - len(scope))
        for index in range(min(jobs, len(remaining))):
            shard_rows = remaining[index::jobs]
            shard_id = f'shard-{index:03d}'
            directory = round_dir / shard_id
            staging = temporary_round / shard_id
            staging.mkdir()
            manifest = directory / 'manifest.jsonl'
            raw = _encoded(shard_rows)
            (staging / 'manifest.jsonl').write_bytes(raw)
            descriptor = dict(shard_id=shard_id, assignment=str(directory / 'assignment.json'), manifest=str(manifest), episodes=len(shard_rows), manifest_sha256=_digest(raw))
            atomic_json(staging / 'lock.json', dict(manifest_sha256=descriptor['manifest_sha256'], episodes=len(shard_rows), categories=dict(Counter((r.get('category', r['dataset']) for r in shard_rows)))))
            assignment = dict(descriptor, version=VERSION, round_id=round_id, archive_root=str(root), source_sha256=source['manifest_sha256'], settings=source['settings'], state='prepared', task_id=None, job_id=None, created_at=time.time())
            atomic_json(staging / 'assignment.json', assignment)
            result['shards'].append(descriptor)
        atomic_json(temporary_round / 'round.json', result)
        temporary_round.rename(round_dir)
        return result

def _mutate_assignment(path, action):
    path = Path(path).resolve()
    root = Path(_read_metadata(path)['archive_root'])
    with _locked(root):
        meta, _ = _read_assignment(path)
        action(meta)
        atomic_json(path, meta)
        return meta

def mark_submission_started(path):

    def update(meta):
        if meta['state'] != 'prepared':
            raise ValueError('assignment is not prepared for submission')
        meta.update(state='submitting', submission_started_at=time.time())
    return _mutate_assignment(path, update)

def record_submission(path, task_id, job_id, receipt=None):
    if not task_id or not job_id:
        raise ValueError('submission requires task_id and job_id')

    def update(meta):
        if meta['state'] not in ('prepared', 'submitting', 'submitted'):
            raise ValueError('assignment no longer permits submission')
        if meta.get('task_id') and (str(task_id), str(job_id)) != (meta['task_id'], meta['job_id']):
            raise ValueError('assignment already belongs to another task')
        meta.update(state='submitted', task_id=str(task_id), job_id=str(job_id), receipt=receipt, submitted_at=time.time())
    return _mutate_assignment(path, update)

def cancel_unsubmitted(path, reason):

    def update(meta):
        if meta['state'] != 'prepared' or meta.get('task_id'):
            raise ValueError('only a never-submitted assignment can be cancelled')
        meta.update(state='cancelled', cancelled_at=time.time(), cancellation_reason=reason)
    return _mutate_assignment(path, update)

class AssignmentHandle:

    def __init__(self, path, meta, rows, task_id, job_id, owner):
        self.path, self.meta, self.rows = (path, meta, rows)
        self.task_id, self.job_id = (task_id, job_id)
        self.owner = owner
        self.claim = path.parent / '.worker.claim'

    def assert_active(self):
        meta = _read_metadata(self.path)
        if meta['state'] not in ('submitting', 'submitted'):
            raise ValueError('assignment is not active; worker must stop')
        for key, expected in (('task_id', self.task_id), ('job_id', self.job_id)):
            if expected is not None and meta.get(key) != str(expected):
                raise ValueError('assignment task ownership mismatch')
        owner = _read_owner(self.claim)
        if owner is None or owner['owner'] != self.owner:
            raise ValueError('assignment worker claim was lost; worker must stop')
        self.meta = meta

@contextmanager
def assignment_open(path, *, rows=None, settings=None, task_id=None, job_id=None):
    path = Path(path).resolve()
    meta, selected = _read_assignment(path)
    root = Path(meta['archive_root'])
    with ExitStack() as stack:
        stack.enter_context(_legacy_guard(root))
        worker = stack.enter_context((path.parent / '.worker.lock').open('a'))
        try:
            fcntl.flock(worker, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('assignment worker is already active') from None
        if rows is not None and _encoded(execution_order(list(rows))) != _encoded(selected):
            raise ValueError('worker rows differ from assignment manifest')
        if settings is not None and semantic_settings(settings) != meta['settings']:
            raise ValueError('worker semantic settings differ from assignment')
        with _locked(root):
            meta = _read_metadata(path)
            if meta['state'] not in ('submitting', 'submitted'):
                raise ValueError('assignment is not active; worker must stop')
            for key, expected in (('task_id', task_id), ('job_id', job_id)):
                if expected is not None and meta.get(key) != str(expected):
                    raise ValueError('assignment task ownership mismatch')
            claim = path.parent / '.worker.claim'
            try:
                claim.mkdir()
            except FileExistsError:
                prior = _read_owner(claim)
                same_owner = prior is not None and all((prior.get(k) == meta.get(k) for k in ('task_id', 'job_id')))
                proof = dict(proof='same kernel and PID namespace; original PID identity no longer alive')
                alive = _owner_alive(prior) if same_owner else True
                if same_owner and alive is None:
                    raise ValueError('Owner liveness is unknown; explicit reconciliation is required')
                if not same_owner or alive is not False or (not _release_claim(claim, prior['owner'])):
                    raise ValueError('assignment worker is already active or its persistent claim needs terminal reconciliation') from None
                atomic_json(path.parent / ('local-recovery-' + uuid.uuid4().hex + '.json'), dict(previous=prior, recovered_at=time.time(), **proof))
                claim.mkdir()
            owner = _owner_info(task_id=meta.get('task_id'), job_id=meta.get('job_id'), assignment=str(path))
            atomic_json(claim / 'owner.json', owner)
            stack.callback(_release_claim, claim, owner['owner'])
            handle = AssignmentHandle(path, meta, selected, task_id or meta.get('task_id'), job_id or meta.get('job_id'), owner['owner'])
            handle.assert_active()
        yield handle

def aggregate(archive_root):
    root = Path(archive_root).resolve()
    with shared_atomic_lock(root / 'distributed/.aggregate.claim'):
        source = json.loads((root / 'distributed/run.json').read_text())
        raw = (root / 'distributed/manifest.jsonl').read_bytes()
        if _digest(raw) != source['manifest_sha256']:
            raise ValueError('distributed source manifest hash mismatch')
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        valid, rejected = reusable_results(root, rows, source['settings'])
        results = load_results(root, _present_rows(root, rows))
        results.update(valid)
        reporting = {identity: result if identity in valid else dict(result, state='failed', reason='archive_incompatible' if scored_result(result) else result.get('reason'), navigation_success=False, score_disposition=None) for identity, result in results.items()}
        grouped = report(rows, reporting)
        for group in grouped.values():
            group['expected'] = group['episodes']
        rejected_ids = {item['logical_id'] for item in rejected}
        value = dict(version=VERSION, updated_at=time.time(), episodes=len(rows), completed=len(valid), pending=len(rows) - len(valid), archive_errors=len(results) - len(valid), successes=sum((bool(result.get('navigation_success')) for result in valid.values())), score_final=len(valid) == len(rows), datasets=grouped, rejected=rejected, reasons=dict(Counter((result.get('reason') for result in results.values()))), archives={identity: result['archive'] for identity, result in valid.items()}, incompatible=sorted(rejected_ids))
        atomic_json(root / 'distributed/progress.json', value)
        return value
