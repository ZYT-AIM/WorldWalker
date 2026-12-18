from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import signal
import time
import uuid

GiB = 1024**3


def process(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return fields[0], fields[19]
    except (OSError, ValueError, IndexError):
        return None


def memory():
    for current, limit in [('/sys/fs/cgroup/memory.current', '/sys/fs/cgroup/memory.max'),
                           ('/sys/fs/cgroup/memory/memory.usage_in_bytes',
                            '/sys/fs/cgroup/memory/memory.limit_in_bytes')]:
        try:
            used, maximum = int(Path(current).read_text()), int(Path(limit).read_text())
            stats_path = Path(current).with_name('memory.stat')
            stats = dict(line.split() for line in stats_path.read_text().splitlines())
            inactive_file = int(stats.get('total_inactive_file', stats.get('inactive_file', '0')))
            if 0 < maximum < 2**60:
                return max(0, used-inactive_file), maximum
        except (OSError, ValueError):
            pass
    raise RuntimeError('shared render cache requires a finite container memory limit')


class RenderCache:
    def __init__(self, directory, *, slots=40, fraction=.70, reserve_bytes=16*GiB,
                 memory_reader=memory, timeout=180):
        if not 1 <= slots <= 512 or not .1 <= fraction <= .9 or reserve_bytes <= 0:
            raise ValueError('invalid shared render cache limits')
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.file = self.directory/'state.json'
        self.lock = self.directory/'state.lock'
        self.slots, self.fraction, self.reserve_bytes = slots, fraction, reserve_bytes
        self.memory_reader, self.timeout = memory_reader, timeout
        self.owner_pid = os.getpid()
        self.owner_start = process(self.owner_pid)[1]

    @classmethod
    def from_env(cls):
        directory = os.environ.get('VLN_RENDER_CACHE_DIR')
        if not directory:
            return None
        return cls(directory, slots=int(os.environ.get('VLN_RENDER_CACHE_SLOTS', '40')),
                   fraction=float(os.environ.get('VLN_RENDER_CACHE_FRACTION', '.70')),
                   reserve_bytes=int(float(os.environ.get('VLN_RENDER_CACHE_LOAD_GIB', '16'))*GiB))

    def _read(self):
        try:
            state = json.loads(self.file.read_text())
        except FileNotFoundError:
            state = dict(version=1, slots=self.slots, fraction=self.fraction,
                         reserve_bytes=self.reserve_bytes, entries={}, evictions=0, peak_slots=0)
        if (state['slots'], state['fraction'], state['reserve_bytes']) != (self.slots, self.fraction, self.reserve_bytes):
            raise ValueError('render services disagree on shared cache budget')
        return state

    def _save(self, state):
        temporary = self.directory/('state-'+uuid.uuid4().hex+'.tmp')
        temporary.write_text(json.dumps(state))
        temporary.replace(self.file)

    @contextmanager
    def _locked(self):
        with self.lock.open('a') as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            state = self._read()
            yield state
            self._save(state)

    @staticmethod
    def _alive(pid, started):
        value = process(pid) if pid else None
        return bool(value and value[0] != 'Z' and value[1] == started)

    def _stop(self, entry):
        pid, started = entry.get('pid'), entry.get('start')
        if not self._alive(pid, started):
            return
        os.kill(pid, signal.SIGTERM)
        deadline = time.monotonic()+1
        while self._alive(pid, started) and time.monotonic() < deadline:
            time.sleep(.02)
        if self._alive(pid, started):
            os.kill(pid, signal.SIGKILL)
        deadline = time.monotonic()+3
        while self._alive(pid, started) and time.monotonic() < deadline:
            time.sleep(.02)
        if self._alive(pid, started):
            raise RuntimeError('idle render worker did not release memory')

    def _prune(self, state):
        for key, entry in list(state['entries'].items()):
            if not self._alive(entry['owner_pid'], entry['owner_start']):
                self._stop(entry)
                del state['entries'][key]

    @contextmanager
    def lease(self, key, scene):
        deadline = time.monotonic()+self.timeout
        while True:
            admitted = False
            with self._locked() as state:
                self._prune(state)
                entries = state['entries']
                old = entries.get(key)
                if old and old['busy']:
                    raise RuntimeError('render worker already leased')
                if old and old.get('pid') and not self._alive(old['pid'], old['start']):
                    raise RuntimeError('render worker died without an approved cache eviction')
                fresh = not old or not old['loaded'] or old['scene'] != scene
                if fresh and old:
                    self._stop(old)
                    del entries[key]
                    state['evictions'] += 1
                used, limit = self.memory_reader()
                target = int(limit*self.fraction)
                reservation = self.reserve_bytes if fresh else 0
                while True:
                    outstanding = sum(e['reserved'] for e in entries.values())
                    pressure = used+outstanding+reservation > target
                    full = fresh and len(entries) >= self.slots
                    if not (pressure or full):
                        break
                    victims = [(e['last_used'], k) for k, e in entries.items() if k != key and not e['busy']]
                    if not victims:
                        break
                    _, victim = min(victims)
                    self._stop(entries[victim])
                    del entries[victim]
                    state['evictions'] += 1
                    used, limit = self.memory_reader()
                outstanding = sum(e['reserved'] for e in entries.values())
                if not fresh or (len(entries) < self.slots and used+outstanding+reservation <= target):
                    if fresh:
                        entries[key] = dict(scene=scene, owner_pid=self.owner_pid, owner_start=self.owner_start,
                                            pid=None, start=None, loaded=False)
                    entry = entries[key]
                    entry.update(busy=True, reserved=reservation, last_used=time.monotonic())
                    state['peak_slots'] = max(state['peak_slots'], len(entries))
                    admitted = True
            if admitted:
                break
            if time.monotonic() >= deadline:
                raise TimeoutError('shared render cache memory admission timed out; active scenes were not evicted')
            time.sleep(.1)
        lease = Lease(self, key, fresh)
        try:
            yield lease
        finally:
            with self._locked() as state:
                entry = state['entries'].get(key)
                if entry:
                    entry.update(busy=False, reserved=0, last_used=time.monotonic())

    def bind(self, key, pid):
        value = process(pid)
        if pid <= 1 or pid == self.owner_pid:
            raise ValueError('cache worker must be a dedicated child process')
        parent = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[1]
        if int(parent) != self.owner_pid:
            raise ValueError('render cache can only register its own child processes')
        if not value or value[0] == 'Z':
            raise RuntimeError('render worker failed before cache registration')
        with self._locked() as state:
            entry = state['entries'][key]
            if not entry['busy'] or entry['owner_pid'] != self.owner_pid:
                raise RuntimeError('render cache lease ownership mismatch')
            entry.update(pid=pid, start=value[1])

    def loaded(self, key):
        with self._locked() as state:
            state['entries'][key].update(loaded=True, reserved=0)

    def retired(self, key):
        return key not in self._read()['entries']

    def drop(self, key):
        with self._locked() as state:
            entry = state['entries'].get(key)
            if entry:
                if entry['busy']:
                    raise RuntimeError('cannot release a busy render cache lease')
                self._stop(entry)
                del state['entries'][key]

    def health(self):
        state = self._read()
        used, limit = self.memory_reader()
        return dict(scope='container-all-cpu-renderers', memory_kind='cgroup-working-set', slots=self.slots,
                    allocated=len(state['entries']), loaded=sum(e['loaded'] for e in state['entries'].values()),
                    busy=sum(e['busy'] for e in state['entries'].values()),
                    reserved_bytes=sum(e['reserved'] for e in state['entries'].values()),
                    memory_bytes=used, memory_limit_bytes=limit, target_bytes=int(limit*self.fraction),
                    load_reserve_bytes=self.reserve_bytes, evictions=state['evictions'], peak_slots=state['peak_slots'])


class Lease:
    def __init__(self, cache, key, fresh):
        self.cache, self.key, self.fresh = cache, key, fresh

    def bind(self, pid):
        self.cache.bind(self.key, pid)

    def loaded(self):
        self.cache.loaded(self.key)
