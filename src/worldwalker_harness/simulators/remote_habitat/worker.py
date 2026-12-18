from collections import OrderedDict, Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
import multiprocessing as mp
from pathlib import Path
from threading import Lock
import time
import uuid
from worldwalker_harness.runtime.render_cache import RenderCache, process as process_state


def run(connection, root, cache_size):
    from .server import Renderer
    renderer = Renderer(root,cache_size)
    try:
        while True:
            request = connection.recv()
            if request is None:
                break
            try:
                observations = renderer.render(request)
                connection.send((True,observations,renderer.health()))
            except Exception as exc:
                connection.send((False,f'{type(exc).__name__}: {exc}',renderer.health()))
    except EOFError:
        pass
    finally:
        renderer.close()
        connection.close()


class SingleWorker:
    def __init__(self, root, cache_size, timeout=180):
        self.root = Path(root).resolve(strict=True)
        self.cache = RenderCache.from_env()
        self.cache_key = 'vln-'+uuid.uuid4().hex
        self.cache_size, self.timeout = (1 if self.cache else cache_size), timeout
        self.process = self.connection = None
        self.pin_scenes = os.environ.get('VLN_RENDER_PIN_SCENES', '0') == '1'
        self.failure = None
        self.recoveries = 0

        self.status = dict(ok=True,protocol=1,stateless=True,service_instances=1,gl_workers=1,
                           cache_capacity=cache_size,cached_scenes=[],requests=0,scene_loads=0,evictions=0)
        self.loading_scene = None

    def render(self, request):
        if not self.cache:
            return self._render(request)
        if self.failure:
            raise RuntimeError(self.failure)
        key = json.dumps([request['scene'], request['sensors']], sort_keys=True)
        try:
            with self.cache.lease(self.cache_key, key) as lease:
                if lease.fresh:
                    self.close(release_cache=False)
                result = self._render(request, lease)
                lease.loaded()
                return result
        except (OSError, EOFError, TimeoutError):
            if self.failure and self.recoveries < 2:
                self.close(release_cache=False)
                self.cache.drop(self.cache_key)
                self.status.update(cached_scenes=[], requests=self.status.get('requests', 0))
                self.recoveries += 1
                print('[render-worker-recovery] ' + json.dumps(dict(
                    family='vln', key=self.cache_key, error=self.failure,
                    proof='dedicated child terminated; cache lease released')), flush=True)
                self.failure = None
            raise

    def _render(self, request, lease=None):
        if self.failure:
            raise RuntimeError('pinned GL worker lost its scene cache; restart the task: ' + self.failure)
        if self.process is None:
            context = mp.get_context('spawn')
            self.connection,child = context.Pipe()
            self.process = context.Process(target=run,args=(child,str(self.root),self.cache_size),daemon=True)
            self.process.start()
            child.close()
            if lease:
                lease.bind(self.process.pid)
        self.loading_scene = request.get('scene')
        try:
            self.connection.send(request)
            if not self.connection.poll(self.timeout):
                raise TimeoutError('GL worker timed out')
            ok,result,status = self.connection.recv()
            self.status = status
            if not ok:
                raise ValueError(result)
            return result
        except (OSError,EOFError,TimeoutError) as exc:
            pid = self.process.pid if self.process else None
            print('[render-worker-failure] ' + json.dumps(dict(family='vln', pid=pid,
                process_state=process_state(pid) if pid else None, error=str(exc))), flush=True)
            if self.pin_scenes or self.cache:
                self.failure = f'{type(exc).__name__}: {exc}'
            self.close(release_cache=False)
            raise
        finally:
            self.loading_scene = None

    def health(self):
        retired = bool(self.cache and self.cache.retired(self.cache_key))
        status = dict(self.status)
        if retired:
            status['cached_scenes'] = []
        return dict(status,ok=not self.failure and (self.process is None or self.process.is_alive() or retired),
                    error=self.failure, recoveries=self.recoveries, active_scene=self.loading_scene,gl_workers=1,
                    worker_pid=self.process.pid if self.process else None)

    def close(self, release_cache=True):
        if release_cache and self.cache:
            self.cache.drop(self.cache_key)
        if self.process is None:
            return
        if self.process.is_alive():
            try:
                self.connection.send(None)
            except OSError:
                pass
            self.process.join(5)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(5)
        if self.process.is_alive():
            self.process.kill()
            self.process.join(5)
        if self.process.is_alive():
            raise RuntimeError(f'GL worker {self.process.pid} survived termination; refusing context replacement')
        self.connection.close()
        self.process = self.connection = None


class WorkerPool:
    def __init__(self, root, cache_size, workers=8, factory=SingleWorker):
        if not 1 <= workers <= 64:
            raise ValueError('render workers must be 1..64')
        if not 1 <= cache_size <= 512:
            raise ValueError('total scene cache size must be 1..512')
        self.root = Path(root).resolve(strict=True)
        cache_size = 1 if os.environ.get('VLN_RENDER_CACHE_DIR') else max(1, (cache_size + workers - 1) // workers)
        self.workers = [factory(root, cache_size) for _ in range(workers)]
        self.executors = [ThreadPoolExecutor(1, thread_name_prefix=f'habitat-gl-{i}')
                          for i in range(workers)]
        self.cache_size = cache_size
        self.affinity = [OrderedDict() for _ in range(workers)]
        self.scheduled = [Counter() for _ in range(workers)]
        self.pending = [0] * workers
        self.cache = RenderCache.from_env()
        self.pin_scenes = os.environ.get('VLN_RENDER_PIN_SCENES', '0') == '1' and not self.cache
        self.pinned = {}
        self.reserved = [set() for _ in range(workers)]
        self.active = self.completed = self.failed = 0
        self.total_queue_seconds = self.total_render_seconds = 0.
        self.lock = Lock()
        self.closed = False

    def submit(self, request):
        key = json.dumps([request['scene'], request['sensors']], sort_keys=True)
        queued_at = time.monotonic()
        with self.lock:
            if self.closed:
                raise RuntimeError('renderer shutting down')
            if self.pin_scenes:
                if key not in self.pinned:
                    candidates = [i for i in range(len(self.workers))
                                  if len(self.reserved[i]) < self.cache_size]
                    if not candidates:
                        raise RuntimeError('pinned scene cache capacity exhausted; increase scene cache size')
                    index = min(candidates, key=lambda i: (len(self.reserved[i]), self.pending[i], i))
                    self.pinned[key] = index
                    self.reserved[index].add(key)
                index = self.pinned[key]
                self.scheduled[index][key] += 1
                self.pending[index] += 1
                return self.executors[index].submit(self._render, index, key, request, queued_at)
            index = min(range(len(self.workers)), key=lambda i: self.pending[i])
            cached = [i for i in range(len(self.workers))
                      if key in self.affinity[i] or self.scheduled[i][key]]
            if cached:
                preferred = min(cached, key=lambda i: self.pending[i])
                if self.pending[preferred] <= self.pending[index] + 8:
                    index = preferred
            self.scheduled[index][key] += 1
            self.pending[index] += 1
            return self.executors[index].submit(self._render, index, key, request, queued_at)

    def _render(self, index, key, request, queued_at):
        started = time.monotonic()
        with self.lock:
            self.active += 1
            self.total_queue_seconds += started - queued_at
        try:
            result = self.workers[index].render(request)
            with self.lock:
                self.completed += 1
                self.affinity[index][key] = None
                self.affinity[index].move_to_end(key)
                while len(self.affinity[index]) > self.cache_size:
                    self.affinity[index].popitem(last=False)
            return result
        except Exception:
            with self.lock:
                self.failed += 1
            raise
        finally:
            with self.lock:
                self.total_render_seconds += time.monotonic() - started
                self.active -= 1
                self.pending[index] -= 1
                self.scheduled[index][key] -= 1
                if not self.scheduled[index][key]:
                    del self.scheduled[index][key]

    def health(self):
        statuses = [worker.health() for worker in self.workers]
        with self.lock:
            return dict(ok=all(s['ok'] for s in statuses), protocol=1, stateless=True,
                        service_instances=1, gl_workers=len(statuses),
                        renderer='habitat-mesh-software-egl', active=self.active,
                        pin_scenes=self.pin_scenes,
                        pinned_scene_keys=len(self.pinned),
                        queued=sum(self.pending)-self.active, pending_by_worker=list(self.pending),
                        requests=self.completed, failed=self.failed,
                        queue_seconds=self.total_queue_seconds, render_seconds=self.total_render_seconds,
                        scene_loads=sum(s['scene_loads'] for s in statuses),
                        evictions=sum(s['evictions'] for s in statuses),
                        cache_capacity=self.cache_size*len(statuses), cache_per_worker=self.cache_size,
                        cached_scenes=sorted({name for s in statuses for name in s['cached_scenes']}),
                        workers=statuses, **(dict(shared_cache=self.cache.health()) if self.cache else {}))

    def close(self):
        with self.lock:
            self.closed = True
        closing = [pool.submit(worker.close) for pool, worker in zip(self.executors, self.workers)]
        for future in closing:
            future.result()
        for pool in self.executors:
            pool.shutdown()
