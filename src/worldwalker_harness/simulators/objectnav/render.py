import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import faulthandler
import multiprocessing
import traceback
import json
from .catalog_io import read_catalog
from .camera import camera_spec, default_profile
import os
from pathlib import Path
import socket
import threading
import time
import uuid
from worldwalker_harness.runtime.render_cache import RenderCache, process as process_state
import numpy as np
CPU_MAX_CACHED_SCENES = 40
CPU_MAX_RENDER_WORKERS = 32

def validate_pool_limits(capacity, workers, *, cpu_mesh=False):
    if not 1 <= workers <= capacity:
        raise ValueError('workers must be between 1 and cache-size')
    if cpu_mesh and (capacity > CPU_MAX_CACHED_SCENES or workers > CPU_MAX_RENDER_WORKERS):
        raise ValueError('CPU ObjectNav permits at most 40 loaded scene instances and 32 render workers')

def load_render_catalog(manifest):
    rows = read_catalog(manifest)
    if any((row.get('asset_type') != 'mesh' for row in rows)):
        raise ValueError('Expected ObjectNav mesh assets')
    return rows

class Renderer:

    def __init__(self, manifest, capacity=2, *, rows=None, scene_usage=None):
        validate_pool_limits(capacity, 1, cpu_mesh=os.environ.get('OBJECTNAV_MESH_ONLY') == '1')
        if rows is None:
            if os.environ.get('OBJECTNAV_MESH_ONLY') == '1':
                from worldwalker_harness.evaluation.objectnav_batch import validate_cpu_manifest
                rows = validate_cpu_manifest(manifest)
            else:
                rows = load_render_catalog(manifest)
        self.rows = {r.get('render_asset_id', r['logical_id']): r for r in rows}
        self.cache = OrderedDict()
        self.capacity = capacity
        self.requests = 0
        self.scene_usage = scene_usage
        self.scene_loads = 0
        self.evictions = 0

    def _scene_slots(self, delta):
        if self.scene_usage is not None:
            lock = self.scene_usage.get_lock()
            if not lock.acquire(timeout=2):
                raise RuntimeError('scene accounting lock unavailable')
            try:
                self.scene_usage[0] += delta
                self.scene_usage[1] = max(self.scene_usage[1], self.scene_usage[0])
            finally:
                lock.release()

    def _close_scene(self, key):
        sim = self.cache[key]
        sim.close()
        del self.cache[key]
        self._scene_slots(-1)

    def close(self):
        for key in list(self.cache):
            self._close_scene(key)

    def render(self, payload):
        import habitat_sim as hs
        import magnum as mn
        from habitat_sim.utils.common import quat_from_coeffs
        row = self.rows[payload['asset_id']]
        cam = camera_spec(row, payload.get('camera_profile'))
        position = np.asarray(payload['position'], dtype=np.float32)
        q = np.asarray(payload['rotation'], dtype=float)
        if position.shape != (3,) or q.shape != (4,) or (not np.isfinite(position).all()) or (not np.isfinite(q).all()) or (abs(np.linalg.norm(q) - 1) > 0.001):
            raise ValueError('invalid pose (rotation must be xyzw unit quaternion)')
        key = (row['asset_path'], json.dumps(cam, sort_keys=True))
        if key not in self.cache:
            if len(self.cache) >= self.capacity:
                self._close_scene(next(iter(self.cache)))
                self.evictions += 1
            cfg = hs.SimulatorConfiguration()
            cfg.scene_id = row['asset_path']
            cfg.gpu_device_id = -1
            cfg.enable_physics = False
            specs = []
            for uuid, kind in [('rgb', hs.SensorType.COLOR), ('depth', hs.SensorType.DEPTH)]:
                s = hs.CameraSensorSpec()
                s.uuid = uuid
                s.sensor_type = kind
                s.resolution = [cam['height'], cam['width']]
                s.hfov = cam['hfov_deg']
                s.position = mn.Vector3(0.0, cam['camera_height_m'], 0.0)
                s.near = 0.01
                s.far = 1000.0
                specs.append(s)
            a = hs.agent.AgentConfiguration()
            a.sensor_specifications = specs
            a.action_space = {}
            sim = None
            self._scene_slots(1)
            try:
                sim = hs.Simulator(hs.Configuration(cfg, [a]))
                self.cache[key] = sim
                self.scene_loads += 1
            except BaseException:
                if sim is not None:
                    sim.close()
                self._scene_slots(-1)
                raise
        sim = self.cache[key]
        self.cache.move_to_end(key)
        state = sim.get_agent(0).get_state()
        state.position = position
        state.rotation = quat_from_coeffs(q)
        sim.get_agent(0).set_state(state, reset_sensors=True)
        obs = sim.get_sensor_observations()
        depth = np.asarray(obs['depth'], dtype=np.float32)
        self.requests += 1
        return dict(rgb=np.asarray(obs['rgb'])[..., :3].copy(), depth=depth.copy(), camera_profile=np.asarray(payload.get('camera_profile', default_profile())))

def render_worker(connection, manifest, capacity, renderer_type=Renderer, rows=None, scene_usage=None):
    renderer = None
    faulthandler.enable()
    try:
        renderer = renderer_type(manifest, capacity, rows=rows, scene_usage=scene_usage) if renderer_type is Renderer else renderer_type(manifest, capacity)
        connection.send(dict(ready=True))
        while True:
            payload = connection.recv()
            if payload is None:
                break
            try:
                observation = renderer.render(payload)
                reply = dict(observation=observation)
            except Exception as exc:
                reply = dict(error=f'{type(exc).__name__}: {exc}')
            reply.update(cached_scenes=len(renderer.cache), scene_loads=getattr(renderer, 'scene_loads', 0), evictions=getattr(renderer, 'evictions', 0))
            connection.send(reply)
    except EOFError:
        pass
    except BaseException:
        traceback.print_exc()
    finally:
        if renderer is not None:
            renderer.close()
        connection.close()

class RenderPool:

    def __init__(self, manifest, capacity, workers, *, renderer_type=Renderer, timeout=600, catalog_loader=None):
        cpu_mesh = os.environ.get('OBJECTNAV_MESH_ONLY') == '1'
        validate_pool_limits(capacity, workers, cpu_mesh=cpu_mesh)
        self.capacity = capacity
        self.cpu_mesh = cpu_mesh
        self.cache = RenderCache.from_env() if cpu_mesh else None
        self.render_concurrency = workers
        self.render_slots = threading.BoundedSemaphore(workers)
        if catalog_loader is not None:
            rows = catalog_loader(manifest)
        elif cpu_mesh:
            from worldwalker_harness.evaluation.objectnav_batch import validate_cpu_manifest
            rows = validate_cpu_manifest(manifest)
        else:
            rows = load_render_catalog(manifest)
        self.rows = {r.get('render_asset_id', r['logical_id']): r for r in rows}
        worker_rows = [{key: row[key] for key in ('render_asset_id', 'logical_id', 'asset_path', 'asset_type', 'camera') if key in row} for row in self.rows.values()] if renderer_type is Renderer else None
        self.lock = threading.Lock()
        self.workers = []
        self.timeout = timeout
        self.requests = 0
        self.closed = False
        ctx = multiprocessing.get_context('spawn')
        self.scene_usage = ctx.Array('q', [0, 0])
        self.worker_manifest, self.worker_rows, self.renderer_type = (manifest, worker_rows, renderer_type)
        try:
            for index in range(capacity if cpu_mesh else workers):
                size = 1 if cpu_mesh else capacity // workers + (index < capacity % workers)
                worker = dict(process=None, pipe=None, capacity=size, cache_key='objectnav-' + uuid.uuid4().hex, keys=OrderedDict(), executor=ThreadPoolExecutor(1), active_since=None, pending=0, cached_scenes=0, scene_loads=0, evictions=0, error=None)
                self.workers.append(worker)
                if not self.cache:
                    self._start_worker(worker)
        except BaseException:
            self.close()
            raise

    def _stop_worker(self, worker):
        process, pipe = (worker['process'], worker['pipe'])
        if process is not None:
            if process.is_alive():
                process.terminate()
            process.join(5)
            if process.is_alive():
                process.kill()
                process.join(5)
        if process is not None and process.is_alive():
            raise RuntimeError(f'render worker {process.pid} survived termination; refusing context replacement')
        if pipe is not None:
            pipe.close()
        worker.update(process=None, pipe=None, cached_scenes=0)

    def _start_worker(self, worker, lease=None):
        ctx = multiprocessing.get_context('spawn')
        parent, child = ctx.Pipe()
        process = ctx.Process(target=render_worker, args=(child, self.worker_manifest, worker['capacity'], self.renderer_type, self.worker_rows, None if self.cache else self.scene_usage), daemon=True)
        process.start()
        child.close()
        worker.update(process=process, pipe=parent)
        if lease:
            lease.bind(process.pid)
        if not parent.poll(90) or not parent.recv().get('ready'):
            raise RuntimeError('render worker failed to initialize')

    def _request(self, worker, payload):
        with self.render_slots:
            with self.lock:
                worker['active_since'] = time.monotonic()
            try:
                if self.cache:
                    row = self.rows[payload['asset_id']]
                    key = json.dumps([row['asset_path'], camera_spec(row, payload.get('camera_profile'))], sort_keys=True)
                    with self.cache.lease(worker['cache_key'], key) as lease:
                        if lease.fresh:
                            self._stop_worker(worker)
                            self._start_worker(worker, lease)
                        result = self._request_with_slot(worker, payload)
                        lease.loaded()
                        return result
                return self._request_with_slot(worker, payload)
            except Exception as exc:
                with self.lock:
                    worker['error'] = str(exc) or type(exc).__name__
                transport = isinstance(exc, RuntimeError) and isinstance(exc.__cause__, (EOFError, OSError, TimeoutError))
                if self.cache and transport and (worker['process'] is not None) and (worker.get('recoveries', 0) < 2):
                    self._stop_worker(worker)
                    self.cache.drop(worker['cache_key'])
                    with self.lock:
                        worker['keys'].clear()
                        worker['recoveries'] = worker.get('recoveries', 0) + 1
                    print('[render-worker-recovery] ' + json.dumps(dict(family='objectnav', key=worker['cache_key'], error=str(exc), proof='dedicated child terminated; cache lease released')), flush=True)
                    with self.lock:
                        worker['error'] = None
                raise
            finally:
                with self.lock:
                    worker['active_since'] = None
                    worker['pending'] -= 1

    def _request_with_slot(self, worker, payload):
        try:
            worker['pipe'].send(payload)
            if not worker['pipe'].poll(self.timeout):
                raise TimeoutError('render worker deadline exceeded')
            reply = worker['pipe'].recv()
        except (EOFError, OSError, TimeoutError) as exc:
            pid = worker['process'].pid if worker['process'] is not None else None
            print('[render-worker-failure] ' + json.dumps(dict(family='objectnav', pid=pid, process_state=process_state(pid) if pid else None, error=str(exc))), flush=True)
            with self.lock:
                worker['error'] = str(exc) or type(exc).__name__
                if worker['process'] is not None and (not worker['process'].is_alive()):
                    worker['error'] += f"; exitcode={worker['process'].exitcode}"
            raise RuntimeError('render worker unavailable: ' + worker['error']) from exc
        with self.lock:
            worker['cached_scenes'] = reply['cached_scenes']
            worker['scene_loads'] = reply['scene_loads']
            worker['evictions'] = reply['evictions']
            if 'error' not in reply:
                self.requests += 1
        if 'error' in reply:
            raise ValueError(reply['error'])
        return reply['observation']

    def render(self, payload):
        row = self.rows[payload['asset_id']]
        cam = camera_spec(row, payload.get('camera_profile'))
        key = (row['asset_path'], json.dumps(cam, sort_keys=True))
        with self.lock:
            if self.closed:
                raise RuntimeError('render pool is closed')
            worker = next((w for w in self.workers if key in w['keys']), None)
            if worker is None:
                available = [w for w in self.workers if len(w['keys']) < w['capacity']]
                worker = min(available or self.workers, key=lambda w: (w['pending'], len(w['keys'])))
                if len(worker['keys']) >= worker['capacity']:
                    worker['keys'].popitem(last=False)
            worker['keys'][key] = None
            worker['keys'].move_to_end(key)
            worker['pending'] += 1
            future = worker['executor'].submit(self._request, worker, payload)
        return future.result()

    def health(self):
        now = time.monotonic()
        with self.lock:
            workers = [dict(pid=w['process'].pid if w['process'] else None, alive=w['process'] is None or w['process'].is_alive() or bool(self.cache and self.cache.retired(w['cache_key'])), exitcode=w['process'].exitcode if w['process'] else None, cached_scenes=0 if self.cache and self.cache.retired(w['cache_key']) else w['cached_scenes'], capacity=w['capacity'], pending=w['pending'], busy_seconds=0 if w['active_since'] is None else now - w['active_since'], scene_loads=w['scene_loads'], evictions=w['evictions'], recoveries=w.get('recoveries', 0), error=w['error']) for w in self.workers]
            usage_lock = self.scene_usage.get_lock()
            accounting_ok = usage_lock.acquire(timeout=0.05)
            loaded_scene_slots = peak_loaded_scene_slots = None
            if accounting_ok:
                try:
                    loaded_scene_slots, peak_loaded_scene_slots = self.scene_usage[:]
                finally:
                    usage_lock.release()
            if self.cache:
                loaded_scene_slots = sum((w['cached_scenes'] for w in workers))
                peak_loaded_scene_slots = self.cache.health()['peak_slots']
            return dict(ok=not self.closed and accounting_ok and all((w['alive'] and (not w['error']) and (w['busy_seconds'] < self.timeout) for w in workers)), cached_scenes=sum((w['cached_scenes'] for w in workers)), loaded_scene_slots=loaded_scene_slots, peak_loaded_scene_slots=peak_loaded_scene_slots, scene_accounting_ok=accounting_ok, cache_capacity=self.capacity, render_workers=self.render_concurrency, worker_processes=len(workers), scene_loads=sum((w['scene_loads'] for w in workers)), evictions=sum((w['evictions'] for w in workers)), requests=self.requests, workers=workers, **dict(shared_cache=self.cache.health()) if self.cache else {})

    def close(self):
        self.closed = True
        for worker in self.workers:
            worker['executor'].shutdown(wait=True, cancel_futures=True)
            if self.cache:
                self.cache.drop(worker['cache_key'])
            self._stop_worker(worker)

def main(*, catalog_loader=None, backend='objectnav'):
    cpu_mesh = os.environ.get('OBJECTNAV_MESH_ONLY') == '1'
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--port', type=int, default=7041)
    ap.add_argument('--cache-size', type=int, default=20 if cpu_mesh else 32)
    ap.add_argument('--workers', type=int, default=16 if cpu_mesh else 8)
    args = ap.parse_args()
    try:
        validate_pool_limits(args.cache_size, args.workers, cpu_mesh=cpu_mesh)
    except ValueError as exc:
        ap.error(str(exc))
    renderer = RenderPool(args.manifest, args.cache_size, args.workers, catalog_loader=catalog_loader)
    admission = threading.BoundedSemaphore(32)

    class Handler(BaseHTTPRequestHandler):

        def do_GET(self):
            if self.path != '/health':
                self.send_error(404)
                return
            health = renderer.health()
            body = json.dumps(dict(**health, protocol=1, stateless=True, hostname=socket.gethostname(), backend=backend, job_id=socket.gethostname().split('-master-')[0] if '-master-' in socket.gethostname() else None, assets=len(renderer.rows), cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'), manifest=str(Path(args.manifest).resolve()))).encode()
            self.send_response(200 if health['ok'] else 503)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != '/render':
                self.send_error(404)
                return
            slots = admission
            if not slots.acquire(blocking=False):
                self.send_error(503, 'render queue full')
                return
            try:
                n = int(self.headers.get('Content-Length', '0'))
                if not 0 < n < 16384:
                    raise ValueError('invalid body size')
                payload = json.loads(self.rfile.read(n))
                started = time.monotonic()
                obs = renderer.render(payload)
                out = io.BytesIO()
                np.savez_compressed(out, request_id=payload['request_id'], **obs)
                body = out.getvalue()
                self.send_response(200)
                self.send_header('Content-Type', 'application/octet-stream')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                print(json.dumps(dict(event='render', asset_id=payload['asset_id'], seconds=round(time.monotonic() - started, 3))), flush=True)
            except Exception as exc:
                self.send_error(400, str(exc))
                print(repr(exc), flush=True)
            finally:
                slots.release()

        def log_message(self, *args):
            pass

    class Server(ThreadingHTTPServer):
        request_queue_size = 128
        daemon_threads = True
    server = Server(('0.0.0.0', args.port), Handler)
    try:
        server.serve_forever()
    finally:
        renderer.close()
        server.server_close()
if __name__ == '__main__':
    main()
