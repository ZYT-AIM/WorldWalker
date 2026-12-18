import atexit
from collections import OrderedDict
from concurrent.futures import Future
import io
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import queue
import threading


def render_observation(renderer, request, pose):
    c, q = request['camera'], pose['rotation_wxyz']
    if request['kind'] == 'objectnav':
        renderer.rows = {'replay': dict(asset_path=str(Path(request['root'])/request['scene']),
                                       asset_type='mesh', camera=c)}
        return renderer.render(dict(asset_id='replay', camera_profile='source',
                                    position=pose['position'], rotation=q[1:]+q[:1]))
    sensors = [dict(uuid=name, type=kind, resolution=[c['height'], c['width']],
                    hfov=c['hfov_deg'], position=[0., c['camera_height_m'], 0.], orientation=[0.,0.,0.])
               for name, kind in [('rgb','COLOR'),('depth','DEPTH')]]
    return renderer.render(dict(scene=request['scene'], position=pose['position'],
                                rotation=q[1:]+q[:1], sensors=sensors))


def render_worker(connection):
    os.environ.update(EGL_PLATFORM='surfaceless', LIBGL_ALWAYS_SOFTWARE='1',
                      MESA_LOADER_DRIVER_OVERRIDE='llvmpipe', HABITAT_SIM_GPU_DEVICE_ID='-1',
                      LP_NUM_THREADS='4', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                      MAGNUM_LOG='quiet', HABITAT_SIM_LOG='quiet')
    from PIL import Image
    from worldwalker_harness.simulators.remote_habitat.server import Renderer
    renderer, root, kind = None, None, None
    targets = OrderedDict()
    try:
        while True:
            request = connection.recv()
            if request is None:
                break
            try:
                if request['root'] != root or request['kind'] != kind:
                    if renderer is not None:
                        renderer.close()
                    root = request['root']
                    kind = request['kind']
                    if kind == 'objectnav':
                        from worldwalker_harness.simulators.objectnav.render import Renderer as ObjectRenderer
                        renderer = ObjectRenderer(None, capacity=1, rows=[])
                    else:
                        renderer = Renderer(root, cache_size=1)
                c, p = request['camera'], request['pose']
                target = p.get('visual_target')
                marker = None
                if target:
                    from .overlays import resolve_target, draw_target
                    key = json.dumps([root,request['scene'],c,target],sort_keys=True)
                    if key not in targets:
                        source_obs = render_observation(renderer,request,target['source_pose'])
                        targets[key] = resolve_target(target,source_obs,c)
                        while len(targets)>128:
                            targets.popitem(last=False)
                    marker = targets[key]
                obs = render_observation(renderer,request,p)
                image = Image.fromarray(obs['rgb'][..., :3])
                if marker:
                    image = draw_target(image,p,c,obs,marker)
                buffer = io.BytesIO()
                image.save(buffer, format='JPEG', quality=90)
                connection.send((True, buffer.getvalue()))
            except Exception as exc:
                connection.send((False, type(exc).__name__+': '+str(exc)))
    except (EOFError, BrokenPipeError):
        pass
    finally:
        if renderer is not None:
            renderer.close()
        connection.close()


class FrameRenderer:
    def __init__(self, cache=None):
        self.lock = threading.Lock()
        self.workers = None
        self.available = queue.Queue()
        self.cache = OrderedDict()
        self.cache_bytes = 0
        self.inflight = {}
        self.closed = False
        self.disk = cache
        self.pending = None
        self.preparation_error = {}
        self.prepare_event = threading.Event()
        self.prepare_thread = None
        self.foreground = 0
        atexit.register(self.close)

    def _start(self):
        context = multiprocessing.get_context('spawn')
        self.workers = []
        for _ in range(2):
            parent, child = context.Pipe()
            process = context.Process(target=render_worker, args=(child,), daemon=True)
            process.start()
            child.close()
            worker = dict(process=process, pipe=parent, failed=None)
            self.workers.append(worker)
            self.available.put(worker)

    @staticmethod
    def cache_key(episode):
        payload = ["replay-jpeg-v1", episode['plan']['id'], episode['plan']['revision'],
                   str(episode['asset_root']), episode['scene'], episode['kind'], episode['camera']]
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def prepare(self, episode):
        if self.disk is None:
            return
        with self.lock:
            self.pending = episode
            if self.prepare_thread is None:
                self.prepare_thread = threading.Thread(target=self._prepare_loop, daemon=True)
                self.prepare_thread.start()
        self.prepare_event.set()

    def preparation(self, episode):
        key = self.cache_key(episode)
        indices = list(dict.fromkeys(episode['plan']['frames']))
        stats = self.disk.stats(key, indices) if self.disk else dict(cached=0, bytes=0, limit_bytes=0)
        return dict(stats, total=len(indices), error=self.preparation_error.get(key, ''),
                    active=self.pending is episode)

    def _prepare_loop(self):
        while not self.closed:
            self.prepare_event.wait(1)
            self.prepare_event.clear()
            episode = self.pending
            if episode is None:
                continue
            key = self.cache_key(episode)
            try:
                for index in dict.fromkeys(episode['plan']['frames']):
                    if self.closed or self.pending is not episode:
                        break
                    if self.disk.contains(key, index):
                        continue
                    while self.foreground and not self.closed and self.pending is episode:
                        self.prepare_event.wait(.1)
                        self.prepare_event.clear()
                    if self.closed or self.pending is not episode:
                        break
                    self.frame(episode, index, background=True)
            except Exception as exc:
                self.preparation_error[key] = str(exc)
            finally:
                with self.lock:
                    if self.pending is episode:
                        self.pending = None

    def frame(self, episode, index, background=False):
        if not background:
            with self.lock:
                self.foreground += 1
        try:
            return self._frame(episode, index)
        finally:
            if not background:
                with self.lock:
                    self.foreground -= 1

    def _frame(self, episode, index):
        key = (episode['plan']['id'], episode['plan']['revision'], index)
        with self.lock:
            pending = self.inflight.get(key)
            owner = pending is None
            if owner:
                pending = self.inflight[key] = Future()
        if not owner:
            return pending.result()
        try:
            image = self._render_frame(episode, index)
            pending.set_result(image)
            return image
        except BaseException as exc:
            pending.set_exception(exc)
            raise
        finally:
            with self.lock:
                self.inflight.pop(key, None)

    def _render_frame(self, episode, index):
        plan = episode['plan']
        if not 0 <= index < len(plan['poses']):
            raise ValueError('Unknown replay frame')
        key = (plan['id'], plan['revision'], index)
        with self.lock:
            if self.closed:
                raise RuntimeError('Replay renderer closed')
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
        disk_key = self.cache_key(episode)
        if self.disk:
            image = self.disk.get(disk_key, index)
            if image is not None:
                self._remember(key, image)
                return image
        with self.lock:
            if self.workers is None:
                self._start()
        try:
            worker = self.available.get(timeout=120)
        except queue.Empty:
            raise RuntimeError('Replay renderer busy. Try again later.') from None
        try:
            if worker['failed'] or not worker['process'].is_alive():
                raise RuntimeError(worker['failed'] or 'Replay rendering process exited')
            worker['pipe'].send(dict(root=str(episode['asset_root']), scene=episode['scene'], kind=episode['kind'],
                                    camera=episode['camera'], pose=plan['poses'][index]))
            if not worker['pipe'].poll(120):
                worker['failed'] = 'Replay render timed out without restarting'
                worker['process'].terminate()
                raise RuntimeError(worker['failed'])
            ok, image = worker['pipe'].recv()
            if not ok:
                raise RuntimeError(image)
        except (OSError, EOFError) as exc:
            worker['failed'] = 'Replay renderer disconnected without restarting'
            raise RuntimeError(worker['failed']) from exc
        finally:
            self.available.put(worker)
        if self.disk:
            self.disk.put(disk_key, index, image)
        self._remember(key, image)
        return image

    def _remember(self, key, image):
        with self.lock:
            if key not in self.cache:
                self.cache[key] = image
                self.cache_bytes += len(image)
            while self.cache_bytes > 96*1024*1024:
                _, old = self.cache.popitem(last=False)
                self.cache_bytes -= len(old)

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            self.prepare_event.set()
            workers = self.workers or []
        for worker in workers:
            process = worker['process']
            if process.is_alive():
                process.terminate()
            process.join(3)
            if process.is_alive():
                process.kill()
                process.join(1)
            worker['pipe'].close()
