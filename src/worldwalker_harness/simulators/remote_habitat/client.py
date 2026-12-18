import io
import json
import os
from pathlib import Path
import random
import time
import uuid
from types import SimpleNamespace
from urllib.request import Request, ProxyHandler, build_opener
from urllib.error import HTTPError, URLError

import numpy as np


def render_response(url, payload, timeout=600, *, retry=True):
    deadline = time.monotonic() + timeout
    request = Request(url.rstrip('/') + '/render', data=json.dumps(payload).encode(),
                      headers={'Content-Type': 'application/json'})
    opener = build_opener(ProxyHandler({}))
    if not retry:
        with opener.open(request, timeout=timeout) as response:
            return response.read(32 * 1024 * 1024)
    delay = .25
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('stateless render transport budget exhausted')
        try:
            with opener.open(request, timeout=remaining) as response:
                return response.read(32 * 1024 * 1024)
        except HTTPError as exc:
            if exc.code not in (429, 502, 503, 504):
                raise
            exc.close()
        except (URLError, ConnectionError, TimeoutError):
            pass
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('stateless render transport budget exhausted')
        time.sleep(min(remaining, random.uniform(delay / 2, delay)))
        delay = min(delay * 2, 5.)


def install(url=None):
    url = url or os.environ.get('VLN_HABITAT_RENDER_URL')
    if not url:
        return
    from habitat.sims.habitat_simulator.habitat_simulator import HabitatSim
    from habitat_sim.utils.common import quat_to_coeffs
    if getattr(HabitatSim, '_remote_render_installed', False):
        return
    create = HabitatSim.create_sim_config
    get_state = HabitatSim.get_agent_state
    original_reconfigure = HabitatSim.reconfigure
    original_step = HabitatSim.step

    def reconfigure(self, habitat_config, ep_info=None, should_close_on_new_scene=True):
        return original_reconfigure(self, habitat_config, ep_info, should_close_on_new_scene=False)

    def state_with_sensors(self, agent_id=0):
        import quaternion
        state = get_state(self, agent_id)
        for spec in getattr(self, '_remote_specs', []):
            if any(float(v) != 0 for v in spec['orientation']):
                raise ValueError('remote navigation adapter currently requires untilted RGB/depth cameras')
            state.sensor_states[spec['uuid']] = SimpleNamespace(
                position=state.position + quaternion.rotate_vectors(state.rotation, spec['position']),
                rotation=state.rotation)
        return state

    def config(self, suite):
        cfg = create(self, suite)
        self._remote_last_raw = None
        specs = cfg.agents[0].sensor_specifications
        self._remote_specs = [dict(uuid=s.uuid, type=s.sensor_type.name,
                                   resolution=[int(v) for v in s.resolution], hfov=float(s.hfov),
                                   position=[float(v) for v in s.position],
                                   orientation=[float(v) for v in s.orientation]) for s in specs]
        self._remote_scene = str(Path(cfg.sim_cfg.scene_id).resolve())
        cfg.agents[0].sensor_specifications = []
        cfg.sim_cfg.create_renderer = False
        return cfg

    def render_pose(scene, position, rotation, sensors, timeout=None):
        request_id = uuid.uuid4().hex
        payload = dict(request_id=request_id, scene=scene, position=position,
                       rotation=rotation, sensors=sensors)
        timeout = float(os.environ.get("VLN_RENDER_TIMEOUT", "600")) if timeout is None else timeout
        body = render_response(url, payload, timeout,
                               retry=os.environ.get('VLN_RENDER_RETRY') == '1')
        with np.load(io.BytesIO(body), allow_pickle=False) as arrays:
            if str(arrays['request_id']) != request_id:
                raise RuntimeError('remote rendering response identity mismatch')
            return {key: arrays[key].copy() for key in arrays.files if key != 'request_id'}

    def capture_four_views(self):
        from worldwalker_harness.simulators.four_views import HFOV, capture_rotated

        state = self.get_agent_state()
        scene = '/'.join(Path(self._remote_scene).parts[-2:])
        sensors = [dict(spec, hfov=HFOV, resolution=[480, 640]) for spec in self._remote_specs]
        color = [spec for spec in sensors if spec['type'] == 'COLOR']
        return capture_rotated(
            state.position, state.rotation,
            lambda position, rotation, want_depth, timeout: render_pose(
                scene, position, rotation, sensors if want_depth else color, timeout
            ),
        )

    def observe(self, agent_ids=0):
        if isinstance(agent_ids, (list, tuple, range)):
            return {agent_id: observe(self, agent_id) for agent_id in agent_ids}
        if agent_ids != 0:
            raise ValueError('remote Habitat adapter supports one agent per private Env')
        if getattr(self, '_remote_defer_depth', 0):
            cached = getattr(self, '_remote_last_raw', None)
            if cached is None:
                raise RuntimeError('batch motion requires an initial observation')
            return dict(cached)
        state = self.get_agent_state()
        scene = '/'.join(Path(self._remote_scene).parts[-2:])
        raw = render_pose(scene, state.position.tolist(), quat_to_coeffs(state.rotation).tolist(),
                          self._remote_specs)
        self._remote_last_raw = raw
        return dict(raw)

    def step(self, action):
        observations = original_step(self, action)
        if getattr(self, '_remote_defer_depth', 0):
            self._remote_deferred_steps = getattr(self, '_remote_deferred_steps', 0) + 1
            observations = {k: v for k, v in observations.items() if k not in ('rgb', 'depth')}
            observations['_render_deferred'] = True
        return observations

    HabitatSim.step = step
    HabitatSim.create_sim_config = config
    HabitatSim.get_sensor_observations = observe
    HabitatSim.capture_four_views = capture_four_views
    HabitatSim.get_agent_state = state_with_sensors
    HabitatSim.reconfigure = reconfigure
    HabitatSim._remote_render_installed = True
