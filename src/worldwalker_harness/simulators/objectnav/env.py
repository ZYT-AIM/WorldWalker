import io
import json
from .catalog_io import read_catalog
from .camera import camera_spec, default_profile
from .categories import select_category, SOURCE_CATEGORIES, OFFICIAL_CATEGORIES
import math
import os
import threading
from types import SimpleNamespace
from urllib.request import Request
import uuid
import numpy as np
from worldwalker_harness.simulators.hsim.env import HabSceneEnv, SimFacade, Instruction

class RemoteSim(SimFacade):
    _remote_render_installed=True
    _remote_defer_depth=0
    _remote_deferred_steps=0
    _sensor_suite=SimpleNamespace(get_observations=lambda raw:raw)
    def __init__(self,sim,row,url,camera_profile=None):
        super().__init__(sim);self.row=row;self.url=url;self._last=None
        self.camera_profile=default_profile() if camera_profile is None else camera_profile
        self.habitat_config=SimpleNamespace(scene=row['scene'])
    def get_agent_state(self,agent_id=0):
        import quaternion
        state=super().get_agent_state(agent_id)
        cam=state.position+quaternion.rotate_vectors(state.rotation,[0,self.row['camera']['camera_height_m'],0])
        state.sensor_states={k:SimpleNamespace(position=cam,rotation=state.rotation) for k in ['rgb','depth']}
        return state
    def get_sensor_observations(self):
        from habitat_sim.utils.common import quat_to_coeffs
        if self._remote_defer_depth and self._last is not None:
            self._remote_deferred_steps+=1
            return self._last
        state = self.get_agent_state()
        self._last = self._render_pose(state.position.tolist(), quat_to_coeffs(state.rotation).tolist(),
                                       self.camera_profile)
        return self._last

    def capture_four_views(self):
        from worldwalker_harness.simulators.four_views import capture_rotated

        state = self.get_agent_state()
        return capture_rotated(
            state.position, state.rotation,
            lambda position, rotation, _want_depth, timeout: self._render_pose(
                position, rotation, "four-view", timeout=timeout
            ),
        )

    def _render_pose(self, position, rotation, camera_profile, *, timeout=600):
        rid = uuid.uuid4().hex
        payload = dict(asset_id=self.row.get('render_asset_id', self.row['logical_id']),
                       request_id=rid, position=position, rotation=rotation, camera_profile=camera_profile)
        req=Request(self.url+'/render',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
        from .transport import render_bytes
        body=render_bytes(req,timeout=timeout)
        with np.load(io.BytesIO(body),allow_pickle=False) as z:
            if str(z['request_id'])!=rid:raise ValueError('render identity mismatch')
            if camera_profile != "source" and ('camera_profile' not in z or str(z['camera_profile']) != camera_profile):
                raise ValueError('ObjectNav render camera profile mismatch; restart the renderer')
            return {k: z[k].copy() for k in ('rgb', 'depth')}

class ObjectNavEnv(HabSceneEnv):
    episode_selector = 'OBJECTNAV_EPISODE'
    remote_sim_class = RemoteSim
    def load_rows(self, manifest, category):
        rows = select_category(read_catalog(manifest or os.environ['OBJECTNAV_MANIFEST'], category), category)
        if any(r['category'] not in SOURCE_CATEGORIES or r.get('scoring') != 'official_category_viewpoints' for r in rows):
            raise ValueError('ObjectNav requires an official dataset category')
        return rows

    def __init__(self,manifest=None,url=None,category=None,camera_profile=None):
        import habitat_sim as hs
        from habitat_sim.utils.common import quat_from_coeffs,quat_rotate_vector
        self._hs=hs;self._quat_from_coeffs=quat_from_coeffs;self._quat_rotate=quat_rotate_vector
        self.camera_profile=default_profile() if camera_profile is None else camera_profile
        self.rows=self.load_rows(manifest, category)
        selected=os.environ.get(self.episode_selector)
        if selected:self.rows=[r for r in self.rows if r['logical_id']==selected]
        if not self.rows:raise ValueError('empty ObjectNav catalog')
        self.episodes=[SimpleNamespace(episode_id=r['episode_id'],scene=r['scene'],scene_id=r['asset_path'],instruction=Instruction(r['instruction']),start_position=r['start_position'],start_rotation=r['start_rotation'],info={'scoring':r['scoring']},record=r) for r in self.rows]
        self.current_episode=self.episodes[0];self.url=(url or os.environ.get('OBJECTNAV_RENDER_URL','http://127.0.0.1:7041')).rstrip('/')
        self.scene=None;self.sim=None;self._lock=threading.Lock();self._map_cache={};self._map_inv={}
        self.max_episode_steps=0;self.want_depth=True;self._steps=0;self._stopped=False;self.trail=[];self.collisions=0
        self._use_scene(self.current_episode.scene)
    def seed(self,value):self._seed=int(value)
    @property
    def _elapsed_steps(self):return self._steps
    def _use_scene(self,scene):
        row=self.current_episode.record
        if self.sim is not None and self.sim.row['logical_id']==row['logical_id']:return
        if self.sim is not None:self.sim.close()
        hs=self._hs;cfg=hs.SimulatorConfiguration();cfg.scene_id='NONE';cfg.create_renderer=False;cfg.enable_physics=False
        a=hs.agent.AgentConfiguration();a.sensor_specifications=[]
        official=row['category'] in OFFICIAL_CATEGORIES
        if official:a.height=row['agent']['height_m'];a.radius=row['agent']['radius_m']
        forward=row.get('forward_step_m',.25);turn=row.get('turn_angle_deg',30.)
        a.action_space={i:hs.agent.ActionSpec(name,hs.agent.ActuationSpec(amount=amount)) for i,name,amount in [(1,'move_forward',forward),(2,'turn_left',turn),(3,'turn_right',turn)]}
        sim=hs.Simulator(hs.Configuration(cfg,[a]))
        if not sim.pathfinder.load_nav_mesh(row['navmesh']):sim.close();raise ValueError('source navmesh failed to load')
        if official:sim.get_agent(0).controls.move_filter_fn=sim.pathfinder.try_step_no_sliding
        self.sim=self.remote_sim_class(sim,row,self.url,self.camera_profile);self.scene=scene
        cam=camera_spec(row,self.camera_profile);self._geom=dict(width=cam['width'],height=cam['height'],hfov=cam['hfov_deg'],sensor_height=cam['camera_height_m'],forward_step=forward,turn_angle=turn)
        if official:
            from .official import goal_viewpoints
            self._goal_viewpoints=goal_viewpoints(row)
        self._map_cache.clear();self._map_inv.clear()
    def _resolve_spawn(self,ep):pass
    def reset(self):
        obs=super().reset();self._initial_distance=self.distance();self._minimum_distance=self._initial_distance
        if not math.isfinite(self._initial_distance):raise ValueError('source start/goal disconnected on source navmesh')
        return obs
    def step(self,action,**kwargs):
        obs=super().step(action,**kwargs)
        self._minimum_distance=min(self._minimum_distance,self.distance())
        if self.sim._remote_defer_depth:return {'_render_deferred':True}
        return obs
    def distance(self):
        q=self._hs.MultiGoalShortestPath()
        q.requested_ends=self._goal_viewpoints
        q.requested_start=self._position()
        return float(q.geodesic_distance) if self.sim.pathfinder.find_path(q) else float('inf')
    def get_metrics(self):
        d=super().get_metrics();distance=self.distance();radius=self.current_episode.record['success_distance_m']
        within=distance<radius
        oracle=self._minimum_distance<radius
        success=self._stopped and within;length=d['path_length_m'];initial=self._initial_distance
        d.update(distance_to_goal=distance,success=float(success),spl=float(success)*initial/max(initial,length,1e-8),oracle_success=float(oracle),oracle_navigation_error=self._minimum_distance)
        return d
    def description_of(self,scene):
        return 'Official ObjectNav / complete category goal viewpoints'

    def _viewer_goals(self):
        row = self.current_episode.record
        return np.asarray(self._goal_viewpoints, dtype=np.float32), row['success_distance_m'], dict(inclusive=False)

    def render_top_down(self, size=512, trail=True, show_goal=False):
        image = super().render_top_down(size=size, trail=trail, show_goal=False)
        if not show_goal:
            return image
        from PIL import Image
        from .goal_map import goal_overlay
        points, radius, options = self._viewer_goals()
        base, to_px = self._top_down_base(size)
        _, _, from_px = self._map_inv[self.scene]
        key = (id(base), size, points.tobytes(), radius, tuple(sorted(options.items())))
        cached = getattr(self, '_viewer_goal_overlay', None)
        if cached is None or cached[0] != key:
            layer = goal_overlay(base, to_px, from_px, float(self._position()[1]),
                                 points, radius, self.sim.pathfinder,
                                 self._hs.MultiGoalShortestPath, **options)
            self._viewer_goal_overlay = (key, layer)
        return np.asarray(Image.alpha_composite(Image.fromarray(image).convert('RGBA'),
                                                 self._viewer_goal_overlay[1]).convert('RGB'))

    def title_of(self,scene):return scene
