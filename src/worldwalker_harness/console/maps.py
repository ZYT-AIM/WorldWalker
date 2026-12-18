
import math
import numpy as np


class MapsMethods:
    def render_map(self, tdm, show_goal=False):
        if self.base_maps is None or not isinstance(tdm, dict) or "map" not in tdm:
            return None
        from worldwalker_harness.simulators.habitat_topdown import agent_map_raster

        m = (
            np.asarray(tdm["map"], dtype=np.uint8)
            if show_goal
            else agent_map_raster(tdm["map"])
        )
        fog = tdm.get("fog_of_war_mask")
        if fog is not None:
            fog = np.asarray(fog)
        rgb = self.base_maps.colorize_topdown_map(
            m, fog, fog_of_war_desat_amount=self.FOG_DIM
        )
        coords = tdm.get("agent_map_coord")
        angles = tdm.get("agent_angle")
        if coords is not None:
            coords = np.atleast_2d(np.asarray(coords))
            angles = (
                np.atleast_1d(np.asarray(angles))
                if angles is not None
                else [0.0] * len(coords)
            )
            for i, pos in enumerate(coords):
                rgb = self.base_maps.draw_agent(
                    image=rgb,
                    agent_center_coord=(int(pos[0]), int(pos[1])),
                    agent_rotation=float(angles[i]),
                    agent_radius_px=max(4, min(rgb.shape[0], rgb.shape[1]) // 40),
                )
        if rgb.shape[0] > rgb.shape[1]:
            rgb = np.rot90(rgb, 1)
            self.MAP_GEOM.update(kind="habitat", rot=True, shape=m.shape[:2])
        else:
            self.MAP_GEOM.update(kind="habitat", rot=False, shape=m.shape[:2])
        return rgb

    def top_down_view(self, env, info, show_goal=False):
        own = getattr(env, "render_top_down", None)
        if own is not None:
            self.MAP_GEOM.update(kind="env", rot=False, shape=(0, 0))
            return own(show_goal=show_goal)
        tdm = info.get("top_down_map")
        if show_goal:
            from worldwalker_harness.simulators.vlnce_training import reference_map

            tdm = reference_map(env, tdm, self.base_maps)
        return self.render_map(tdm, show_goal=show_goal)

    def map_heading_degrees(self, env, info):
        own = getattr(env, "map_heading_degrees", None)
        if own is not None:
            return float(own()) % 360.0
        tdm = info.get("top_down_map")
        if not isinstance(tdm, dict):
            return 0.0
        angles = tdm.get("agent_angle")
        if angles is None:
            return 0.0
        angle = float(np.atleast_1d(np.asarray(angles))[0])
        heading = 180.0 - math.degrees(angle)
        m = np.asarray(tdm.get("map"))
        if m.ndim >= 2 and m.shape[0] > m.shape[1]:
            heading -= 90.0
        return heading % 360.0

    def map_click_world(self, env, fx, fy):
        fx = min(1.0, max(0.0, float(fx)))
        fy = min(1.0, max(0.0, float(fy)))
        if self.MAP_GEOM["kind"] == "env":
            own = getattr(env, "map_to_world", None)
            return None if own is None else own(fx, fy)
        if self.MAP_GEOM["kind"] != "habitat" or self.base_maps is None:
            return None
        rows, cols = self.MAP_GEOM["shape"]
        if rows < 2 or cols < 2:
            return None
        nr, nc = (fx, 1.0 - fy) if self.MAP_GEOM["rot"] else (fy, fx)
        z, x = self.base_maps.from_grid(
            nr * (rows - 1),
            nc * (cols - 1),
            (rows, cols),
            pathfinder=env.sim.pathfinder,
        )
        y = float(env.sim.get_agent_state().position[1])
        p = np.asarray(
            env.sim.pathfinder.snap_point(np.array([x, y, z], dtype=np.float32)),
            dtype=float,
        )
        return None if not np.all(np.isfinite(p)) else p

    def do_goto(self, env, obs, fx, fy):
        try:
            p = self.map_click_world(env, fx, fy)
        except Exception as exc:
            self.push_event("err", text=f"Could not locate map position: {exc}")
            return obs
        if p is None:
            self.push_event("sys", text="That position is unreachable. Select a point on traversable ground.")
            return obs
        own = getattr(env, "teleport", None)
        try:
            if own is not None:
                new = own(p)
            else:
                new = self._habitat_teleport(env, p)
        except Exception as exc:
            self.push_event("err", text=f"Teleport failed: {exc}")
            return obs
        obs = new or obs
        st = env.sim.get_agent_state().position
        self.push_event(
            "sys", text="Teleported to (%.2f, %.2f)" % (float(st[0]), float(st[2]))
        )
        self.refresh(env, obs, self.STATE["step"], force_map=True)
        return obs

    def _habitat_teleport(self, env, p):
        rot = env.sim.get_agent_state().rotation
        env.sim.set_agent_state(p, rot)
        obs = env.sim.get_observations_at(p, rot, keep_agent_at_new_pose=True)
        tdm = getattr(env.task.measurements, "measures", {}).get("top_down_map")
        if tdm is not None and getattr(tdm, "_previous_xy_location", None) is not None:
            tdm._previous_xy_location = [None] * len(tdm._previous_xy_location)
        env.task.measurements.update_measures(
            episode=env.current_episode, action=None, task=env.task, observations=obs
        )
        return obs
