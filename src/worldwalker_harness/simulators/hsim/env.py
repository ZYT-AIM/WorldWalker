
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from worldwalker_harness.simulators.map_drawing import draw_agent_arrow

STOP, MOVE_FORWARD, TURN_LEFT, TURN_RIGHT = 0, 1, 2, 3


class SimFacade:

    def __init__(self, sim):
        self._sim = sim
        self.previous_step_collided = False

    def __getattr__(self, name):
        return getattr(self._sim, name)

    @property
    def agents(self):
        return [self._sim.get_agent(0)]

    def get_agent_state(self, agent_id: int = 0):
        return self._sim.get_agent(agent_id).get_state()

    def set_agent_state(self, position, rotation=None, agent_id: int = 0) -> bool:
        agent = self._sim.get_agent(agent_id)
        st = agent.get_state()
        st.position = np.asarray(position, dtype=np.float32)
        if rotation is not None:
            st.rotation = rotation
        agent.set_state(st)
        self.previous_step_collided = False
        return True


@dataclass
class Instruction:

    instruction_text: str


class HabSceneEnv:
    """Shared motion, observation and map operations for Habitat scenes."""

    def _obs(self, raw: dict) -> dict:
        out = {"rgb": np.asarray(raw["rgb"], dtype=np.uint8)[:, :, :3]}
        if "depth" in raw:
            out["depth"] = np.asarray(raw["depth"])
        return out

    def _position(self) -> np.ndarray:
        return np.asarray(self.sim.get_agent_state().position, dtype=float)

    def reset(self) -> dict:
        ep = self.current_episode
        self._use_scene(ep.scene)
        self._resolve_spawn(ep)
        rot = None
        if ep.start_rotation is not None:
            rot = self._quat_from_coeffs(
                np.asarray(ep.start_rotation, dtype=np.float32))
        self.sim.set_agent_state(ep.start_position, rot)
        self._stopped = False
        self._steps = 0
        self.collisions = 0
        self.trail = [self._position()]
        with self._lock:
            return self._obs(self.sim.get_sensor_observations())

    def step(self, action, **kwargs) -> dict:
        assert not self.episode_over, "episode is over; call reset()"
        aid = action if isinstance(action, int) else int(action.get("action"))
        with self._lock:
            if aid == STOP:
                self._stopped = True
            else:
                collided = bool(self.sim.agents[0].act(aid))
                self.sim.previous_step_collided = collided
                if collided:
                    self.collisions += 1
            obs = self._obs(self.sim.get_sensor_observations())
        self._steps += 1
        self.trail.append(self._position())
        return obs

    @property
    def episode_over(self) -> bool:
        if self._stopped:
            return True
        return self.max_episode_steps != 0 and self._steps >= self.max_episode_steps

    @property
    def forward_xz(self) -> np.ndarray:
        v = self._quat_rotate(self.sim.get_agent_state().rotation,
                              np.array([0.0, 0.0, -1.0]))
        return np.asarray([float(v[0]), 0.0, float(v[2])])

    def get_metrics(self) -> dict:
        f = self.forward_xz
        return {
            "distance_to_goal": float("nan"),
            "success": float("nan"),
            "spl": float("nan"),
            "steps": self._steps,
            "collisions": self.collisions,
            "position": self._position().tolist(),
            "heading_deg": round(math.degrees(math.atan2(-f[0], -f[2])), 1),
            "path_length_m": round(float(sum(
                np.linalg.norm(b - a) for a, b in zip(self.trail, self.trail[1:]))), 2),
            "top_down_map": None,
        }

    def close(self) -> None:
        try:
            self.sim.close()
        except Exception:
            pass

    def render_top_down(self, size: int = 512, trail: bool = True,
                        show_goal: bool = False) -> np.ndarray:
        from PIL import ImageDraw

        base, to_px = self._top_down_base(size)
        img = base.copy()
        d = ImageDraw.Draw(img)
        if trail and len(self.trail) > 1:
            d.line([to_px(p) for p in self.trail], fill=(90, 190, 255), width=2)
        p = self._position()
        cx, cy = to_px(p)
        tip = to_px(p + self.forward_xz * 1.0)
        d.line([(cx, cy), tip], fill=(255, 220, 0), width=3)
        draw_agent_arrow(d, (cx, cy), tip)
        return np.asarray(img)

    def map_heading_degrees(self, size: int = 512) -> float:
        _, to_px = self._top_down_base(size)
        position = self._position()
        center = to_px(position)
        tip = to_px(position + self.forward_xz)
        return math.degrees(math.atan2(tip[0] - center[0], center[1] - tip[1])) % 360.0

    def _top_down_base(self, size: int):
        from PIL import Image

        height = float(self._position()[1])
        cached = self._map_cache.get(self.scene)
        if cached is not None and cached[0] == size and len(cached) > 3 and abs(cached[3] - height) < 0.05:
            return cached[1], cached[2]
        pf = self.sim.pathfinder
        lo, hi = (np.asarray(b, dtype=float) for b in pf.get_bounds())
        span = max(hi[0] - lo[0], hi[2] - lo[2], 1e-6)
        pad = 8
        scale = (size - 2 * pad) / span
        mpp = 1.0 / scale

        def to_px(p):
            return (pad + (p[0] - lo[0]) * scale, pad + (p[2] - lo[2]) * scale)

        def from_px(px, py):
            return (lo[0] + (px - pad) / scale, lo[2] + (py - pad) / scale)

        mask = np.asarray(pf.get_topdown_view(mpp, height))
        rgb = np.full(mask.shape + (3,), (18, 20, 24), dtype=np.uint8)
        rgb[mask] = (86, 96, 112)
        img = Image.fromarray(rgb).resize(
            (max(1, int(round((hi[0] - lo[0]) * scale))),
             max(1, int(round((hi[2] - lo[2]) * scale)))), Image.NEAREST)
        canvas = Image.new("RGB", (size, size), (18, 20, 24))
        canvas.paste(img, (pad, pad))
        self._map_cache[self.scene] = (size, canvas, to_px, height)
        self._map_inv[self.scene] = (size, size, from_px)
        return canvas, to_px

    def map_to_world(self, fx: float, fy: float):
        self._top_down_base(512)
        w, h, from_px = self._map_inv[self.scene]
        x, z = from_px(fx * w, fy * h)
        y = float(self._position()[1])
        p = self.sim.pathfinder.snap_point(np.array([x, y, z], dtype=np.float32))
        p = np.asarray(p, dtype=float)
        return None if not np.all(np.isfinite(p)) else p

    def teleport(self, position) -> dict:
        with self._lock:
            self.sim.set_agent_state(np.asarray(position, dtype=np.float32))
            obs = self._obs(self.sim.get_sensor_observations())
        self.trail = [self._position()]
        return obs
