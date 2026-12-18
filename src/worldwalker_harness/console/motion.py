"""Motion operations owned by a navigation session."""

import time
import math
from worldwalker_harness.control import agent_tools as A
from worldwalker_harness.simulators.metrics import navigation_success


class MotionMethods:
    def set_trail(self, actions=None, moves=None, motion=None):
        """Publish simulator actions, measured movements and cumulative motion."""
        kw = {}
        if actions is not None:
            kw["actions"] = list(actions)
        if moves is not None:
            kw["moves"] = list(moves)
        if motion is not None:
            kw["motion"] = dict(motion)
        if kw:
            self.set_state(**kw)

    def relative_pose_motion(self, start_xy, start_yaw, end_xy, end_yaw):
        """Return the planar SE(2) change in start-heading polar coordinates.

        ``dist`` is the straight-line start-to-end distance, not distance walked.
        ``bearing`` is the displacement direction relative to the starting view:
        right is positive and left is negative. ``yaw`` is the final heading
        change with the same sign convention.
        """
        dx = float(end_xy[0]) - float(start_xy[0])
        dz = float(end_xy[1]) - float(start_xy[1])
        dist = math.hypot(dx, dz)
        if dist < 0.0005:
            bearing = 0.0
        else:
            heading = math.radians(float(start_yaw))
            forward = dx * math.sin(heading) - dz * math.cos(heading)
            right = dx * math.cos(heading) + dz * math.sin(heading)
            bearing = math.degrees(math.atan2(right, forward))
        return {
            "dist": round(dist, 3),
            "bearing": round(A.wrap180(bearing), 1),
            "yaw": round(A.wrap180(float(end_yaw) - float(start_yaw)), 1),
        }

    def update_pose_motion(self, env, start_xy, start_yaw, motion):
        motion.update(
            self.relative_pose_motion(start_xy, start_yaw, A._xz(env), A._yaw(env))
        )
        return motion

    def check_actuation(self, env, defaults=None):
        """Verify nobody leaked a mutated step size.

        agent_tools restores the amount in a finally, so this should never fire --
        but a leak is invisible in the UI and every manual increment would inherit
        it (hold-to-drive sets its own amount per tick and would be measuring
        against a poisoned baseline), so it is worth an explicit check at every
        entry point. Repairs and reports rather than raising.
        """
        defaults = defaults or self.BASE_AMOUNTS
        if not defaults:
            return True
        bad = []
        for name, want in defaults.items():
            act = A.actuation(env, name)
            if abs(float(act.amount) - want) > 1e-6:
                bad.append(f"{name} {act.amount:g}→{want:g}")
                act.amount = want
        if bad:
            self.push_event("err", text="⚠ 步长被改动过，已恢复：" + "，".join(bad))
        return not bad

    def held_keys(self):
        """Keys the page says are down, with the heartbeat watchdog applied."""
        with self.LOCK:
            if self.HOLD["keys"] and time.time() - self.HOLD["t"] > self.HOLD_TIMEOUT:
                self.HOLD["keys"] = frozenset()
            return self.HOLD["keys"]

    def new_hold_state(self):
        """Per-burst bookkeeping for drive_hold. A burst is one press-and-hold."""
        return {
            "on": False,
            "t": 0.0,
            "deg": 0.0,
            "m": 0.0,
            "steps": 0,
            "id": 0,
            "blocked": False,
        }

    def hold_chip(self, moves, st, chip):
        """Append a trail chip, or grow the one this burst already owns.

        One second of holding W is a dozen sub-moves. As separate chips they would
        bury the model's own tool calls under a wall of "前进 0.05m", so a press is
        a chip: same burst id, same kind, same direction -> add to the running
        total. The id is what keeps a later burst (or the model's own moves) from
        being folded into an earlier one.
        """
        chip["h"] = st["id"]
        last = moves[-1] if moves else None
        if (
            last is not None
            and last.get("h") == chip["h"]
            and last["kind"] == chip["kind"]
            and last.get("dir") == chip.get("dir")
        ):
            if "m" in chip:
                last["m"] = round(last["m"] + chip["m"], 3)
                last["blocked"] = chip["blocked"]
            else:
                last["deg"] = round(last["deg"] + chip["deg"], 1)
        else:
            moves.append(chip)

    def drive_hold(self, env, keys, st, obs):
        """按键持续期间累积位移与转角，达到最小步长后执行。"""
        now = time.time()
        dt = min(self.HOLD_MAX_DT, max(0.0, now - st["t"]))
        st["t"] = now
        moves, motion = list(self.STATE["moves"]), dict(self.STATE["motion"])
        acted = False

        turn = ("a" in keys) - ("d" in keys)  # +1 = left, matching the key pair
        if turn:
            st["deg"] += self.HOLD_TURN_DPS * dt
            if st["deg"] >= A.MIN_TURN_DEG:
                deg = min(A.MAX_TURN_DEG, st["deg"])
                st["deg"] = 0.0
                direction = "left" if turn > 0 else "right"
                obs2, info = A.drive_turn(env, direction, deg)
                obs, acted = obs2 or obs, True
                # Net yaw is signed right-positive and wrapped, same as the ReAct
                # driver's, so the summary line means one thing whoever was driving.
                motion["yaw"] = A.wrap180(motion["yaw"] - info["turned_deg"] * turn)
                motion["steps"] += info["n_steps"]
                st["steps"] += info["n_steps"]
                self.hold_chip(
                    moves,
                    st,
                    {"kind": "turn", "dir": direction, "deg": info["turned_deg"]},
                )
        else:
            st["deg"] = 0.0

        fwd = ("w" in keys) - ("s" in keys)
        if fwd and not env.episode_over:
            st["m"] += self.HOLD_SPEED_MPS * dt
            if st["m"] >= self.HOLD_MIN_M:
                meters = min(A.MAX_FWD_M, st["m"])
                st["m"] = 0.0
                drive = A.drive_forward if fwd > 0 else A.drive_backward
                obs2, info = drive(env, meters, min_m=self.HOLD_MIN_M)
                obs, acted = obs2 or obs, True
                motion["dist"] += info["moved_m"]
                motion["steps"] += info["n_steps"]
                st["steps"] += info["n_steps"]
                self.hold_chip(
                    moves,
                    st,
                    {
                        "kind": "fwd" if fwd > 0 else "back",
                        "m": info["moved_m"],
                        "blocked": bool(info["blocked"]),
                    },
                )
                # One line per time it jams, not one per tick: a held key against a
                # wall would otherwise fill the log at the frame rate.
                if info["blocked"] and not st["blocked"]:
                    self.push_event(
                        "sys",
                        text="前方受阻，松开键换个方向"
                        if fwd > 0
                        else "后方受阻，退不动了",
                    )
                st["blocked"] = bool(info["blocked"])
        elif not fwd:
            st["m"] = 0.0
            st["blocked"] = False

        if acted:
            motion["dist"] = round(motion["dist"], 3)
            self.set_trail(moves=moves, motion=motion)
            self.refresh(env, obs, motion["steps"])
        else:
            # Both accumulators are still under their floor, so this tick did no
            # work at all. The caller skips the loop's own sleep to keep the frame
            # rate at whatever env.step allows, so yield here or a fast backend
            # spins a core while the remainder fills up.
            time.sleep(0.005)
        return obs

    def finish_run(self, env, why, step_id):
        """Display official scores without finalizing a local controller run.

        The outer navigation episode can continue from this pose. Only an actual
        episode STOP permits success; distance alone does not establish success.
        """
        m = env.get_metrics()
        dist = float(m.get("distance_to_goal", float("nan")))
        if dist != dist:  # NaN
            res = (
                f"{why} · 本次 {step_id} 步 · 走了 "
                f"{float(m.get('path_length_m', 0.0)):.2f} m · 本场景无目标点，不判定成功"
            )
            self.push_event("done", text=res)
            self.set_state(
                status="done",
                result=f"{step_id} 步 / {float(m.get('path_length_m', 0.0)):.2f} m",
            )
            return dist
        ok = "是" if navigation_success(m) else "否"
        res = (
            f"{why} · 本次 {step_id} 步 · 距目标 {dist:.2f} m · "
            f"正式成功 {ok}"
        )
        spl = float(m.get("spl", float("nan")))
        if math.isfinite(spl):
            res += f" · SPL {spl:.3f}"
        self.push_event("done", text=res)
        self.set_state(status="done", result=f"{step_id} 步 / {dist:.2f} m")
        return dist
