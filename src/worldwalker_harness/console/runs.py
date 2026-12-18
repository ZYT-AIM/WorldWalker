"""Runs operations owned by a navigation session."""

import time
import numpy as np
from worldwalker_harness.models import prompts as P
from worldwalker_harness.control import agent_tools as A
from worldwalker_harness.control import visual_navigation_tools as VNT
from worldwalker_harness.simulators.remote_habitat.policy import mode as render_mode


class RunsMethods:
    def run_direct_turn(self, env, obs, instruction, direction, degrees):
        """Use the simulator's turn primitive and return the usual motion events."""
        trail = []
        motion = {"dist": 0.0, "bearing": 0.0, "yaw": 0.0, "steps": 0}
        self.set_state(status="running", result="", manual=False)
        self.set_trail(actions=trail, moves=[], motion=motion)
        self.push_event("instr", text=instruction, tpl="原地转向", frompose=True)
        try:
            self.check_actuation(env)
            start_xy, start_yaw = A._xz(env), A._yaw(env)
            action = A.action_id(env, "turn_" + direction)

            def record_step(frame):
                nonlocal obs
                if frame is not None:
                    obs = frame
                trail.append(action)
                motion["steps"] += 1
                self.update_pose_motion(env, start_xy, start_yaw, motion)
                self.set_trail(actions=trail, motion=motion)
                self.refresh(env, obs, motion["steps"])

            # Keep each call within the existing actuator limit, including
            # residual angles below the primitive's minimum.
            chunk_count = int(np.ceil(degrees / A.MAX_TURN_DEG))
            turned = 0.0
            display = render_mode() == "display"
            on_step = (lambda frame, _: record_step(frame)) if display else None
            for _ in range(chunk_count):
                frame, info = A.drive_turn(
                    env, direction, degrees / chunk_count, on_step=on_step, abort=self.interrupted
                )
                if not display and info["n_steps"]:
                    record_step(frame)
                turned += info["turned_deg"]
                if info["reason"] != "ok":
                    break
            self.set_trail(moves=[{"kind": "turn", "dir": direction, "deg": round(turned, 2)}])
            self.refresh(env, obs, motion["steps"], force_map=True)
            result = f"原地{'左转' if direction == 'left' else '右转'} {turned:g}°"
            if info["reason"] == "aborted" or self.interrupted():
                self.CMD["stop"] = False
                self.set_state(status="stopped", result=result)
                self.push_event("sys", text="— 已停止 —")
            elif info["reason"] != "ok" or abs(turned - degrees) >= A.MIN_TURN_DEG:
                result += f"，未完成请求的 {degrees:g}°"
                self.set_state(status="error", result=result)
                self.push_event("err", text=result)
            else:
                self.set_state(status="done", result=result)
                self.push_event("done", text=f"{result} · 本次 {motion['steps']} 步")
        except Exception as exc:
            result = f"原地转向失败：{exc}"
            self.set_state(status="error", result=result)
            self.push_event("err", text=result)
        return obs, trail

    def _img_part(self, img):
        w, h = img.size
        return {"type": "image", "image": img, "width": w, "height": h}

    def _cur_img(self, obs):
        return self.observation_image(obs)

    def react_first_user_content(
        self, obs, instruction, reference_image=None, reference_meta=None
    ):
        """Build the first ReAct user turn, including optional visual context."""
        meta = reference_meta or {}
        task_text = P.agent_task_text(instruction)
        current_view_text = P.agent_current_view_text()
        if reference_image is not None and meta.get("kind") == "upload":
            return [
                self._img_part(self._cur_img(obs)),
                {"type": "text", "text": current_view_text},
                {
                    "type": "text",
                    "text": "【额外参考图｜第 2 张】"
                    "仅用于理解目标外观或视觉参照，不是机器人当前画面。",
                },
                self._img_part(reference_image),
                {"type": "text", "text": task_text},
            ]
        if reference_image is not None and meta.get("kind") == "bbox":
            view = meta.get("view")
            if view:
                return [
                    self._img_part(self._cur_img(obs)),
                    {"type": "text", "text": current_view_text},
                    self._img_part(reference_image),
                    {"type": "text", "text": f"【同一位姿的 {view} 视角｜已绘制红色 bbox】\n"
                     f"归一化坐标 {meta['bbox']} 指向红框内的移动目标。请结合当前第一视角和所选方向规划路径。\n\n"
                     + task_text},
                ]
            return [
                self._img_part(reference_image),
                {
                    "type": "text",
                    "text": "【当前第一视角画面｜已绘制红色 bbox】\n"
                    "上面这张图片是机器人当前看到的第一视角画面。用户指定的 bbox "
                    "已作为红色矩形框直接绘制在图片上。\n"
                    "红框内的物体或区域是本次局部移动的视觉目标；"
                    "请结合完整画面判断可行路径。\n\n"
                    "bbox 使用 0 到 1000 归一化整数坐标："
                    f"{meta['bbox']}；左上角为 (0,0)，x 向右增大，y 向下增大。\n\n"
                    + task_text,
                },
            ]
        if reference_image is not None and meta.get("kind") == "point":
            return [
                self._img_part(reference_image),
                {
                    "type": "text",
                    "text": "【当前第一视角画面｜已绘制红色视觉 point】\n"
                    "上面这张图片是机器人当前看到的第一视角画面。"
                    "红色十字圆环是用户指定的视觉目标像素；它可以位于物体、"
                    "墙面、家具或地面上，只要该像素具有有效同帧深度。\n\n"
                    "point 使用 0 到 1000 归一化整数坐标："
                    f"{meta['point']}；左上角为 (0,0)，x 向右增大，y 向下增大。"
                    "该坐标只作为视觉目标；请使用经典 ReAct 的转向、前进、后退工具"
                    "逐步接近标记区域，不要把它直接作为深度 waypoint 执行。\n\n"
                    + task_text,
                },
            ]
        current_part = self._img_part(self._cur_img(obs))
        return [
            current_part,
            {"type": "text", "text": current_view_text + "\n\n" + task_text},
        ]

    def run_direct_point(self, env, instruction, point_2d, args, obs, trail, *,
                         view_depth=None, view_yaw=0):
        """Execute a pi-agent-selected image point without another model round trip."""
        self.check_actuation(env)
        self.set_active_visual_target(None)
        step_id = 0
        moves = []
        start_xy, start_yaw = A._xz(env), A._yaw(env)
        motion = {"dist": 0.0, "bearing": 0.0, "yaw": 0.0, "steps": 0, "path_dist": 0.0}
        self.set_state(status="running", result="")
        self.set_trail(actions=[], moves=[], motion=motion)
        self.push_event(
            "instr", text=instruction, tpl="pi-agent 直接 point", frompose=True
        )
        self.push_event("sys", text=self.direct_point_start_text(point_2d))
        self.refresh(env, obs, step_id)

        def on_step(new_obs, _i):
            nonlocal step_id
            step_id += 1
            motion["steps"] = step_id
            self.update_pose_motion(env, start_xy, start_yaw, motion)
            self.set_trail(moves=moves, motion=motion)
            self.refresh(env, new_obs, step_id)
            if render_mode() == "display":
                time.sleep(args.step_delay)

        def on_visual_target(marker):
            self.set_active_visual_target(marker)
            self.refresh(env, obs, step_id)

        try:
            obs2, raw = VNT.execute(
                env,
                obs,
                "point",
                point_2d,
                on_step=on_step,
                abort=self.interrupted,
                on_target=on_visual_target,
                on_invalid_point=self.show_invalid_point if view_depth is None else None,
                **({"view_depth": view_depth, "view_yaw": view_yaw} if view_depth is not None else {}),
            )
        except (TypeError, ValueError) as exc:
            if getattr(exc, "terminal_observation", None) is not None:
                obs = exc.terminal_observation
                self.refresh(env, obs, step_id, force_map=True)
            message = str(exc)
            self.set_state(status="error", result=message)
            self.push_event("err", text=message)
            return obs, trail
        finally:
            self.set_active_visual_target(None)
            self.clear_react_reference(only_kind="point")

        obs = obs2 or obs
        moved = float(raw.get("moved_m", 0.0))
        reached = bool(raw.get("reached", raw.get("ok", False)))
        motion["path_dist"] = moved
        motion["steps"] = int(raw.get("n_steps", step_id))
        self.update_pose_motion(env, start_xy, start_yaw, motion)
        moves.append(
            {
                "kind": "point",
                "m": moved,
                "depth_m": raw.get("depth_m"),
                "blocked": (bool(raw.get("blocked", False)) or not reached),
            }
        )
        self.set_trail(moves=moves, motion=motion)
        result = (
            f"已直接到达 point {point_2d}"
            if reached
            else f"直接 point {point_2d} 未到达：{raw.get('reason') or 'unknown'}"
        )
        self.refresh(env, obs, motion["steps"], force_map=True)
        if reached:
            self.set_state(status="done", result=result)
            self.push_event("done", text=result + f" · 本次 {motion['steps']} 步")
        else:
            self.set_state(status="error", result=result)
            self.push_event("err", text=result)
        return obs, trail

    def direct_point_start_text(self, point_2d):
        """Describe direct point execution without assuming a model backend."""
        return f"pi-agent 已给出视觉点 {point_2d}，直接执行视觉点导航"
