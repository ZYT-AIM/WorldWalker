"""React operations owned by a navigation session."""

import time
from worldwalker_harness.models import prompts as P
from worldwalker_harness.control import agent_tools as A
from worldwalker_harness.control import visual_navigation_tools as VNT
from worldwalker_harness.simulators.remote_habitat.policy import mode as render_mode


class ReactMethods:
    def run_agent(self, env, ev, instruction, args, obs, trail):
        """Execute navigation tools and feed observations back to the model."""
        self.check_actuation(env)
        self.set_active_visual_target(None)
        profile = self.active_tool_profile()
        # Keep the tool budget fixed throughout the episode.
        max_tools = self.CFG["maxtools"]
        step_id = 0
        calls_used = 0
        moves = []
        start_xy, start_yaw = A._xz(env), A._yaw(env)
        motion = {"dist": 0.0, "bearing": 0.0, "yaw": 0.0, "steps": 0, "path_dist": 0.0}
        reference_image, reference_meta = self.react_reference_snapshot()
        if reference_meta.get("kind") in ("point", "bbox"):
            with self.LOCK:
                current_source = (
                    self.STATE["scene"],
                    self.STATE["episode_id"],
                    self.STATE["seq"],
                )
            marked_source = (
                reference_meta.get("scene"),
                reference_meta.get("episode_id"),
                reference_meta.get("seq"),
            )
            if marked_source != current_source:
                reference_image = None
                stale_kind = reference_meta.get("kind")
                self.clear_react_reference(only_kind=stale_kind)
                self.push_event(
                    "sys", text="视觉标记起点图对应的画面已变化，本次 ReAct 未使用它"
                )
        self.set_state(status="running", result="")
        self.set_trail(actions=[], moves=[], motion=motion)
        self.push_event(
            "instr",
            text=instruction,
            tpl="ReAct 工具调用",
            frompose=self.CFG["frompose"],
        )
        self.refresh(env, obs, step_id)

        if reference_image is not None and reference_meta.get("kind") == "upload":
            self.push_event(
                "sys", text=f"本次 ReAct 使用额外参考图：{reference_meta['name']}"
            )
        elif reference_image is not None and reference_meta.get("kind") == "bbox":
            self.push_event(
                "sys", text=f"本次 ReAct 使用带红框的当前画面：{reference_meta['bbox']}"
            )
        elif reference_image is not None and reference_meta.get("kind") == "point":
            self.push_event(
                "sys",
                text=f"本次 ReAct 使用带视觉点的当前画面：{reference_meta['point']}",
            )
        first_user_content = self.react_first_user_content(
            obs, instruction, reference_image, reference_meta
        )
        reference_kind = (
            reference_meta.get("kind") if reference_image is not None else None
        )

        msgs = [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": P.agent_system_prompt(
                            self.CFG["sysprompt"],
                            reference_kind,
                            tool_specs=profile.tool_specs,
                        ),
                    }
                ],
            },
            {"role": "user", "content": first_user_content},
        ]

        def on_step(new_obs, _i):
            nonlocal step_id
            step_id += 1
            motion["steps"] = step_id
            self.update_pose_motion(env, start_xy, start_yaw, motion)
            self.set_trail(moves=moves, motion=motion)
            self.refresh(env, new_obs, step_id)
            if render_mode() == "display":
                time.sleep(args.step_delay)

        why, stopped, nudged = "", False, False
        display_from = 0
        for turn in range(self.MAX_TURNS):
            if self.interrupted():
                self.CMD["stop"] = False
                self.set_state(status="stopped")
                self.push_event("sys", text="— 已停止 —")
                return obs, trail
            if env.episode_over:
                why = "回合结束"
                break

            sent = A.strip_old_images(msgs, self.KEEP_LAST_IMAGES)
            # Printed rather than pushed as an event: this is for watching how the
            # conversation grows, and it would be noise in the user-facing log.
            # With env steps uncapped, the context window is the practical ceiling,
            # so this line plus the ← one below are the only warning before a run
            # ends on an overflow.
            print(
                f"[agent] 第 {turn + 1}/{self.MAX_TURNS} 轮 → 消息 {len(sent)} 条  图像 "
                f"{A.count_images(sent)} 张  工具已用 {calls_used}/{max_tools}"
                f"  仿真步 {step_id}",
                flush=True,
            )
            self.capture_model_request(
                sent,
                turn + 1,
                "react",
                display_from=display_from,
                hidden_roles=("assistant",) if display_from else (),
            )
            # The assistant reply produced below is appended to msgs, followed by
            # fresh tool/user observations.  On the next turn only that new suffix
            # is considered for display; the assistant part is already the output
            # card directly below this input card.
            display_from = len(sent)
            t0 = time.time()
            buf, reasoning_buf = [], []

            def on_delta(
                piece, channel="content", _buf=buf, _reasoning=reasoning_buf, _t0=t0
            ):
                (_reasoning if channel == "reasoning" else _buf).append(piece)
                self.set_state(
                    stream={
                        "active": True,
                        "text": "".join(_buf),
                        "reasoning": "".join(_reasoning),
                        "n": len(_buf) + len(_reasoning),
                        "dt": time.time() - _t0,
                    }
                )

            self.set_state(
                stream={"active": True, "text": "", "reasoning": "", "n": 0, "dt": 0.0}
            )
            try:
                text, server_reasoning, aborted, finish = self.stream_chat(
                    ev,
                    sent,
                    self.CFG["mode"],
                    self.CFG["temp"],
                    on_delta,
                    self.interrupted,
                    preserve_thinking=self.THINKING_HISTORY == "keep_thinking",
                )
            except self.ContextOverflow as exc:
                # The expected ending for a long run now that nothing else bounds
                # one. Not an error: everything up to here really happened, so the
                # episode gets its normal summary instead of a red banner.
                self.set_state(stream={"active": False, "text": "", "n": 0, "dt": 0.0})
                self.push_event(
                    "sys",
                    text=f"⚠ 上下文超出模型窗口，回合在第 {turn + 1} 轮结束"
                    f"（{exc.detail}）",
                )
                why = f"上下文超出窗口（第 {turn + 1} 轮）"
                break
            except Exception as exc:
                self.set_state(
                    stream={"active": False, "text": "", "n": 0, "dt": 0.0},
                    status="error",
                )
                self.push_event("err", text=f"模型请求失败：{exc}")
                return obs, trail
            dt = time.time() - t0
            self.set_state(stream={"active": False, "text": "", "n": 0, "dt": 0.0})

            # prompt_tokens is the server's own count of the rendered conversation,
            # which is the only number that reflects what keep_thinking actually
            # costs -- the client cannot see what the chat template emits.
            pt = self.LAST_USAGE.get("prompt_tokens")
            model_window = P.model_context_window(self.CFG.get("model"))
            print(
                f"[agent] 第 {turn + 1} 轮 ← prompt "
                f"{pt if pt is not None else '?'} tok"
                f"{f' (窗口 {100 * pt / model_window:.0f}%)' if pt else ''}"
                f"  输出 {self.LAST_USAGE.get('completion_tokens', '?')} tok"
                f"  用时 {dt:.1f}s  历史 {self.THINKING_HISTORY}",
                flush=True,
            )

            reasoning, visible = A.split_thinking(text, server_reasoning)
            calls = A.parse_tool_calls(visible)
            self.push_event(
                "model",
                text=visible.strip() or "(空响应)",
                reasoning=(reasoning or "").strip(),
                dt=dt,
                turn=turn + 1,
                abort=aborted,
            )
            if aborted:
                self.CMD["stop"] = False
                self.set_state(status="stopped")
                self.push_event("sys", text="— 已停止（推理中断）—")
                return obs, trail
            if finish == "length":
                mx = P.MODES.get(self.CFG["mode"], {}).get("max_tokens", "?")
                self.push_event(
                    "sys",
                    text=f"⚠ 输出达到上限 {mx} tokens 被截断"
                    f"{'，未解析出工具调用' if not calls else ''}",
                )

            # Under keep_thinking this is the raw reply, </think> and all -- which
            # only survives because stream_chat also sends preserve_thinking; see
            # THINKING_HISTORY and A.assistant_history_content.
            history_text = text
            if server_reasoning:
                history_text = f"<think>\n{server_reasoning}\n</think>\n{visible}"
            msgs.append(
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "text",
                            "text": A.assistant_history_content(
                                history_text, visible, self.THINKING_HISTORY
                            )
                            or visible,
                        }
                    ],
                }
            )

            tools_by_name = profile.tools_by_name
            unknown = [c["name"] for c in calls if c["name"] not in tools_by_name]
            calls = [c for c in calls if c["name"] in tools_by_name]
            if not calls:
                # 首次没有有效工具调用时提示模型重试。
                if unknown:
                    self.push_event("sys", text="未知工具：" + "、".join(unknown))
                if nudged:
                    why = "模型未再调用工具"
                    break
                nudged = True
                available = ", ".join(tools_by_name)
                nudge = (
                    f"你没有调用任何工具。若任务已完成请调用 stop；否则请从当前可用工具"
                    f"（{available}）中选择一个继续。"
                )
                msgs.append(
                    {"role": "user", "content": [{"type": "text", "text": nudge}]}
                )
                self.push_event("sys", text="未解析出工具调用，已提示模型重试")
                continue
            nudged = False

            # Two ceilings: per turn, and whatever is left of the run's budget. The
            # second one matters because the budget is set on the page and can be
            # smaller than a batch -- without it, "最多还可以调用 1 次" would be
            # followed by four calls actually running.
            # v4's turn is observationally meaningful only if the slow system sees
            # the post-turn RGB before choosing its next action.  Execute exactly
            # one tool from each assistant response to preserve that causal order.
            per_turn_limit = P.MAX_CALLS_PER_TURN
            keep = min(per_turn_limit, max(0, max_tools - calls_used))
            dropped = 0
            if len(calls) > keep:
                dropped = len(calls) - keep
                calls = calls[:keep]

            results = []  # [(text, needs_image)]
            for call in calls:
                if self.interrupted() or env.episode_over:
                    break
                name, argd = call["name"], call["arguments"]
                event = {"name": name, "args": argd}
                if name in ("move_to_point", "move_to_bbox"):
                    try:
                        event["visual"] = self.visual_tool_preview(obs, name, argd)
                    except (TypeError, ValueError):
                        # The executor below reports malformed geometry. Keep the
                        # call row but do not draw a guessed/misleading target.
                        pass
                self.push_event("tool", **event)
                calls_used += 1

                if name == "stop":
                    review = None
                    if review is not None:
                        txt = A.compact_json(review)
                        results.append((txt, False))
                        self.push_event("obs", name=name, ok=False, text=txt)
                        continue
                    stopped = True
                    why = "模型调用 stop：" + str(argd.get("reason") or "")
                    break

                if name in ("move_forward", "move_backward"):
                    back = name == "move_backward"
                    meters, note = A.clamp_distance(
                        argd.get("distance"), A.MAX_BACK_M if back else None
                    )
                    if meters is None:
                        txt, raw = A.error_observation(name, note, motion, None)
                        results.append((txt, False))
                        self.push_event("obs", name=name, ok=False, text=txt)
                        continue
                    drive = A.drive_backward if back else A.drive_forward
                    obs2, info = drive(env, meters, on_step, self.interrupted)
                    obs = obs2 or obs
                    # Keep the model-facing mileage ledger separate from the
                    # start-to-end polar displacement published in ``dist``.
                    motion["path_dist"] += -info["moved_m"] if back else info["moved_m"]
                    moves.append(
                        {
                            "kind": "back" if back else "fwd",
                            "m": info["moved_m"],
                            "req": info["requested_m"],
                            "blocked": bool(info["blocked"]),
                        }
                    )
                    txt, raw = A.move_observation(info, motion, None, note)
                    results.append((txt, True))
                    self.push_event(
                        "obs",
                        name=name,
                        ok=True,
                        blocked=bool(info["blocked"]),
                        text=txt,
                    )

                elif name in ("move_to_point", "move_to_bbox"):
                    field = "point_2d" if name == "move_to_point" else "bbox_2d"
                    mode = "point" if name == "move_to_point" else "bbox"
                    try:
                        coords = (
                            VNT.parse_point_2d(argd.get(field))
                            if mode == "point"
                            else VNT.parse_bbox_2d(argd.get(field))
                        )

                        def on_visual_target(marker):
                            # Publish the selected 3D point before the first turn,
                            # then on_step() reprojects it for every movement frame.
                            self.set_active_visual_target(marker)
                            self.refresh(env, obs, step_id)

                        try:
                            obs2, raw = VNT.execute(
                                env,
                                obs,
                                mode,
                                coords,
                                on_step=on_step,
                                abort=self.interrupted,
                                on_target=on_visual_target,
                                on_invalid_point=self.show_invalid_point,
                            )
                        finally:
                            # The already-published terminal frame keeps its marker
                            # until another frame arrives, but unrelated later
                            # actions can never inherit a stale world target.
                            self.set_active_visual_target(None)
                    except (TypeError, ValueError) as exc:
                        if getattr(exc, "terminal_observation", None) is not None:
                            obs = exc.terminal_observation
                            self.refresh(env, obs, step_id, force_map=True)
                        txt, raw = A.error_observation(name, str(exc), motion, None)
                        results.append((txt, False))
                        self.push_event("obs", name=name, ok=False, text=txt)
                        continue
                    obs = obs2 or obs
                    moved = float(raw.get("moved_m", 0.0))
                    reached = bool(raw.get("reached", raw.get("ok", False)))
                    motion["path_dist"] += moved
                    moves.append(
                        {
                            "kind": mode,
                            "m": moved,
                            "depth_m": raw.get("depth_m"),
                            "blocked": (bool(raw.get("blocked", False)) or not reached),
                        }
                    )
                    raw["steps_used"] = int(raw.get("n_steps", 0))
                    raw["total_forward_m"] = round(float(motion["path_dist"]), 3)
                    raw["net_yaw_deg"] = round(float(motion["yaw"]), 2)
                    txt = A.compact_json(raw)
                    results.append((txt, True))
                    self.push_event(
                        "obs",
                        name=name,
                        ok=reached,
                        blocked=bool(raw.get("blocked", False)),
                        text=txt,
                    )

                elif name == "turn":
                    direction = A.parse_direction(argd.get("direction"))
                    degrees, note = A.clamp_degrees(argd.get("degrees"))
                    if direction is None or degrees is None:
                        msg = note or "direction 必须是 left 或 right"
                        txt, raw = A.error_observation(name, msg, motion, None)
                        results.append((txt, False))
                        self.push_event("obs", name=name, ok=False, text=txt)
                        continue
                    obs2, info = A.drive_turn(
                        env, direction, degrees, on_step, abort=self.interrupted
                    )
                    obs = obs2 or obs
                    moves.append(
                        {"kind": "turn", "dir": direction, "deg": info["turned_deg"]}
                    )
                    txt, raw = A.turn_observation(info, motion, None, direction, note)
                    results.append((txt, True))
                    self.push_event("obs", name=name, ok=True, text=txt)

                if render_mode() == "batch":
                    self.refresh(env, obs, step_id, force_map=True)
                self.set_trail(moves=moves, motion=motion)

            if dropped:
                results.append(
                    (
                        f"本轮只执行了前 {keep} 个工具调用，其余 {dropped} 个已忽略。",
                        False,
                    )
                )
            if unknown:
                results.append(("已忽略未知工具：" + "、".join(unknown), False))

            if stopped:
                break
            if not results:
                why = why or "无可执行的工具调用"
                break

            # The frame rides on the LAST result of the batch -- that is the "next
            # frame after the actions ran" the model is waiting for. Blocked moves
            # also carry one so it can see what is in the way.
            budget_left = max(0, max_tools - calls_used)
            for i, (txt, wants_img) in enumerate(results):
                body = (
                    A.append_tool_budget(txt, budget_left)
                    if i == len(results) - 1
                    else txt
                )
                content = [{"type": "text", "text": "[工具返回]\n" + body}]
                if wants_img and i == len(results) - 1:
                    content.insert(0, self._img_part(self._cur_img(obs)))
                msgs.append({"role": "user", "content": content})

            if calls_used >= max_tools:
                why = f"达到工具调用上限 {max_tools}"
                break
        else:
            why = f"达到轮数上限 {self.MAX_TURNS}"

        self.check_actuation(env)
        self.set_active_visual_target(None)
        self.refresh(env, obs, step_id, force_map=True)
        self.finish_run(env, why or "结束", step_id)
        return obs, trail
