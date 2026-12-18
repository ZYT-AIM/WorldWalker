"""执行连续距离和转角指令，分步检测碰撞，并在动作结束时恢复模拟器步长。"""

import json
from worldwalker_harness.simulators.remote_habitat.policy import terminal_frame
import math
import re
from dataclasses import dataclass, field


# ----------------------------------------------------------------------------
# motion limits
# ----------------------------------------------------------------------------
MAX_FWD_M = 1.0  # per the task spec: at most one metre per call
MAX_TURN_DEG = 90.0  # ... and at most 90 degrees per call
MIN_FWD_M = 0.05  # a smaller move still costs a full env step
MIN_TURN_DEG = 0.5  # below this, skip the step entirely
SUBSTEP_M = 0.25  # anti-tunnelling; == habitat forward_step_size. Do not raise.
TURN_RENDER_STEP_DEG = 5.0  # smooth first-person animation for model turns
STALL_FRAC = 0.20  # a sub-step yielding <20% of its intent means we are jammed
# 后退使用负步长，共用前进的分步和阻塞检测。
MAX_BACK_M = MAX_FWD_M


# ----------------------------------------------------------------------------
# 解析模型返回的工具调用。
TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*(.*?)\s*</tool_call>", re.IGNORECASE | re.DOTALL
)


def strip_code_fence(text):
    text = (text or "").strip()
    if not text.startswith("```"):
        return text
    lines = text.splitlines()
    if lines:
        lines = lines[1:]
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


def split_thinking(text, reasoning=None):
    """-> (reasoning, visible). Handles both <think> tags and a reasoning field."""
    if "</think>" not in (text or ""):
        return (reasoning, text or "") if reasoning else (None, text or "")
    before, after = (text or "").split("</think>", 1)
    before = before.replace("<think>", "").strip()
    return reasoning or before or None, after.strip()


# 保留历史推理时，模型请求也要启用 preserve_thinking。
THINKING_HISTORY_MODES = ("keep_thinking", "strip_thinking")


def assistant_history_content(raw_content, visible_content, thinking_history):
    if thinking_history == "keep_thinking":
        return raw_content or visible_content
    return visible_content


def parse_tool_calls(text):
    """Extract Tool calls; tolerate only surplus trailing closing braces.

    Small Qwen models occasionally emit a complete valid object followed by
    one extra ``}`` before ``</tool_call>``.  ``raw_decode`` lets us accept that
    narrow formatting error while rejecting arbitrary trailing text; the
    tool-specific schema validator still checks names and arguments later.
    """
    calls = []
    for match in TOOL_CALL_RE.finditer(text or ""):
        cleaned = strip_code_fence(match.group(1).strip())
        try:
            data, end = json.JSONDecoder().raw_decode(cleaned)
        except Exception:
            # Safe only for the observed Qwen formatting fault: exactly one
            # unclosed object, with an otherwise complete final inner object.
            if cleaned.endswith("}") and cleaned.count("{") == cleaned.count("}") + 1:
                try:
                    cleaned += "}"
                    data, end = json.JSONDecoder().raw_decode(cleaned)
                except Exception:
                    continue
            else:
                continue
        if cleaned[end:].strip().strip("}"):
            continue
        if not isinstance(data, dict):
            continue
        name = data.get("name")
        arguments = data.get("arguments") or {}
        if not isinstance(name, str) or not isinstance(arguments, dict):
            continue
        calls.append(
            {
                "name": name.strip(),
                "arguments": arguments,
                "raw": match.group(0).strip(),
            }
        )
    return calls


# ----------------------------------------------------------------------------
# 工具定义和执行结果。
@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict
    example: dict
    example_description: str = ""
    example_observation: dict = None


@dataclass
class ToolResult:
    ok: bool
    model_text: str
    raw: dict = field(default_factory=dict)
    with_image: bool = False
    error: str = ""
    # Runtime-only payload. Never serialized into model_text/raw.
    observation: object = None
    trace_frames: tuple = ()


@dataclass(frozen=True)
class ToolProfile:
    """定义 ReAct 可见的工具和参数。"""

    name: str
    tool_specs: tuple

    @property
    def tools_by_name(self):
        return {spec.name: spec for spec in self.tool_specs}


# ----------------------------------------------------------------------------
# 拼接工具调用格式、参数和示例。
QWEN_TOOL_CALL_INSTRUCTION = """For each function call, return a JSON object with function name and arguments within <tool_call></tool_call> XML tags:

<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>"""


def tool_schema(spec):
    return {
        "name": spec.name,
        "description": spec.description.strip(),
        "parameters": json.loads(json.dumps(spec.parameters)),
    }


def tool_example_block(spec):
    lines = [f"Example for {spec.name}:"]
    if spec.example_description.strip():
        lines.append(spec.example_description.strip())
    lines += [
        "<tool_call>",
        json.dumps(spec.example, ensure_ascii=False),
        "</tool_call>",
    ]
    if spec.example_observation is not None:
        lines += [
            "The tool may return:",
            json.dumps(spec.example_observation, ensure_ascii=False),
        ]
    lines.append("")
    return lines


def build_system_prompt(tool_specs):
    if not tool_specs:
        return ""
    blocks = [
        "You have the following tools available.",
        "",
        "Tool call format:",
        QWEN_TOOL_CALL_INSTRUCTION,
        "",
        "Tool list:",
        "<tools>",
        json.dumps([tool_schema(s) for s in tool_specs], ensure_ascii=False, indent=2),
        "</tools>",
        "",
        "Examples:",
    ]
    for spec in tool_specs:
        blocks.extend(tool_example_block(spec))
    return "\n".join(blocks).strip()


def compact_json(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def append_tool_budget(text, remaining):
    """将剩余调用次数附加到工具结果。"""
    remaining = max(0, int(remaining))
    if remaining == 0:
        notice = "[工具调用次数已用尽：不能再调用工具，请直接给出结论。]"
    else:
        notice = f"[工具调用预算：最多还可以调用 {remaining} 次。]"
    return f"{text.rstrip()}\n\n{notice}" if text.strip() else notice


# ----------------------------------------------------------------------------
# Navigation tools
# ----------------------------------------------------------------------------
MOVE_FORWARD = ToolSpec(
    name="move_forward",
    description=(
        "沿机器人当前朝向前进指定距离（米）。一次最多 1 米，需要走更远就连续多次调用。"
        "返回实际走过的距离——被墙壁或家具挡住时实际距离会小于请求距离。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "distance": {
                "type": "number",
                "minimum": MIN_FWD_M,
                "maximum": MAX_FWD_M,
                "description": f"前进距离，单位米，范围 {MIN_FWD_M}~{MAX_FWD_M}。",
            },
        },
        "required": ["distance"],
    },
    example={"name": "move_forward", "arguments": {"distance": 0.8}},
    example_description="前进 0.8 米：",
    # steps_used, not steps_left: the ReAct driver runs with the env step budget
    # uncapped, so there is no remainder to count down. Keep these in sync with
    # _totals -- the example is part of the system prompt, so a stale field name
    # here teaches the model to expect a key it will never see.
    example_observation={
        "tool": "move_forward",
        "requested_m": 0.8,
        "moved_m": 0.8,
        "n_steps": 4,
        "blocked": False,
        "total_forward_m": 3.25,
        "net_yaw_deg": -30.0,
        "steps_used": 24,
    },
)

TURN = ToolSpec(
    name="turn",
    description=(
        "原地转向指定角度（度）。一次最多 90 度，需要转更多就连续多次调用。"
        "left 为逆时针（向左），right 为顺时针（向右）。转向不会移动位置。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "direction": {
                "type": "string",
                "enum": ["left", "right"],
                "description": "转向方向：left 向左，right 向右。",
            },
            "degrees": {
                "type": "number",
                "minimum": MIN_TURN_DEG,
                "maximum": MAX_TURN_DEG,
                "description": f"转向角度，单位度，范围 {MIN_TURN_DEG}~{MAX_TURN_DEG}。",
            },
        },
        "required": ["direction", "degrees"],
    },
    example={"name": "turn", "arguments": {"direction": "left", "degrees": 45}},
    example_description="向左转 45 度：",
    example_observation={
        "tool": "turn",
        "direction": "left",
        "requested_deg": 45.0,
        "turned_deg": 45.0,
        "n_steps": 1,
        "total_forward_m": 3.25,
        "net_yaw_deg": -75.0,
        "steps_used": 25,
    },
)

MOVE_BACKWARD = ToolSpec(
    name="move_backward",
    description=(
        f"保持朝向不变，向后倒退指定距离（米）。一次最多 {MAX_BACK_M} 米。"
        "摄像头朝前，倒退时看不到身后，所以要去后面较远的地方请转身再前进；"
        "贴到墙上或卡住时可以先退一点再转向。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "distance": {
                "type": "number",
                "minimum": MIN_FWD_M,
                "maximum": MAX_BACK_M,
                "description": f"倒退距离，单位米，范围 {MIN_FWD_M}~{MAX_BACK_M}。",
            },
        },
        "required": ["distance"],
    },
    example={"name": "move_backward", "arguments": {"distance": 0.3}},
    example_description="贴墙卡住时先后退 0.3 米：",
    example_observation={
        "tool": "move_backward",
        "requested_m": 0.3,
        "moved_m": 0.3,
        "n_steps": 2,
        "blocked": False,
        "total_forward_m": 2.95,
        "net_yaw_deg": -30.0,
        "steps_used": 27,
    },
)

STOP = ToolSpec(
    name="stop",
    description=(
        "结束本次导航任务。只有当你确认已经到达指令描述的目标、或指令要求的距离/角度"
        "已经走够时才调用。调用后任务立即结束，不能再移动。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "reason": {
                "type": "string",
                "description": "一句话说明为什么现在可以停止。",
            },
        },
        "required": ["reason"],
    },
    example={"name": "stop", "arguments": {"reason": "已到达桌子旁边"}},
    example_description="任务完成时：",
)


PRIMITIVE_TOOL_SPECS = (MOVE_FORWARD, MOVE_BACKWARD, TURN, STOP)
TOOL_PROFILES = {"primitive": ToolProfile("primitive", PRIMITIVE_TOOL_SPECS)}
TOOL_SPECS = list(PRIMITIVE_TOOL_SPECS)
TOOLS_BY_NAME = {s.name: s for s in TOOL_SPECS}


def get_tool_profile(name):
    """Select a navigation tool contract without changing the ReAct loop."""
    try:
        return TOOL_PROFILES[str(name)]
    except KeyError as exc:
        raise ValueError(
            f"unknown tool profile {name!r}; expected one of {sorted(TOOL_PROFILES)}"
        ) from exc


# ----------------------------------------------------------------------------
# argument coercion
# ----------------------------------------------------------------------------
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def as_float(value, default=None):
    """Tolerant number parsing: 0.8, "0.8", "0.8 米" all give 0.8."""
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return float(value)
    m = _NUM_RE.search(str(value or ""))
    return float(m.group(0)) if m else default


def clamp_distance(value, maximum=None):
    """-> (metres, note). note is non-empty when the request was out of range.

    `maximum` lets move_backward reuse this with its own lower ceiling.
    """
    maximum = MAX_FWD_M if maximum is None else maximum
    d = as_float(value)
    if d is None:
        return None, "distance 不是一个数字"
    if d <= 0:
        return None, "distance 必须大于 0"
    if d > maximum:
        return maximum, f"请求 {d:.2f} 米超过单次上限，已按 {maximum:.2f} 米执行"
    if d < MIN_FWD_M:
        return MIN_FWD_M, f"请求 {d:.3f} 米过小，已按 {MIN_FWD_M:.2f} 米执行"
    return d, ""


def clamp_degrees(value):
    a = as_float(value)
    if a is None:
        return None, "degrees 不是一个数字"
    if a < 0:
        return None, "degrees 必须为正，方向请用 direction 指定"
    if a > MAX_TURN_DEG:
        return (
            MAX_TURN_DEG,
            f"请求 {a:.1f} 度超过单次上限，已按 {MAX_TURN_DEG:.0f} 度执行",
        )
    return a, ""


def parse_direction(value):
    s = str(value or "").strip().lower()
    if s in ("left", "l", "左", "向左", "左转", "ccw"):
        return "left"
    if s in ("right", "r", "右", "向右", "右转", "cw"):
        return "right"
    return None


# ----------------------------------------------------------------------------
# simulator geometry helpers (no habitat import -- only duck-typed env access)
# ----------------------------------------------------------------------------
def _agent_cfg(env):
    return env.sim.agents[0].agent_config


def action_id(env, name):
    """habitat_sim action-space key for 'move_forward' / 'turn_left' / 'turn_right'."""
    for key, spec in _agent_cfg(env).action_space.items():
        if getattr(spec, "name", None) == name:
            return key
    raise KeyError(f"no action named {name!r} in the agent action space")


def actuation(env, name):
    return _agent_cfg(env).action_space[action_id(env, name)].actuation


def default_amounts(env):
    """{action name: configured amount} -- the values we must always restore to."""
    return {
        n: float(actuation(env, n).amount)
        for n in ("move_forward", "turn_left", "turn_right")
    }


def _state(env):
    return env.sim.get_agent_state()


def _xz(env):
    p = _state(env).position
    return (float(p[0]), float(p[2]))


def _yaw(env):
    """Heading in degrees, from the agent quaternion. Sign matches habitat's
    -Z-forward / Y-up convention; only differences of this are ever used."""
    q = _state(env).rotation
    w, x, y, z = (float(q.w), float(q.x), float(q.y), float(q.z))
    # rotate the forward vector (0, 0, -1) and read its heading in the XZ plane
    fx = -2.0 * (x * z + w * y)
    fz = -(1.0 - 2.0 * (x * x + y * y))
    return math.degrees(math.atan2(fx, -fz))


def wrap180(deg):
    return ((float(deg) + 180.0) % 360.0) - 180.0


def _dist(a, b):
    return math.hypot(b[0] - a[0], b[1] - a[1])


def _forward_progress(p0, p1, yaw0):
    """Net displacement projected onto the heading we started with.

    Sliding along a wall keeps the path length high while this collapses, which
    is exactly the difference the model needs in order to decide to turn.
    """
    dx, dz = p1[0] - p0[0], p1[1] - p0[1]
    r = math.radians(yaw0)
    return dx * math.sin(r) - dz * math.cos(r)


# ----------------------------------------------------------------------------
# execution
# ----------------------------------------------------------------------------
@terminal_frame
def drive_forward(
    env, meters, on_step=None, abort=None, sign=1, min_m=None, render=True
):
    """按 SUBSTEP_M 分步移动，sign=-1 表示后退。

    每步按实际位移检测阻塞，完成后回调 on_step，步间检查 abort。
    render 控制是否渲染中间帧，min_m 控制手动操作的最小位移。
    """
    lo = MIN_FWD_M if min_m is None else max(0.0, float(min_m))
    hi = MAX_FWD_M if sign > 0 else MAX_BACK_M
    meters = max(lo, min(hi, float(meters)))  # belt and braces
    aid = action_id(env, "move_forward")
    act = actuation(env, "move_forward")
    orig = act.amount
    n = max(1, math.ceil(meters / SUBSTEP_M - 1e-9))
    per = meters / n  # uniform, always <= SUBSTEP_M
    p0, yaw0 = _xz(env), _yaw(env)
    moved, done, collided, reason, obs = 0.0, 0, False, "ok", None
    try:
        act.amount = per * sign
        for _ in range(n):
            if env.episode_over:  # Env.step asserts rather than erroring
                reason = "episode_over"
                break
            if abort is not None and abort():
                reason = "aborted"
                break
            before = _xz(env)
            obs = env.step(aid, render=render)
            step_d = _dist(before, _xz(env))
            moved += step_d
            done += 1
            if env.sim.previous_step_collided:
                collided = True
            if on_step is not None:
                on_step(obs, done)
            # 贴墙滑动时仍可能前进，按实际位移判断阻塞。
            if step_d < per * STALL_FRAC:
                reason = "blocked"
                break
    finally:
        act.amount = orig  # never optional -- shared with manual drive
    p1 = _xz(env)
    # Signed along the *facing* axis, so backing up reads as a negative
    # forward_m rather than as mysterious progress.
    info = {
        "requested_m": round(meters, 3),
        "moved_m": round(moved, 3),
        "forward_m": round(_forward_progress(p0, p1, yaw0), 3),
        "n_steps": done,
        "collided": collided,
        "reason": reason,
        "blocked": reason == "blocked" or moved < meters * 0.95,
        "yaw_deg": round(wrap180(_yaw(env) - yaw0), 2),
        "sign": sign,
    }
    return obs, info


def drive_backward(env, meters, on_step=None, abort=None, min_m=None):
    """Back up `meters`. Thin wrapper -- see drive_forward's sign parameter."""
    return drive_forward(env, meters, on_step, abort, sign=-1, min_m=min_m)


@terminal_frame
def drive_turn(env, direction, degrees, on_step=None, render=True, abort=None):
    """Turn in place, splitting visible turns into rendered angular sub-steps.

    Headless/chunk calls without an ``on_step`` callback stay a single action.
    Yaw is measured off the sim, not the returned observation.
    """
    name = "turn_left" if direction == "left" else "turn_right"
    aid = action_id(env, name)
    act = actuation(env, name)
    orig = act.amount
    yaw0 = _yaw(env)
    obs, done, reason = None, 0, "ok"
    if degrees < MIN_TURN_DEG:
        # too small to matter, and an env step is a scarce resource
        return None, {
            "requested_deg": round(degrees, 2),
            "turned_deg": 0.0,
            "n_steps": 0,
            "reason": "too_small",
        }
    try:
        n = (
            max(1, math.ceil(float(degrees) / TURN_RENDER_STEP_DEG - 1e-9))
            if render and on_step is not None
            else 1
        )
        act.amount = float(degrees) / n
        for _ in range(n):
            if env.episode_over:
                reason = "episode_over"
                break
            if abort is not None and abort():
                reason = "aborted"
                break
            obs = env.step(aid, render=render)
            done += 1
            if on_step is not None:
                on_step(obs, done)
    finally:
        act.amount = orig
    return obs, {
        "requested_deg": round(degrees, 2),
        "turned_deg": round(abs(wrap180(_yaw(env) - yaw0)), 2),
        "n_steps": done,
        "reason": reason,
    }


# ----------------------------------------------------------------------------
# observations handed back to the model
# ----------------------------------------------------------------------------
def move_observation(info, totals, steps_left, note=""):
    """返回测得的运动量、碰撞状态和动作提示。"""
    back = info.get("sign", 1) < 0
    obs = {
        "tool": "move_backward" if back else "move_forward",
        "requested_m": info["requested_m"],
        "moved_m": info["moved_m"],
        "n_steps": info["n_steps"],
        "blocked": bool(info["blocked"]),
    }
    notes = [note] if note else []
    if info["blocked"]:
        obs["forward_m"] = info["forward_m"]
        obs["reason"] = (
            "obstacle" if info["reason"] in ("blocked", "ok") else info["reason"]
        )
        notes.append(
            f"后方受阻：请求后退 {info['requested_m']:.2f} 米，"
            f"实际只退了 {info['moved_m']:.2f} 米。请转向后再移动。"
            if back
            else f"前方受阻：请求前进 {info['requested_m']:.2f} 米，"
            f"实际只走了 {info['moved_m']:.2f} 米。请先转向再前进。"
        )
    obs.update(_totals(totals, steps_left))
    return _render(obs, notes)


def turn_observation(info, totals, steps_left, direction, note=""):
    obs = {
        "tool": "turn",
        "direction": direction,
        "requested_deg": info["requested_deg"],
        "turned_deg": info["turned_deg"],
        "n_steps": info["n_steps"],
    }
    notes = [note] if note else []
    if info["reason"] == "too_small":
        notes.append("转向角度过小，未执行。")
    obs.update(_totals(totals, steps_left))
    return _render(obs, notes)


def error_observation(name, message, totals, steps_left):
    obs = {"tool": name, "ok": False, "error": message}
    obs.update(_totals(totals, steps_left))
    return _render(obs, [message])


def _totals(totals, steps_left):
    """Report steps used when the simulator has no step limit."""
    out = {
        "total_forward_m": round(totals.get("path_dist", totals.get("dist", 0.0)), 2),
        "net_yaw_deg": round(wrap180(totals.get("yaw", 0.0)), 1),
    }
    if steps_left is None:
        out["steps_used"] = int(totals.get("steps", 0))
    else:
        out["steps_left"] = int(steps_left)
    return out


def _render(obs, notes):
    text = compact_json(obs)
    if notes:
        text += "\n" + "\n".join(n for n in notes if n)
    return text, obs


# ----------------------------------------------------------------------------
# message plumbing
# ----------------------------------------------------------------------------
def strip_old_images(messages, keep_last=8):
    """仅保留最近的 keep_last 帧，用文本标记更早的图像。"""
    idx = [
        (i, j)
        for i, msg in enumerate(messages)
        if isinstance(msg.get("content"), list)
        for j, part in enumerate(msg["content"])
        if isinstance(part, dict) and part.get("type") == "image"
    ]
    if len(idx) <= keep_last:
        return messages
    drop = set(idx[: len(idx) - keep_last])
    out = []
    for i, msg in enumerate(messages):
        content = msg.get("content")
        if not isinstance(content, list):
            out.append(msg)
            continue
        new = []
        for j, part in enumerate(content):
            if (i, j) in drop:
                new.append({"type": "text", "text": "[历史画面已省略]"})
            else:
                new.append(part)
        out.append({**msg, "content": new})
    return out


def count_images(messages):
    return sum(
        1
        for msg in messages
        if isinstance(msg.get("content"), list)
        for part in msg["content"]
        if isinstance(part, dict) and part.get("type") == "image"
    )
