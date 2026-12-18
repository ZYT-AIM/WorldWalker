"""ReAct 导航工具提示词、模型端点与推理参数。"""

FWD, LEFT, RIGHT, STOP = 1, 2, 3, 0
DEFAULT_DRIVER = "react"
MAX_CALLS_PER_TURN = 4
DEFAULT_MAX_TOOL_CALLS = 10
TOOL_BUDGET_MIN, TOOL_BUDGET_MAX = 1, 500

# 显示名称、服务地址、模型服务标识、控制台说明。
MODELS = {
    "qwen35b": (
        "Qwen3.6-35B-A3B",
        "http://127.0.0.1:28900",
        "Qwen3.6-35B",
        "默认导航后端，支持图片和连续运动工具。",
    ),
}

DEFAULT_MODEL = "qwen35b"
MODEL_CONTEXT_WINDOWS = {
    "qwen35b": 131072,
}


def model_list():
    return [(k, v[0], v[3], False) for k, v in MODELS.items()]

def model_endpoint(key):
    m = MODELS.get(key) or MODELS[DEFAULT_MODEL]
    return m[1], m[2]


def model_context_window(key):
    """Declared server context window, used only for UI/console headroom."""
    return MODEL_CONTEXT_WINDOWS.get(key, 131072)


# 控制台通过此标记检查自定义提示词中的工具定义。
TOOL_BLOCK_MARKER = "<tools>"


def prompt_has_tools(text):
    """Does this (custom) system prompt still carry the tool schemas?"""
    return TOOL_BLOCK_MARKER in (text or "")


def agent_visual_context(reference_kind=None):
    """Runtime image contract for the active ReAct reference mode."""
    if reference_kind == "upload":
        return """【本轮首轮视觉输入：额外参考图模式】
首轮 user message 一共包含两张图片，顺序固定：
1. 第 1 张是机器人当前的真实起点第一人称画面。紧随其后的文字说明这就是当前画面；
   导航、避障和第一次动作必须以它为准。
2. 第 2 张是用户提供的额外参考图。它不是机器人当前观测，也不是历史轨迹画面；
   只用它理解目标外观、物体类别或用户想强调的视觉信息。
导航指令放在第 2 张图片之后。后续工具返回的图片都是机器人移动后的实时第一人称画面，
不再重复参考图。不要把第 2 张参考图误当成可直接移动的场景。"""
    if reference_kind == "bbox":
        return """【本轮首轮视觉输入：红框指示模式】
首轮 user message 包含一张机器人当前的第一人称画面，用户指定的 bbox 已作为红色矩形框直接绘制在图片上。
紧随图片的文字会给出 bbox 的 0 到 1000 归一化整数坐标。红框内的物体或区域是本次局部移动的视觉目标；
请结合完整画面判断可行路径。后续工具返回的是移动后的实时第一人称画面，不带红框。"""
    if reference_kind == "point":
        return """【本轮首轮视觉输入：视觉点指示模式】
首轮 user message 包含一张机器人当前的第一人称画面，用户指定的 point 已作为红色十字圆环画在图片上。
该 point 必须落在当前画面可见、可行走的地面上，它表示本次要接近的地面位置；接近物体时应选择物体前方的地面，不要点击物体、墙面或家具表面。
请使用经典 ReAct 的转向、前进、后退工具，结合每一步返回的新画面逐步接近红色标记区域并自主避障。
后续工具返回移动后的实时第一人称画面，不带该红色标记。"""
    return ""


def shared_tool_agent_prompt(tool_specs):
    """组合导航规则和当前工具定义。"""
    from worldwalker_harness.control import agent_tools as A

    return f"""你是一个室内导航机器人，通过调用当前提供的工具完成用户给出的导航指令。

【你能看到什么】
每次工具执行完，系统会把工具返回的非 oracle 执行事实和机器人最新的第一人称画面交给你。
最后一张图永远是当前画面，较早的画面可能因为篇幅被省略。

【怎么决策】
· 只使用导航指令、当前可见画面、保留的历史和工具返回事实；不得假设隐藏的目标坐标或未来路线。
· 根据当前提供的工具说明选择下一步。工具执行完后你会收到新画面，再继续决策。
· 工具返回的实际运动和 blocked 信息优先于你之前预期的执行结果。

【什么时候停】
确认已经到达导航指令描述的最终目标时，调用 stop 结束完整任务。
不确定就继续使用当前可用工具，不要提前停止。任何一次回复里没有工具调用，也会被当作结束。

{A.build_system_prompt(tool_specs)}""".strip()


def agent_system_prompt(custom=None, reference_kind=None, tool_specs=None):
    """System prompt for the ReAct driver: navigation brief + tool schemas.

    ``custom`` (a prompt hand-edited in the web UI) replaces the base prompt,
    tool block included. The short runtime image contract is still appended
    when a reference is active because it describes the actual wire input, not
    a user-editable navigation policy.
    """
    if custom and custom.strip():
        base = custom.strip()
    elif tool_specs is not None:
        base = shared_tool_agent_prompt(tuple(tool_specs))
    else:
        from worldwalker_harness.control import agent_tools as A

        base = f"""你是一个室内导航机器人，通过调用工具来移动自己，完成用户给出的导航指令。

【你能看到什么】
每次工具执行完，系统会把机器人最新的第一人称画面作为工具返回结果给你。
最后一张图永远是当前画面。较早的画面可能因为篇幅被省略。

【怎么行动】
· 用 move_forward 前进，参数是**米**（一次最多 {A.MAX_FWD_M:.0f} 米）；
  用 turn 转向，参数是方向和**度数**（一次最多 {A.MAX_TURN_DEG:.0f} 度）。
  距离和角度都是连续值，不必凑整——需要走 0.8 米就写 0.8。
· 用 move_backward 后退，一次最多 {A.MAX_BACK_M:.0f} 米，朝向不变。
  摄像头朝前，后退时看不见身后：贴墙卡住了先退一点再转向；
  想去身后较远的地方还是**转身再前进**更稳。
· 一次回复里可以给出多个工具调用，它们会**按顺序执行**，最多 {MAX_CALLS_PER_TURN} 个。
  执行完你会拿到新画面，再决定下一步。
· 每个工具返回里都有实际执行的结果：`moved_m` 是**真实走过的距离**。
  被挡住时它会小于你请求的距离，且 `blocked` 为 true——这时不要硬顶，先转向再走。
· `total_forward_m` 和 `net_yaw_deg` 是本次任务累计的前进距离和净转向角度
  （后退会把 `total_forward_m` 减回去）。
  指令里带数值时（"往前走一米"），拿它们对照，够了就停。

【什么时候停】
确认已经到达指令描述的目标、或指令要求的距离/角度已经走够，就调用 stop 结束。
不确定就继续观察和移动，不要提前停。任何一次回复里没有工具调用，也会被当作结束。

{A.build_system_prompt(A.TOOL_SPECS)}"""
    visual = agent_visual_context(reference_kind)
    return base + ("\n\n" + visual if visual else "")


def agent_task_text(instruction):
    """Navigation instruction text placed after the first-turn visual context."""
    return f"【导航指令】{instruction}"


def agent_current_view_text():
    """Text that must immediately follow the current first-person image."""
    return "上面是你此刻的第一人称画面。请开始执行，调用工具移动。"


# ----------------------------------------------------------------------------
# thinking / non-thinking sampling modes
# ----------------------------------------------------------------------------
MODES = {
    "think": {
        "label": "思考模式",
        "desc": "先思考，再调用导航工具。",
        "enable_thinking": True,
        "max_tokens": 40960,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repetition_penalty": 1.0,
    },
    "instruct": {
        "label": "非思考模式",
        "desc": "直接调用导航工具。",
        "enable_thinking": False,
        "max_tokens": 32768,
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repetition_penalty": 1.0,
    },
}
DEFAULT_MODE = "think"


def mode_list():
    """[(key, label, desc)] for the web UI dropdown."""
    return [(k, v["label"], v["desc"]) for k, v in MODES.items()]


def sampling_params(mode, temperature=None):
    """Sampling kwargs for the vLLM payload.

    `temperature` overrides the preset when the user moved the slider; passing
    None keeps the mode's own value.
    """
    m = MODES.get(mode, MODES[DEFAULT_MODE])
    p = {
        k: m[k]
        for k in (
            "max_tokens",
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "presence_penalty",
            "repetition_penalty",
        )
    }
    if temperature is not None:
        p["temperature"] = float(temperature)
    return p, m["enable_thinking"]
