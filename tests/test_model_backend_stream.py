from worldwalker_harness.models import client as transport
import json
import math
from types import SimpleNamespace

import worldwalker_harness.control.agent_tools as A
import worldwalker_harness.models.prompts as P
from worldwalker_harness.console.app import NavigationSession
V = NavigationSession()


def test_console_defaults_to_35b_react():
    assert P.DEFAULT_MODEL == "qwen35b"
    assert P.model_endpoint(P.DEFAULT_MODEL) == ("http://127.0.0.1:28900", "Qwen3.6-35B")
    assert P.model_context_window(P.DEFAULT_MODEL) == 131072
    assert P.DEFAULT_DRIVER == "react"
    assert V.active_tool_profile().name == "primitive"


def test_visible_model_turn_is_split_into_smooth_frames(monkeypatch):
    actuation = SimpleNamespace(amount=30.0)
    left = SimpleNamespace(name="turn_left", actuation=actuation)
    right = SimpleNamespace(name="turn_right", actuation=actuation)

    class Sim:
        def __init__(self):
            self.yaw = 0.0
            self.agents = [SimpleNamespace(agent_config=SimpleNamespace(
                action_space={2: left, 3: right}))]

        def get_agent_state(self):
            half = self.yaw / 2.0
            return SimpleNamespace(
                position=(0.0, 0.0, 0.0),
                rotation=SimpleNamespace(w=math.cos(half), x=0.0,
                                         y=math.sin(half), z=0.0))

    class Env:
        episode_over = False

        def __init__(self):
            self.sim = Sim()
            self.steps = []

        def step(self, action, render=True):
            self.steps.append((actuation.amount, render))
            self.sim.yaw += math.radians(actuation.amount if action == 2 else -actuation.amount)
            return {"step": len(self.steps)}

    env = Env()
    frames = []
    _, info = A.drive_turn(
        env, "left", 20.0,
        on_step=lambda _obs, index: frames.append(index))
    assert env.steps == [(5.0, True)] * 4
    assert frames == [1, 2, 3, 4]
    assert info["turned_deg"] == 20.0
    assert actuation.amount == 30.0

    # Without a display callback, inference/batch execution keeps the fast
    # one-action path and receives the final observation immediately.
    env = Env()
    A.drive_turn(env, "left", 20.0)
    assert env.steps == [(20.0, True)]

    env = Env()
    session = NavigationSession()
    session.refresh = lambda *_args, **_kwargs: None
    _, trail = session.run_direct_turn(env, None, "左转 135°", "left", 135)
    assert session.STATE["status"] == "done"
    assert session.STATE["motion"]["yaw"] == -135.0
    assert session.STATE["motion"]["dist"] == 0.0
    assert trail == [2] * len(env.steps)
    assert math.isclose(sum(angle for angle, _ in env.steps), 135.0)
    assert actuation.amount == 30.0
    assert [event["t"] for event in session.EVENTS] == ["instr", "done"]

    monkeypatch.setenv("VLN_RENDER_MODE", "batch")
    env = Env()
    session = NavigationSession()
    published = []
    session.refresh = lambda _env, frame, step, **_: published.append((frame, step, session.STATE["status"]))
    obs, trail = session.run_direct_turn(env, None, "右转 135°", "right", 135)
    assert env.steps == [(67.5, True)] * 2
    assert session.STATE["motion"] == {"dist": 0.0, "bearing": 0.0, "yaw": 135.0, "steps": 2}
    assert trail == [3, 3]
    assert published[-1] == (obs, 2, "running")
    assert session.STATE["status"] == "done"
    assert not env.episode_over

    env = Env()
    session = NavigationSession()

    def stop_after_first_turn(*_args, **_kwargs):
        session.CMD["stop"] = True

    session.refresh = stop_after_first_turn
    _, trail = session.run_direct_turn(env, None, "右转 135°", "right", 135)
    assert trail == [3]
    assert session.STATE["status"] == "stopped"
    assert session.STATE["motion"]["yaw"] == 67.5
    assert actuation.amount == 30.0
    assert [event["t"] for event in session.EVENTS] == ["instr", "sys"]


class _Response:
    def __init__(self, objects):
        self.lines = [f"data: {json.dumps(obj)}\n".encode() for obj in objects]
        self.lines.append(b"data: [DONE]\n")

    def __iter__(self):
        return iter(self.lines)

    def close(self):
        pass


class _Evaluator:
    vllm_server_url = "http://example.invalid"
    args = SimpleNamespace(vllm_model_name="test", vllm_api_key="",
                           vllm_retries=1, vllm_timeout=1)

    @staticmethod
    def _to_openai_messages(conv):
        return conv


def _run(monkeypatch, objects, tool_specs=None):
    def respond(request, timeout):
        payload = json.loads(request.data)
        if tool_specs:
            assert payload['tools'][0]['function']['name'] == tool_specs[0].name
            assert payload['tool_choice'] == 'auto'
        else:
            assert 'tools' not in payload
        return _Response(objects)
    monkeypatch.setattr(transport.urllib.request, "urlopen", respond)
    monkeypatch.setattr(V.P, "sampling_params",
                        lambda _mode, _temp: ({"max_tokens": 32}, True))
    streamed = []
    result = V.stream_chat(
        _Evaluator(), [{"role": "user", "content": "go"}], "think", None,
        lambda piece, channel: streamed.append((channel, piece)), lambda: False,
        tool_specs=tool_specs)
    return result, streamed


def test_sglang_reasoning_content_is_separate_from_tool_content(monkeypatch):
    tool = '<tool_call>{"name":"stop","arguments":{"reason":"done"}}</tool_call>'
    objects = [
        {"choices": [{"delta": {"reasoning_content": "inspect "}}]},
        {"choices": [{"delta": {"reasoning_content": "scene"}}]},
        {"choices": [{"delta": {"content": tool}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 9}},
    ]
    (content, reasoning, aborted, finish), streamed = _run(monkeypatch, objects)
    assert reasoning == "inspect scene"
    assert content == tool
    assert A.parse_tool_calls(content)[0]["name"] == "stop"
    assert {channel for channel, _ in streamed} == {"reasoning", "content"}
    assert not aborted and finish == "stop"


def test_vllm_inband_think_tags_remain_supported(monkeypatch):
    objects = [{"choices": [{"delta": {"content":
                "<think>look left</think>答：左转"}, "finish_reason": "stop"}]}]
    (content, server_reasoning, _, _), _ = _run(monkeypatch, objects)
    reasoning, visible = A.split_thinking(content, server_reasoning)
    assert reasoning == "look left"
    assert visible == "答：左转"


def test_controller_registration_matches_served_name():
    url, served = P.model_endpoint("qwen35b")
    assert url == "http://127.0.0.1:28900"
    assert served == "Qwen3.6-35B"
    assert P.model_context_window("qwen35b") == 131072


def test_native_tool_chunks_become_complete_navigation_calls(monkeypatch):
    specs = [SimpleNamespace(name='turn', description='rotate', parameters={'type': 'object'})]
    objects = [
        {'choices': [{'delta': {'reasoning': 'turn right'}}]},
        {'choices': [{'delta': {'tool_calls': [{'index': 0, 'function': {'name': 'turn', 'arguments': '{"direction":'}}]}}]},
        {'choices': [{'delta': {'tool_calls': [{'index': 0, 'function': {'arguments': '"right","degrees":60}'}}]}, 'finish_reason': 'tool_calls'}]},
    ]
    (content, reasoning, aborted, finish), _ = _run(monkeypatch, objects, specs)
    calls = A.parse_tool_calls(content)
    assert len(calls) == 1
    assert calls[0]['name'] == 'turn'
    assert calls[0]['arguments'] == {'direction': 'right', 'degrees': 60}
    assert reasoning == 'turn right' and not aborted and finish == 'tool_calls'


def test_incomplete_native_call_does_not_execute(monkeypatch):
    import pytest
    specs = [SimpleNamespace(name='turn', description='rotate', parameters={'type': 'object'})]
    objects = [{'choices': [{'delta': {'tool_calls': [{'index': 0,
                'function': {'name': 'turn', 'arguments': '{"degrees":'}}]}, 'finish_reason': 'length'}]}]
    with pytest.raises(ValueError):
        _run(monkeypatch, objects, specs)


def test_controller_request_preserves_sampling_and_thinking(monkeypatch):
    captured = []
    def respond(request, timeout):
        captured.append(json.loads(request.data))
        return _Response([{'choices': [{'delta': {'content': '答：停止'}, 'finish_reason': 'stop'}]}])
    monkeypatch.setattr(transport.urllib.request, 'urlopen', respond)
    for mode, temp in [('think', None), ('instruct', None), ('think', 0.2)]:
        V.stream_chat(_Evaluator(), [{'role':'user','content':'go'}], mode, temp,
                      lambda *_: None, lambda: False)
    for payload in captured:
        assert payload['stream'] is True
        assert payload['stream_options'] == {'include_usage': True}
        assert payload['top_k'] == 20 and payload['min_p'] == 0.0
        assert payload['presence_penalty'] == 1.5 and payload['repetition_penalty'] == 1.0
    assert captured[0]['chat_template_kwargs'] == {'enable_thinking': True}
    assert (captured[0]['temperature'],captured[0]['top_p'],captured[0]['max_tokens']) == (1.0,0.95,40960)
    assert captured[1]['chat_template_kwargs'] == {'enable_thinking': False}
    assert (captured[1]['temperature'],captured[1]['top_p'],captured[1]['max_tokens']) == (0.7,0.8,32768)
    assert captured[2]['temperature'] == 0.2
