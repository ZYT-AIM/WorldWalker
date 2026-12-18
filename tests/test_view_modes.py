from io import BytesIO
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from worldwalker_harness.console.four_views import FourViews
from worldwalker_harness.console.terminal import WebTerminal
from worldwalker_harness.simulators.four_views import VIEW_SETTINGS


def test_single_view_uses_the_raw_front_frame_and_its_generation():
    source = dict(scene="scene", episode_id="ep", seq=12, episode_generation=3)
    session = SimpleNamespace(LOCK=threading.RLock(), CURRENT_FRAME=dict(source),
                              STATE=dict(source, frame_jpg=b"raw", display_frame_jpg=b"overlay", status="idle"),
                              CMD={"point_move": None})
    views = FourViews(session)
    assert views.snapshot("single-view") == {
        "ok": True, "source": source,
        "views": [{"view": "front", "image_data": "data:image/jpeg;base64,cmF3"}],
    }
    query = {key: [str(value)] for key, value in source.items()}
    query.update(setting=["single-view"], view=["front"], x=["500"], y=["800"])
    views.queue_point(query)
    request = session.CMD["point_move"]
    assert request["point"] == [500, 800] and "view_depth" not in request
    session.CMD["point_move"] = None
    session.STATE["episode_generation"] += 1
    with pytest.raises(ValueError, match="已过期"):
        views.queue_point(query)
    with pytest.raises(ValueError, match="尚未就绪"):
        views.snapshot("single-view")


def test_view_modes_share_pose_and_use_matching_depth():
    lock = threading.RLock()
    state = dict(scene="scene", episode_id="ep", seq=12, episode_generation=3, status="idle")
    session = SimpleNamespace(
        LOCK=lock, FRAME_CV=threading.Condition(lock), STATE=state, CMD={"point_move": None},
        observation_image=lambda obs: Image.fromarray(obs["rgb"]),
    )

    def encode(image):
        buffer = BytesIO()
        image.save(buffer, format="JPEG")
        return buffer.getvalue()

    session.jpg_bytes = encode
    capture_log = []
    rgb = np.zeros((4, 6, 3), dtype=np.uint8)

    def capture(view, *, want_depth=True):
        capture_log.append(view)
        depth = np.full((4, 6), 2 if view == "back" else 1, dtype=np.float32) if want_depth else None
        return {"rgb": rgb, "depth": depth}

    views = FourViews(session)
    views.publish(capture)
    three = views.snapshot("three-view")
    assert capture_log == ["front", "left", "right"]
    four = views.snapshot("four-view")
    assert three["source"] == four["source"]
    assert [item["view"] for item in four["views"]] == list(VIEW_SETTINGS["four-view"])
    assert views.preview(-1, "three-view")["views"] == three["views"]
    assert views.preview(-1, "four-view")["views"] == four["views"]

    q = {key: [str(value)] for key, value in four["source"].items()}
    q.update(view=["back"], x=["500"], y=["800"])
    with pytest.raises(ValueError, match="不适用于当前模式"):
        views.queue_point(dict(q, setting=["three-view"]))
    views.queue_point(dict(q, setting=["four-view"]))
    assert session.CMD["point_move"]["view_yaw"] == 180
    assert (session.CMD["point_move"]["view_depth"] == 2).all()
    state["seq"] += 1
    with pytest.raises(ValueError, match="已过期"):
        views.queue_point(dict(q, setting=["four-view"]))


@pytest.mark.parametrize("setting", [None, "three-view", "four-view"])
def test_first_terminal_poll_can_return_restart_snapshot(setting, tmp_path, monkeypatch):
    terminal = WebTerminal(SimpleNamespace(), tmp_path, view_setting=setting)
    result = []

    def start(cols, rows):
        terminal.started = True
        terminal.generation += 1
        return terminal.snapshot(0, 0, 0)

    monkeypatch.setattr(terminal, "_restart", start)
    poll = threading.Thread(target=lambda: result.append(terminal.snapshot(0, 0, 0)), daemon=True)
    poll.start()
    poll.join(timeout=2)
    assert result and result[0]["generation"] == 1


@pytest.mark.parametrize("setting", ["single-view", "three-view", "four-view"])
def test_episode_prompt_and_snapshot(setting, tmp_path):
    from worldwalker_harness.evaluation.config import STRICT_ISOLATION
    from worldwalker_harness.evaluation.workspace import new_workspace, prompt_template
    from worldwalker_harness.simulators.four_views import TOOL_VIEW_SETTINGS, validate_snapshot

    workspace = tmp_path / "episode"
    new_workspace(tmp_path, workspace, setting, isolation=STRICT_ISOLATION)
    assert (workspace / "AGENTS.md").read_bytes() == prompt_template(setting).read_bytes()
    assert "笔记.md" in (workspace / "AGENTS.md").read_text()
    assert (workspace / ".pi/skills/vln-visual-reference/scripts/visualize_point.py").is_file()
    frame = dict(scene="test", episode_id="1", seq=4)
    images = [dict(view=v, image_data="data:image/jpeg;base64,cmF3") for v in TOOL_VIEW_SETTINGS[setting]]
    snapshot = dict(ok=True, views=images, source=dict(frame, episode_generation=2), hfov=90)
    validate_snapshot(snapshot, setting, frame, 2)
    with pytest.raises(RuntimeError):
        validate_snapshot(snapshot, setting, frame, 3)
    with pytest.raises(RuntimeError):
        validate_snapshot(dict(snapshot, views=images[:-1]), setting, frame, 2)


def test_console_model_list_and_prompt():
    from worldwalker_harness.console import webui
    from worldwalker_harness.console.app import NavigationSession
    from worldwalker_harness.models import prompts

    config = webui.config(["s"], "s", {"s": ["1"]}, modes=prompts.mode_list(),
                          models=prompts.model_list())
    assert [entry["key"] for entry in config["modes"]] == ["think", "instruct"]
    assert [entry["key"] for entry in config["models"]] == list(prompts.MODELS)
    session = NavigationSession()
    handler = session.Handler.__new__(session.Handler)
    for kind in ("point", "upload", "bbox", ""):
        preview = handler._prompt({"reference_kind": [kind], "instruction": ["进门"]})
        assert preview["max_calls_per_turn"] == prompts.MAX_CALLS_PER_TURN
        assert "进门" in preview["text"] and "<tools>" in preview["sys_text"]
    assert handler._cmd({"do": ["start"], "instruction": ["原地左转90度"]}, True) == "ok"
    assert session.CMD["direct_turn"] == ("原地左转90度", "left", 90.0)


@pytest.mark.parametrize("setting", ["single-view", "three-view", "four-view"])
def test_public_config_with_explicit_controller(setting):
    from worldwalker_harness.evaluation.config import validate_config

    config = dict(agent_profile="qwen36-35b", layout="lean", datasets="r2r,rxr",
                  tool_setting=setting, controller_model_url="http://127.0.0.1:28900/v1")
    assert validate_config(config)["tool_setting"] == setting
    with pytest.raises(ValueError, match="tool_setting"):
        validate_config(dict(config, tool_setting="two-view"))
