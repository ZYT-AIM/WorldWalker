from worldwalker_harness.runtime.task_reference import prepare_reference_prompt, reference_instruction


def test_reference_is_copied_with_a_relative_idempotent_prompt(tmp_path):
    source = tmp_path / "source.png"
    source.write_bytes(b"original reference image")
    for mode in ("single-view", "three-view", "four-view", "batch-episode"):
        workspace = tmp_path / mode
        workspace.mkdir()
        prompt = reference_instruction("找到参考图中的门。")
        assert prompt == "找到参考图中的门。\n\n参考图的路径是 reference.png"
        assert not list(workspace.iterdir())
        assert prepare_reference_prompt(workspace, source, "找到参考图中的门。") == prompt
        assert (workspace / "reference.png").read_bytes() == source.read_bytes()
        assert prepare_reference_prompt(workspace, source, prompt) == prompt


def test_reference_replaces_previous_file_without_following_symlink(tmp_path):
    source = tmp_path / "source.png"
    source.write_bytes(b"reference")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"keep")
    reference = workspace / "reference.png"
    reference.symlink_to(outside)
    prepare_reference_prompt(workspace, source, "Find the target.")
    assert not reference.is_symlink()
    assert outside.read_bytes() == b"keep"
    assert reference.read_bytes() == b"reference"
    source.write_bytes(b"next task")
    prepare_reference_prompt(workspace, source, "Find the next target.")
    assert reference.read_bytes() == b"next task"
