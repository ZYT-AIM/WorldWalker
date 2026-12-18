
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import tempfile
import time
import uuid


def _process(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return fields[0], int(fields[1]), fields[19]
    except (OSError, ValueError, IndexError):
        return None


def terminate_tree(proc):
    if proc is None:
        return
    processes = {}
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            info = _process(int(entry.name))
            if info:
                processes[int(entry.name)] = info
    owned = {proc.pid} if proc.pid in processes else set()
    while True:
        expanded = owned | {pid for pid, info in processes.items() if info[1] in owned}
        if expanded == owned:
            break
        owned = expanded

    def live():
        proc.poll()
        return [
            pid
            for pid in owned
            if (now := _process(pid)) is not None
            and now[0] != "Z"
            and now[2] == processes[pid][2]
        ]

    for sig, timeout in ((signal.SIGTERM, 1), (signal.SIGKILL, 2)):
        for pid in live():
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + timeout
        while live() and time.monotonic() < deadline:
            time.sleep(0.02)
        if not live():
            return
    raise RuntimeError("终端子进程未退出，工作区尚未清空")


def prepare_workspace(workspace, template, config):
    workspace = Path(workspace)
    if workspace.is_symlink():
        raise ValueError("工作区不能是符号链接")
    data = Path(template).read_bytes()
    if not data:
        raise ValueError("固定 AGENTS.md 模板为空")
    workspace.mkdir(parents=True, exist_ok=True)
    pi = workspace / ".pi"
    if not (pi.exists() or pi.is_symlink()):
        pi.symlink_to(Path(config).resolve(strict=True), target_is_directory=True)
    wwh = workspace / ".wwh"
    if not (wwh.exists() or wwh.is_symlink()):
        wwh.symlink_to(".pi", target_is_directory=True)
    stream = tempfile.NamedTemporaryFile(dir=workspace, prefix=".agents-", delete=False)
    pending = Path(stream.name)
    try:
        with stream:
            stream.write(data)
        pending.chmod(0o644)
        pending.replace(workspace / "AGENTS.md")
    finally:
        pending.unlink(missing_ok=True)
    return hashlib.sha256(data).hexdigest()


def rotate_workspace(workspace, template, config, archives, stop):
    workspace, template, config, archives = map(
        Path, (workspace, template, config, archives)
    )
    if workspace.is_symlink() or not workspace.is_dir():
        raise ValueError("工作区必须是已有的目录，且不能是符号链接")
    if (
        config.resolve() == workspace.resolve()
        or workspace.resolve() in config.resolve().parents
    ):
        raise ValueError("项目配置必须位于工作区之外")
    if (
        archives.resolve() == workspace.resolve()
        or workspace.resolve() in archives.resolve().parents
    ):
        raise ValueError("备份目录必须位于工作区之外")
    pi = workspace / ".pi"
    if not pi.is_symlink() or pi.resolve(strict=True) != config.resolve(strict=True):
        raise ValueError("工作区 .pi 链接未指向预期的项目配置，已取消清空")
    archives.mkdir(parents=True, exist_ok=True)
    if workspace.stat().st_dev != archives.stat().st_dev:
        raise ValueError("工作区与备份目录不在同一文件系统，已取消清空")
    with (workspace.parent / ".workspace-reset.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stamp = (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
            + "-"
            + uuid.uuid4().hex[:8]
        )
        backup = archives / stamp
        backup.mkdir()
        fresh = Path(tempfile.mkdtemp(prefix=".workspace-reset-", dir=workspace.parent))
        moved = False
        try:
            template_sha256 = prepare_workspace(fresh, template, config)
            fresh.chmod(workspace.stat().st_mode & 0o777)
            receipt = dict(
                backup=str(backup),
                workspace=str(workspace),
                created_at=stamp,
                template=str(template),
                template_sha256=template_sha256,
                preserved=["AGENTS.md", ".pi", ".wwh"],
                status="prepared",
            )
            (backup / "manifest.json").write_text(
                json.dumps(receipt, ensure_ascii=False, indent=2)
            )
            stop()
            old_agents = workspace / "AGENTS.md"
            if old_agents.is_file():
                (backup / "AGENTS.before.md").write_bytes(old_agents.read_bytes())
            shutil.copytree(config, backup / "pi.snapshot", symlinks=False)
            workspace.rename(backup / "workspace")
            moved = True
            try:
                fresh.rename(workspace)
            except BaseException:
                (backup / "workspace").rename(workspace)
                moved = False
                raise
            archived_agents = backup / "workspace/AGENTS.md"
            if archived_agents.is_symlink() and (backup / "AGENTS.before.md").is_file():
                frozen_agents = backup / "AGENTS.frozen.tmp"
                frozen_agents.write_bytes((backup / "AGENTS.before.md").read_bytes())
                frozen_agents.replace(archived_agents)
            (backup / "workspace/.pi").unlink()
            (backup / "pi.snapshot").rename(backup / "workspace/.pi")
            receipt["status"] = "complete"
            (backup / "manifest.json").write_text(
                json.dumps(receipt, ensure_ascii=False, indent=2)
            )
            return receipt
        finally:
            if fresh.exists():
                shutil.rmtree(fresh)
            if not moved:
                shutil.rmtree(backup)
