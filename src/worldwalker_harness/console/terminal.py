
import os
from pathlib import Path
import base64
import time
import threading
import signal
import select
import struct
import fcntl
import termios
import subprocess
import shlex


def navigation_pi_environment(view_tools):
    from worldwalker_harness.console.model_scope import navigation_model_patterns

    scope = shlex.quote(','.join(navigation_model_patterns()))
    root = Path(view_tools).parent.parent
    extensions = (
        view_tools,
        root / "WorldWalker/extensions/project-models.ts",
        root / "WorldWalker/extensions/agent-result.ts",
        root / "WorldWalker/extensions/worldwalker-system-prompt.ts",
    )
    context = " --no-extensions" + "".join(
        " --extension " + shlex.quote(str(path)) for path in extensions
    )
    skill = root / "skills/vln-visual-reference/SKILL.md"
    return {'BASH_FUNC_pi%%': '() { command pi --no-skills --skill ' + shlex.quote(str(skill)) +
            ' --models ' + scope + context + ' "$@"; }'}


class WebTerminal:

    def __init__(self, session, cwd, *, view_setting=None):
        self.session = session
        self.view_setting = view_setting
        self.workspace_reset_error = None
        self.configured_cwd = os.path.abspath(cwd)
        self.cwd = self.configured_cwd
        self.cv = threading.Condition()
        self.restart_lock = threading.RLock()
        self.proc = None
        self.master = None
        self.generation = 0
        self.base = 0
        self.output = bytearray()
        self.exit_code = None
        self.started = False

    @property
    def workspace_template(self):
        repo = Path(self.session.REPO_ROOT)
        return repo / "configs/pi" / (self.view_setting or "single-view") / "AGENTS.md"

    @property
    def workspace_config(self):
        return Path(self.session.REPO_ROOT) / "configs/pi/WorldWalker"

    def _append_locked(self, data):
        if not data:
            return
        self.output.extend(data)
        extra = len(self.output) - self.session.TERMINAL_MAX_BUFFER
        if extra > 0:
            del self.output[:extra]
            self.base += extra
        self.cv.notify_all()

    def _reader(self, master, proc, generation):
        while True:
            try:
                ready, _, _ = select.select([master], [], [], 0.5)
                if not ready:
                    if proc.poll() is not None:
                        break
                    continue
                data = os.read(master, 65536)
                if not data:
                    break
            except (OSError, ValueError):
                break
            with self.cv:
                if generation != self.generation:
                    return
                self._append_locked(data)
        try:
            code = proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            code = proc.poll()
        with self.cv:
            if generation != self.generation:
                return
            self.exit_code = code
            self._append_locked(
                f"\r\n[terminal exited: {code}] 点击“重启终端”重新打开。\r\n".encode()
            )

    @staticmethod
    def _winsize(fd, cols, rows):
        cols = max(20, min(500, int(cols)))
        rows = max(5, min(300, int(rows)))
        fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))

    def _terminate(self, proc, master):
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                try:
                    proc.terminate()
                except ProcessLookupError:
                    pass
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    proc.kill()
                try:
                    proc.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass
        if master is not None:
            try:
                os.close(master)
            except OSError:
                pass

    def restart(self, cols=100, rows=30):
        with self.restart_lock:
            return self._restart(cols, rows)

    def prepare_reference_prompt(self, source, text):
        from worldwalker_harness.runtime.task_reference import prepare_reference_prompt

        with self.restart_lock:
            return prepare_reference_prompt(self.cwd, source, text)

    def reset_workspace(self, generation, cols=100, rows=30):
        from worldwalker_harness.console.terminal_workspace import (
            rotate_workspace,
            terminate_tree,
        )

        with self.restart_lock:
            if not isinstance(generation, int) or generation != self.generation:
                raise ValueError("终端已发生变化，请等待刷新后再重试")
            if self.workspace_reset_error:
                raise ValueError(self.workspace_reset_error)

            if os.path.abspath(self.cwd) != self.configured_cwd:
                raise ValueError("终端没有使用指定工作区，已取消清空")

            def stop():
                with self.cv:
                    proc, master = self.proc, self.master
                    self.proc = self.master = None
                    self.started = (
                        True
                    )
                    self.generation += 1
                    self.cv.notify_all()
                try:
                    terminate_tree(proc)
                except Exception as exc:
                    self.workspace_reset_error = (
                        f"旧终端未停止，请检查残留进程后重试。详情为 {exc}"
                    )
                    raise
                finally:
                    if master is not None:
                        os.close(master)

            receipt = rotate_workspace(
                self.cwd,
                self.workspace_template,
                self.workspace_config,
                Path(self.configured_cwd).parent / "workspace-backups",
                stop,
            )
            try:
                result = self._restart(cols, rows, prepare=False)
            except Exception as exc:
                raise OSError(
                    f"工作区已重置，备份在 {receipt['backup']}。终端启动失败，{exc}"
                ) from exc
            result["workspace_reset"] = receipt
            return result

    def _restart(self, cols, rows, *, prepare=True):
        if prepare:
            from worldwalker_harness.console.terminal_workspace import prepare_workspace

            prepare_workspace(self.cwd, self.workspace_template, self.workspace_config)
        with self.cv:
            old_proc, old_master = self.proc, self.master
            self.proc = self.master = None
            self.generation += 1
            generation = self.generation
            self.base = 0
            self.output.clear()
            self.exit_code = None
            self.started = True
            self.cv.notify_all()
        self._terminate(old_proc, old_master)

        master, slave = os.openpty()
        self._winsize(slave, cols, rows)
        env = os.environ.copy()
        env.update(navigation_pi_environment(self.workspace_template.with_name("tools.ts")))
        env.update(
            {
                "TERM": "xterm-256color",
                "PI_VLN_INTERACTIVE": "1",
                "PI_VLN_VIEW_SETTING": self.view_setting or "",
                "COLORTERM": "truecolor",
                "PS1": r"\u@\h:\w\$ ",
            }
        )
        command = [
            "/usr/bin/setsid",
            "--wait",
            "--ctty",
            "/bin/bash",
            "--noprofile",
            "--norc",
            "-i",
        ]
        try:
            proc = subprocess.Popen(
                command,
                cwd=self.cwd,
                env=env,
                stdin=slave,
                stdout=slave,
                stderr=slave,
                close_fds=True,
            )
        except Exception:
            os.close(master)
            os.close(slave)
            raise
        finally:
            try:
                os.close(slave)
            except OSError:
                pass
        with self.cv:
            stale = generation != self.generation
            if not stale:
                self.proc, self.master = proc, master
                self.cv.notify_all()
        if stale:
            self._terminate(proc, master)
            return self.snapshot(0, 0, 0)
        threading.Thread(
            target=self._reader, args=(master, proc, generation), daemon=True
        ).start()
        with self.cv:
            deadline = time.monotonic() + 1
            while (
                generation == self.generation
                and not self.output
                and proc.poll() is None
                and time.monotonic() < deadline
            ):
                self.cv.wait(deadline - time.monotonic())
            output_before_command = len(self.output)
        self.write(b"pi\r")
        with self.cv:
            deadline = time.monotonic() + 0.25
            while (
                generation == self.generation
                and len(self.output) == output_before_command
                and proc.poll() is None
                and time.monotonic() < deadline
            ):
                self.cv.wait(deadline - time.monotonic())
        return self.snapshot(0, 0, 0)

    def ensure(self):
        with self.restart_lock:
            with self.cv:
                should_start = not self.started
            if should_start:
                self._restart(100, 30)

    def snapshot(self, since, generation, wait=15):
        self.ensure()
        deadline = time.monotonic() + max(0, min(float(wait), 20))
        with self.cv:
            while (
                generation == self.generation
                and self.base <= since <= self.base + len(self.output)
                and since == self.base + len(self.output)
                and self.proc is not None
                and self.proc.poll() is None
            ):
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                self.cv.wait(left)
            end = self.base + len(self.output)
            reset = generation != self.generation or since < self.base or since > end
            start = self.base if reset else since
            data = bytes(self.output[start - self.base :])
            running = self.proc is not None and self.proc.poll() is None
            return {
                "ok": True,
                "generation": self.generation,
                "cursor": end,
                "reset": reset,
                "output": base64.b64encode(data).decode("ascii"),
                "running": running,
                "exit_code": self.exit_code,
                "cwd": self.cwd,
                "workspace_reset_supported": True,
            }

    def write(self, data):
        if not isinstance(data, (bytes, bytearray)) or not data:
            return
        if len(data) > self.session.TERMINAL_MAX_INPUT:
            raise ValueError("终端输入过长")
        with self.cv:
            master = self.master
            running = self.proc is not None and self.proc.poll() is None
        if master is None or not running:
            raise ValueError("终端未运行")
        view = memoryview(data)
        while view:
            written = os.write(master, view)
            view = view[written:]

    def resize(self, cols, rows):
        with self.cv:
            master = self.master
        if master is not None:
            self._winsize(master, cols, rows)

    def close(self):
        with self.cv:
            proc, master = self.proc, self.master
            self.proc = self.master = None
            self.generation += 1
            self.cv.notify_all()
        self._terminate(proc, master)
