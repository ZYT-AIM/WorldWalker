
from pathlib import Path
from tempfile import TemporaryDirectory
import time


class PolicyInterrupted(Exception):
    pass


class PolicyRecorder:

    def __init__(self, output=None):
        self.temporary = (
            TemporaryDirectory(prefix="vln-policy-") if output is None else None
        )
        self.directory = Path(output if output is not None else self.temporary.name)
        self.directory.mkdir(parents=True, exist_ok=True)

    def close(self):
        if self.temporary is not None:
            self.temporary.cleanup()


class StreamDisplay:
    def __init__(self, module):
        self.module = module
        self.started = time.monotonic()
        self.buffers = {"content": [], "reasoning": []}
        module.set_state(
            stream={"active": True, "text": "", "reasoning": "", "n": 0, "dt": 0.0}
        )

    def update(self, piece, channel="content"):
        self.buffers.setdefault(channel, []).append(piece)
        self.module.set_state(
            stream=dict(
                active=True,
                text="".join(self.buffers["content"]),
                reasoning="".join(self.buffers["reasoning"]),
                n=sum(len(parts) for parts in self.buffers.values()),
                dt=time.monotonic() - self.started,
            )
        )

    def finish(self):
        self.module.set_state(
            stream={"active": False, "text": "", "reasoning": "", "n": 0, "dt": 0.0}
        )
