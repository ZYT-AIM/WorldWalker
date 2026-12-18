"""Stage a task's original reference image in the workspace for its prompt."""

import os
from pathlib import Path
import tempfile


REFERENCE_NAME = "reference.png"
REFERENCE_LINE = f"参考图的路径是 {REFERENCE_NAME}"


def reference_instruction(text):
    return text if REFERENCE_LINE in text.splitlines() else f"{text}\n\n{REFERENCE_LINE}"


def prepare_reference_prompt(workspace, source, text):
    data = Path(source).read_bytes()
    root = Path(workspace).resolve()
    stream = tempfile.NamedTemporaryFile(dir=root, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(data)
        os.replace(temporary, root / REFERENCE_NAME)
    finally:
        temporary.unlink(missing_ok=True)
    return reference_instruction(text)
