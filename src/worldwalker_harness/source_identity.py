import hashlib
import os
from pathlib import Path


def source_digest(root):
    root = Path(root)
    digest = hashlib.sha256()
    for directory, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in {'.git', 'node_modules', 'dist', '__pycache__', '.pytest_cache', '.ruff_cache'})
        for name in sorted(files):
            path = Path(directory) / name
            if name.endswith(('.pyc', '.pyo')) or name == '.DS_Store':
                continue
            digest.update(path.relative_to(root).as_posix().encode() + b'\0')
            digest.update(os.readlink(path).encode() if path.is_symlink() else hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()
