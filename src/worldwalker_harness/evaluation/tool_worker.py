import base64
import errno
import json
import os
from pathlib import Path
import selectors
import signal
import stat
import subprocess
import sys
import time

WORKSPACE = Path.cwd()
MAX_FILE_BYTES = 64 * 1024 * 1024


def send(data):
    print(json.dumps(data, ensure_ascii=False), flush=True)


def safe_path(value):
    p = Path(value)
    if not p.is_absolute():
        p = WORKSPACE / p
    p = p.resolve()
    if not p.is_relative_to(WORKSPACE) or p.is_relative_to(WORKSPACE / '.runtime'):
        raise PermissionError('path is outside the tool workspace')
    return p


def read_file(path):
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_FILE_BYTES:
            raise ValueError('read requires a regular file of at most 64 MiB')
        data = stream.read(MAX_FILE_BYTES + 1)
        if len(data) > MAX_FILE_BYTES:
            raise ValueError('file exceeds 64 MiB')
        return data


def bash(request):
    timeout = request.get('timeout')
    process = subprocess.Popen(['/bin/bash', '--noprofile', '--norc', '-c', request['command']],
                               cwd=WORKSPACE, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, close_fds=True, start_new_session=True)
    deadline = time.monotonic() + timeout if timeout else None
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)
            while selector.get_map():
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError(f'command timed out after {timeout} seconds')
                for key, _ in selector.select(.1):
                    chunk = os.read(key.fileobj.fileno(), 65536)
                    if chunk:
                        send(dict(id=request['id'], chunk=base64.b64encode(chunk).decode()))
                    else:
                        selector.unregister(key.fileobj)
                if process.poll() is not None:
                    try:
                        os.kill(-1, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            return dict(exitCode=process.wait())
    finally:
        try:
            os.kill(-1, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def execute(request):
    op = request['op']
    if op == 'bash':
        return bash(request)
    path = safe_path(request['path'])
    if op == 'read':
        return base64.b64encode(read_file(path)).decode()
    if op == 'access':
        read_file(path)
        return None
    if op == 'write':
        data = base64.b64decode(request['data'], validate=True)
        if len(data) > MAX_FILE_BYTES:
            raise ValueError('file exceeds 64 MiB')
        flags = os.O_WRONLY | os.O_CREAT | os.O_NONBLOCK
        if request.get('exclusive'):
            flags |= os.O_EXCL
        fd = os.open(path, flags, 0o644)
        try:
            with os.fdopen(fd, 'wb') as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    raise ValueError('write requires a regular file')
                stream.truncate(0)
                stream.write(data)
        except Exception:
            if request.get('exclusive'):
                path.unlink(missing_ok=True)
            raise
        return None
    if op == 'mkdir':
        recursive = request.get('recursive', True)
        path.mkdir(parents=recursive, exist_ok=recursive)
        return None
    if op == 'unlink':
        path.unlink()
        return None
    if op == 'rmdir':
        path.rmdir()
        return None
    if op == 'readdir':
        return sorted(p.name for p in path.iterdir())
    if op == 'realpath':
        return str(path.resolve(strict=True))
    raise ValueError('unknown filesystem operation')


sys.path.insert(0, '/')
from tool_network import start_local_proxy
proxy = start_local_proxy()

for directory in ('.tool-home', '.tool-tmp'):
    (WORKSPACE / directory).mkdir(exist_ok=True)
send(dict(ready=True, isolation='workspace-public-https-v3', workspace=str(WORKSPACE),
          runtime_packages=json.loads(Path('/runtime-packages.json').read_text()),
          pid=os.getpid(), external_network='public_https_proxy_only', host_files=False))
for line in sys.stdin:
    request = json.loads(line)
    try:
        send(dict(id=request['id'], result=execute(request)))
    except Exception as exc:
        send(dict(id=request['id'], error=f'{type(exc).__name__}: {exc}',
                  code=errno.errorcode.get(getattr(exc, 'errno', None))))
