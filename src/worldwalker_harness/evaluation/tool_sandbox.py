"""Private filesystem/network for model tools; the trusted agent stays outside.

Build a small, explicit runtime once per Pod on local disk. Each episode mounts
it read-only in fresh mount/PID/network namespaces and binds only its workspace.
No host root, shared filesystem, model credentials, repository or controller sockets are exposed.
"""
import argparse
import ctypes
import fcntl
import hashlib
import importlib.util
import importlib.metadata
import socket
import struct
import time
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile

from worldwalker_harness.evaluation.sandbox import enter_user_namespace, lock_privileges, run
from worldwalker_harness.evaluation.workspace import LOGICAL_WORKSPACE
from worldwalker_harness.paths import search_tool

HERE = Path(__file__).resolve().parent
BINARIES = ('bash', 'cat', 'ls', 'find', 'grep', 'sed', 'awk', 'head', 'tail',
            'wc', 'sort', 'uniq', 'cut', 'tr', 'mkdir', 'mv', 'cp', 'rm', 'touch',
            'stat', 'base64', 'timeout', 'sleep', 'date', 'pwd', 'dirname',
            'basename', 'readlink', 'realpath', 'du', 'od', 'tee', 'xargs', 'env',
            'curl', 'wget', 'which', 'tar', 'gzip', 'unzip')


def prepare_runtime():
    identity = hashlib.sha256(LOGICAL_WORKSPACE.encode())
    search_tools = {name: search_tool(name) for name in ('rg', 'fd')}
    for name, executable in search_tools.items():
        identity.update(f'{name}:{executable}:{executable.stat().st_mtime_ns}'.encode())
    for file in (Path(__file__), HERE / 'tool_worker.py', HERE / 'tool_network.py', Path(sys.executable)):
        identity.update(str(file).encode())
        identity.update(str(file.stat().st_mtime_ns).encode())
        if file.suffix == '.py':
            identity.update(file.read_bytes())
    cache = Path('/tmp/vln-tool-runtimes')
    cache.mkdir(mode=0o700, exist_ok=True)
    destination = cache / identity.hexdigest()[:20]
    with (cache / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (destination / '.complete').is_file():
            return destination
        staging = Path(tempfile.mkdtemp(prefix='build-', dir=cache))
        copied = set()

        def copy_file(source, target=None):
            source = Path(source)
            target = staging / str(target or source).lstrip('/')
            target.parent.mkdir(parents=True, exist_ok=True)
            if target not in copied:
                shutil.copy2(source, target, follow_symlinks=True)
                copied.add(target)
            return target

        def copy_tree(source, target):
            for directory, dirs, files in os.walk(source, followlinks=False):
                dirs[:] = [d for d in dirs if d not in ('__pycache__', 'test', 'tests',
                                                       'site-packages', 'dist-packages')]
                for name in files:
                    if name.endswith(('.pyc', '.pth')):
                        continue
                    p = Path(directory) / name
                    if p.is_file():
                        copy_file(p, Path(target) / p.relative_to(source))

        try:
            for name in BINARIES:
                source = shutil.which(name)
                if not source:
                    raise RuntimeError('required sandbox executable missing: ' + name)
                copy_file(source, '/usr/bin/' + name)
            (staging / 'bin').symlink_to('usr/bin')
            (staging / 'usr/bin/sh').symlink_to('bash')
            copy_file(sys.executable, '/usr/local/bin/python3')
            (staging / 'usr/bin/python3').symlink_to('/usr/local/bin/python3')
            (staging / 'usr/bin/python').symlink_to('/usr/local/bin/python3')
            stdlib = Path(sysconfig.get_path('stdlib'))
            copy_tree(stdlib, f'/usr/local/lib/python{sys.version_info.major}.{sys.version_info.minor}')
            from packaging.requirements import Requirement
            packages = ['numpy', 'Pillow', 'scipy', 'opencv-python-headless',
                        'opencv-python', 'matplotlib', 'pandas', 'scikit-image', 'scikit-learn',
                        'requests', 'pip', 'setuptools', 'wheel', 'imageio',
                        'PyYAML', 'tqdm', 'sympy']
            seen = set()
            versions = {}
            site = f'/usr/local/lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages'
            while packages:
                name = packages.pop()
                dist = importlib.metadata.distribution(name)
                key = dist.metadata['Name'].lower().replace('_', '-')
                if key in seen:
                    continue
                seen.add(key)
                versions[key] = dist.version
                source_root = Path(dist.locate_file('')).resolve()
                for rel in dist.files or []:
                    source = Path(dist.locate_file(rel)).resolve()
                    if not source.is_relative_to(source_root) or not source.is_file():
                        continue
                    if source.suffix in ('.pyc', '.pth'):
                        continue
                    copy_file(source, site + '/' + str(rel))
                for value in dist.requires or []:
                    dep = Requirement(value)
                    if not dep.marker or dep.marker.evaluate({'extra': ''}):
                        packages.append(dep.name)
            (staging / 'runtime-packages.json').write_text(json.dumps(versions, sort_keys=True))
            copy_file('/etc/ssl/certs/ca-certificates.crt')
            for executable in ('pip', 'pip3'):
                file = staging / 'usr/bin' / executable
                file.write_text('#!/bin/sh\nexec python3 -m pip "$@"\n')
                file.chmod(0o755)
            for name in ('rg', 'fd'):
                source = search_tools[name]
                copy_file(source, '/usr/bin/' + name)
            for name in ('libcap.so.2', 'libseccomp.so.2'):
                ctypes.CDLL(name)
            for line in Path('/proc/self/maps').read_text().splitlines():
                library = line.split()[-1]
                if library.startswith('/') and any(n in library for n in ('libcap.so', 'libseccomp.so')):
                    copy_file(library)
                    name = 'libcap.so.2' if 'libcap.so' in library else 'libseccomp.so.2'
                    copy_file(library, str(Path(library).parent / name))
            for file in list(copied):
                with file.open('rb') as stream:
                    elf = stream.read(4) == b'\x7fELF'
                if not elf:
                    continue
                output = subprocess.run(['ldd', str(file)], text=True, capture_output=True, check=False).stdout
                for library in re.findall(r'(?:=>\s+)?(/[^\s()]+)', output):
                    if library.startswith(str(staging)):
                        continue
                    if Path(library).is_file():
                        copy_file(library)
            copy_file(HERE / 'tool_worker.py', '/tool_worker.py')
            copy_file(HERE / 'tool_network.py', '/tool_network.py')
            (staging / 'egress.sock').touch()
            for directory in ('proc', 'dev', 'tmp', 'etc', LOGICAL_WORKSPACE.lstrip('/')):
                (staging / directory).mkdir(parents=True, exist_ok=True)
            for name in ('null', 'zero', 'urandom'):
                (staging / 'dev' / name).touch()
            (staging / 'etc/passwd').write_text(f'root:x:0:0:agent:{LOGICAL_WORKSPACE}:/bin/bash\n')
            (staging / 'etc/group').write_text('root:x:0:\n')
            (staging / '.complete').write_text('workspace-public-https-v3\n')
            staging.rename(destination)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
    return destination


def child(workspace, root, mountpoint, egress):
    workspace = Path(workspace).resolve(strict=True)
    if ctypes.CDLL(None, use_errno=True).unshare(0x40000000) != 0:
        raise OSError(ctypes.get_errno(), 'network namespace unavailable')
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as control:
        fcntl.ioctl(control, 0x8914, struct.pack('16sH14s', b'lo', 0x49, b''))
    mountpoint = Path(mountpoint)
    try:
        run('mount', '--bind', str(root), str(mountpoint))
        run('mount', '-o', 'remount,bind,ro', str(mountpoint))
        target = mountpoint / LOGICAL_WORKSPACE.lstrip('/')
        run('mount', '--bind', str(workspace), str(target))
        run('mount', '-t', 'tmpfs', '-o', 'size=1m,mode=000', 'tmpfs', str(target / '.runtime'))
        for name in ('null', 'zero', 'urandom'):
            run('mount', '--bind', '/dev/' + name, str(mountpoint / 'dev' / name))
        run('mount', '--bind', str(egress), str(mountpoint / 'egress.sock'))
        os.chroot(mountpoint)
        os.chdir(LOGICAL_WORKSPACE)
        lock_privileges()
        env = dict(PATH=LOGICAL_WORKSPACE + '/.tool-home/.local/bin:/usr/bin:/bin', HOME=LOGICAL_WORKSPACE + '/.tool-home',
                   HTTP_PROXY='http://127.0.0.1:18082', HTTPS_PROXY='http://127.0.0.1:18082',
                   http_proxy='http://127.0.0.1:18082', https_proxy='http://127.0.0.1:18082',
                   PIP_INDEX_URL='https://pypi.org/simple', PIP_USER='1',
                   PIP_DISABLE_PIP_VERSION_CHECK='1',
                   PIP_CACHE_DIR=LOGICAL_WORKSPACE + '/.tool-home/pip-cache',
                   MPLCONFIGDIR=LOGICAL_WORKSPACE + '/.tool-home/matplotlib',
                   SSL_CERT_FILE='/etc/ssl/certs/ca-certificates.crt',
                   TMPDIR=LOGICAL_WORKSPACE + '/.tool-tmp', PYTHONHOME='/usr/local',
                   LD_LIBRARY_PATH='/usr/local/lib',
                   PYTHONDONTWRITEBYTECODE='1', LANG='C.UTF-8',
                   OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
        os.execve('/usr/local/bin/python3', ['python3', '-I', '-B', '-u', '/tool_worker.py'], env)
    finally:
        pass


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--child', action='store_true')
    parser.add_argument('--root', type=Path)
    parser.add_argument('--mountpoint', type=Path)
    parser.add_argument('--egress', type=Path)
    args = parser.parse_args()
    if args.child:
        child(args.workspace, args.root, args.mountpoint, args.egress)
    else:
        root = prepare_runtime()
        (args.workspace / '.runtime').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='vln-tool-root-', dir='/tmp') as mountpoint, \
             tempfile.TemporaryDirectory(prefix='vln-egress-', dir='/tmp') as network:
            endpoint = Path(network) / 'proxy.sock'
            profile = Path(os.environ.get('WORLDWALKER_EGRESS_PROFILE',
                                          Path.home() / '.config/worldwalker/egress.sh')).expanduser()
            env = {k: v for k, v in os.environ.items() if k.lower() not in
                   ('http_proxy', 'https_proxy', 'all_proxy', 'no_proxy')}
            command = [sys.executable, '-B', str(HERE / 'tool_network.py'), str(endpoint)]
            if profile.is_file():
                command = ['bash', '-c', 'source "$1"; shift; exec "$@"', 'egress', str(profile), *command]
            parent_pid = os.getpid()
            def broker_parent_death():
                if ctypes.CDLL(None).prctl(1, 9, 0, 0, 0) != 0 or os.getppid() != parent_pid:
                    os._exit(122)
            broker = subprocess.Popen(command, env=env, preexec_fn=broker_parent_death, stdin=subprocess.DEVNULL,
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                for _ in range(100):
                    if endpoint.exists():
                        break
                    if broker.poll() is not None:
                        raise RuntimeError('public egress broker failed')
                    time.sleep(.05)
                else:
                    raise TimeoutError('public egress broker did not start')
                return enter_user_namespace([sys.executable, '-B', '-m', 'worldwalker_harness.evaluation.tool_sandbox',
                                             '--child', '--workspace', str(args.workspace), '--root', str(root),
                                             '--mountpoint', mountpoint, '--egress', str(endpoint)], parent_death=True)
            finally:
                broker.terminate()
                broker.wait(timeout=5)


if __name__ == '__main__':
    raise SystemExit(main())
