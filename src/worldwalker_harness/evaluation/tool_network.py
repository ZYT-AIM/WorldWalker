import base64
import ipaddress
import os
import select
import socket
import socketserver
import sys
import threading
from urllib.parse import urlsplit


def public_addresses(host):
    host = host.lower().rstrip('.')
    if host == 'localhost' or host.endswith(('.local', '.internal', '.example.invalid', '.example.invalid')):
        raise ValueError('destination denied')
    addresses = list(dict.fromkeys(row[4][0] for row in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)))
    def allowed(value):
        ip = ipaddress.ip_address(value)
        return (ip.is_global and not ip.is_multicast and not ip.is_reserved
                and not getattr(ip, 'sixtofour', None) and not getattr(ip, 'teredo', None))
    if not addresses or not all(allowed(ip) for ip in addresses):
        raise ValueError('non-public destination denied')
    return addresses


def header(sock):
    data = bytearray()
    while not data.endswith(b'\r\n\r\n'):
        byte = sock.recv(1)
        if not byte or len(data) >= 16384:
            raise ValueError('invalid proxy header')
        data.extend(byte)
    return bytes(data)


def relay(a, b):
    while True:
        readable, _, _ = select.select([a, b], [], [], 120)
        if not readable:
            return
        for src in readable:
            data = src.recv(65536)
            if not data:
                return
            (b if src is a else a).sendall(data)


def connect_public(host):
    addresses = public_addresses(host)
    upstream = os.environ.get('HTTPS_PROXY') or os.environ.get('https_proxy')
    for ip in addresses:
        try:
            if not upstream:
                return socket.create_connection((ip, 443), timeout=15)
            proxy = urlsplit(upstream)
            if proxy.scheme != 'http' or proxy.hostname in ('127.0.0.1', 'localhost') and proxy.port == 18080:
                raise ValueError('unsupported upstream')
            s = socket.create_connection((proxy.hostname, proxy.port or 80), timeout=15)
            target = f'[{ip}]:443' if ':' in ip else f'{ip}:443'
            auth = ''
            if proxy.username:
                auth = 'Proxy-Authorization: Basic ' + base64.b64encode((proxy.username + ':' + (proxy.password or '')).encode()).decode() + '\r\n'
            s.sendall(f'CONNECT {target} HTTP/1.1\r\nHost: {target}\r\n{auth}\r\n'.encode())
            if header(s).split(b' ', 2)[1] != b'200':
                s.close()
                raise OSError('upstream CONNECT denied')
            return s
        except OSError:
            continue
    raise OSError('public HTTPS connection unavailable')


class Broker(socketserver.BaseRequestHandler):
    def handle(self):
        self.request.settimeout(20)
        upstream = None
        try:
            raw = header(self.request)
            method, target, version = raw.split(b'\r\n', 1)[0].decode('ascii').split()
            parsed = urlsplit('//' + target)
            if method != 'CONNECT' or parsed.port != 443 or parsed.username or parsed.password or parsed.path or not parsed.hostname:
                raise ValueError('only public HTTPS CONNECT on 443 is allowed')
            upstream = connect_public(parsed.hostname)
            self.request.sendall(b'HTTP/1.1 200 Connection Established\r\n\r\n')
            relay(self.request, upstream)
        except (OSError, ValueError, UnicodeError):
            try:
                self.request.sendall(b'HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n')
            except OSError:
                pass
        finally:
            if upstream:
                upstream.close()


class UnixServer(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True
    request_queue_size = 64


def start_local_proxy():
    class Bridge(socketserver.BaseRequestHandler):
        def handle(self):
            try:
                with socket.socket(socket.AF_UNIX) as remote:
                    remote.connect('/egress.sock')
                    relay(self.request, remote)
            except OSError:
                pass
    class LocalServer(socketserver.ThreadingTCPServer):
        daemon_threads = True
        allow_reuse_address = True
    server = LocalServer(('127.0.0.1', 18082), Bridge)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


if __name__ == '__main__':
    with UnixServer(sys.argv[1], Broker) as server:
        os.chmod(sys.argv[1], 0o600)
        server.serve_forever()
