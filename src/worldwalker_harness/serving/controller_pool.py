"""Track 35B controller heartbeats and route requests to the least busy node."""
import argparse
import errno
from contextlib import contextmanager
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import random
import threading
import time
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, build_opener

HOP_HEADERS = {'connection', 'transfer-encoding', 'keep-alive', 'proxy-connection', 'upgrade', 'host'}


class Pool:
    def __init__(self, directory, job, nodes, lease=15):
        self.directory, self.job, self.nodes, self.lease = Path(directory), job, nodes, lease
        self.lock, self.active = threading.Lock(), {}
        self.last_rows = {}

    def workers(self):
        workers = []
        for rank in range(self.nodes):
            try:
                try:
                    for attempt in range(3):
                        try:
                            row = json.loads((self.directory/f'{rank}.json').read_text())
                            break
                        except OSError as exc:
                            if exc.errno != errno.ESTALE or attempt == 2:
                                raise
                            time.sleep(.02)
                    self.last_rows[rank] = row
                except OSError as exc:
                    if exc.errno != errno.ESTALE or rank not in self.last_rows:
                        raise
                    row = self.last_rows[rank]
                url = urlsplit(row['url'])
                if (row['job'] == self.job and row['rank'] == rank and row['ready']
                        and 0 <= time.time()-row['time'] <= self.lease
                        and url.scheme == 'http' and url.hostname and not url.username and not url.password
                        and not url.path and not url.query and not url.fragment):
                    workers.append(row)
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return workers

    @contextmanager
    def request(self):
        with self.lock:
            workers = self.workers()
            if not workers:
                raise RuntimeError('no ready controller nodes')
            random.shuffle(workers)
            url = min(workers, key=lambda r: self.active.get(r['url'], 0))['url']
            self.active[url] = self.active.get(url, 0)+1
        try:
            yield url
        finally:
            with self.lock:
                self.active[url] -= 1


def make_server(host, port, pool):
    class Server(ThreadingHTTPServer):
        daemon_threads = True
        request_queue_size = 4096

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def reply(self, status, value):
            body = json.dumps(value).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == '/health':
                workers = pool.workers()
                return self.reply(200 if len(workers) == pool.nodes else 503, dict(
                    job_id=pool.job, ready_workers=len(workers), expected_workers=pool.nodes,
                    workers=workers, active_requests=dict(pool.active)))
            self.relay()

        def do_POST(self):
            self.relay()

        def relay(self):
            sent, connection = False, None
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 <= length <= 64*1024*1024 or self.headers.get('Transfer-Encoding'):
                    return self.reply(413, {'error': 'unsupported request body framing/size'})
                body = self.rfile.read(length) if length else None
                with pool.request() as url:
                    target = urlsplit(url)
                    connection = http.client.HTTPConnection(target.hostname, target.port, timeout=1800)
                    headers = {k:v for k,v in self.headers.items() if k.lower() not in HOP_HEADERS}
                    connection.request(self.command, self.path, body=body, headers=headers)
                    response = connection.getresponse()
                    self.send_response(response.status)
                    for key, value in response.getheaders():
                        if key.lower() not in HOP_HEADERS:
                            self.send_header(key, value)
                    self.send_header('Connection', 'close')
                    self.end_headers()
                    self.close_connection, sent = True, True
                    while chunk := response.read1(65536):
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    print(json.dumps(dict(backend=url, method=self.command, path=self.path,
                                          status=response.status)), flush=True)
            except Exception as exc:
                if not sent:
                    self.reply(502, {'error': str(exc)})
                else:
                    self.close_connection = True
            finally:
                if connection:
                    connection.close()

    return Server((host, port), Handler)


def heartbeat(pool, rank, url):
    pool.directory.mkdir(parents=True, exist_ok=True)
    opener = build_opener(ProxyHandler({}))
    while True:
        ready = False
        try:
            with opener.open('http://127.0.0.1:28900/health', timeout=3) as response:
                ready = response.status == 200
            with opener.open('http://127.0.0.1:28900/v1/models', timeout=3) as response:
                ready = ready and 'Qwen3.6-35B' in [m['id'] for m in json.load(response)['data']]
        except Exception:
            ready = False
        temporary = pool.directory/f'.{rank}.{os.getpid()}.tmp'
        temporary.write_text(json.dumps(dict(job=pool.job, rank=rank, url=url, ready=ready, time=time.time())))
        temporary.replace(pool.directory/f'{rank}.json')
        time.sleep(2)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--directory', required=True, type=Path)
    parser.add_argument('--job', required=True)
    parser.add_argument('--rank', required=True, type=int)
    parser.add_argument('--nodes', required=True, type=int)
    parser.add_argument('--node-url', required=True)
    parser.add_argument('--port', type=int, default=28901)
    args = parser.parse_args()
    if args.nodes not in (2, 4) or not 0 <= args.rank < args.nodes:
        parser.error('two or four nodes and rank 0..nodes-1 required')
    pool = Pool(args.directory, args.job, args.nodes)
    if args.rank == 0:
        threading.Thread(target=heartbeat, args=(pool, args.rank, args.node_url), daemon=True).start()
        make_server('0.0.0.0', args.port, pool).serve_forever()
    else:
        heartbeat(pool, args.rank, args.node_url)


if __name__ == '__main__':
    main()
