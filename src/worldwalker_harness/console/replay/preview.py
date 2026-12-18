"""Isolated replay preview for acceptance before restarting the live console."""
import argparse
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

from worldwalker_harness.console.http import handler_for


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--port', type=int, default=5010)
    args = parser.parse_args()
    handler = handler_for(SimpleNamespace(http_get=None, http_post=None))
    server = ThreadingHTTPServer(('0.0.0.0', args.port), handler)
    try:
        server.serve_forever()
    finally:
        if hasattr(server, 'trace_replay'):
            server.trace_replay[1].close()
        server.server_close()


if __name__ == '__main__':
    main()
