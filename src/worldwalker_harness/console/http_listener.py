
from http.server import ThreadingHTTPServer
import os
import socket


def create_server(port, handler):
    batch = bool(os.environ.get("VLN_BATCH_TOKEN"))
    inherited = os.environ.get("VLN_BATCH_LISTEN_FD")
    if inherited is None:
        return ThreadingHTTPServer(("127.0.0.1" if batch else "0.0.0.0", port), handler)
    if not batch:
        raise ValueError("an inherited controller listener requires batch isolation")
    listener = socket.socket(fileno=int(inherited))
    try:
        if listener.getsockname() != ("127.0.0.1", port):
            raise ValueError("inherited controller listener address mismatch")
        listener.set_inheritable(False)
        server = ThreadingHTTPServer(
            ("127.0.0.1", port), handler, bind_and_activate=False
        )
        server.socket.close()
        server.socket = listener
        server.server_address = listener.getsockname()
        server.server_name = socket.getfqdn("127.0.0.1")
        server.server_port = port
        server.server_activate()
        return server
    except BaseException:
        listener.close()
        raise
