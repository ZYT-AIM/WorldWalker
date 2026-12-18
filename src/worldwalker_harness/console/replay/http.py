import json
import os
import struct
from pathlib import Path
import threading

from worldwalker_harness import paths
from worldwalker_harness.console import webui
from .catalog import Catalog, json_read
from .rendering import FrameRenderer
from .cache import DiskFrameCache

_creation_lock = threading.Lock()


def store(server):
    with _creation_lock:
        if not hasattr(server, 'trace_replay'):
            config = Path(os.environ.get('NAV_TRACE_REPLAY_CONFIG', paths.CONFIGS/'trace-replay.json'))
            settings = json_read(config)
            cache = settings.get('cache')
            disk = DiskFrameCache(cache['root'], cache['limit_bytes']) if cache else None
            server.trace_replay = Catalog(settings), FrameRenderer(disk)
        return server.trace_replay


def handle(handler, path, query):
    if path not in ('/replay', '/replay/') and not path.startswith('/replay/api/'):
        return False
    if os.environ.get('VLN_BATCH_TOKEN'):
        handler._send('not found', 'text/plain', 404)
        return True
    if path in ('/replay', '/replay/'):
        page = webui.static('replay.html')
        handler._send(page[0], page[1])
        return True
    def param(name, default=''):
        return query.get(name, [default])[0]
    try:
        catalog, renderer = store(handler.server)
        if path == '/replay/api/catalog':
            data = catalog.summary()
        elif path == '/replay/api/episodes':
            data = catalog.search(param('dataset'), param('model'), param('map'), param('q'),
                                  max(0, int(param('offset', '0'))), min(100, max(1, int(param('limit', '30')))))
        elif path == '/replay/api/episode':
            episode = catalog.episode(param('id'))
            renderer.prepare(episode)
            data = episode['plan']
        elif path == '/replay/api/cache':
            data = renderer.preparation(catalog.episode(param('id')))
        elif path == '/replay/api/frames':
            episode = catalog.episode(param('id'))
            if param('revision') != episode['plan']['revision']:
                raise ValueError('Archive version changed. Reload the episode.')
            indices = [int(value) for value in param('poses').split(',')]
            if not 1 <= len(indices) <= 16 or len(indices) != len(set(indices)):
                raise ValueError('Frame batches require 1 to 16 distinct indices')
            if any(index < 0 or index >= len(episode['plan']['poses']) for index in indices):
                raise ValueError('Unknown replay frame')
            images = [renderer.frame(episode, index) for index in indices]
            header = json.dumps(dict(indices=indices, lengths=[len(image) for image in images])).encode()
            handler._send(struct.pack('!I',len(header))+header+b''.join(images), 'application/octet-stream')
            return True
        elif path == '/replay/api/frame':
            episode = catalog.episode(param('id'))
            if param('revision') != episode['plan']['revision']:
                raise ValueError('Archive version changed. Reload the episode.')
            image = renderer.frame(episode, int(param('pose')))
            handler._send(image, 'image/jpeg')
            return True
        elif path == '/replay/api/image':
            image, mime = catalog.image(param('id'), int(param('index')))
            handler._send(image, mime)
            return True
        else:
            handler._send('not found', 'text/plain', 404)
            return True
        handler._send(json.dumps(data, ensure_ascii=False, allow_nan=False), 'application/json; charset=utf-8')
    except (ValueError, KeyError, IndexError) as exc:
        handler._send(json.dumps({'error': str(exc)}, ensure_ascii=False), 'application/json; charset=utf-8', 400)
    except (OSError, RuntimeError) as exc:
        handler._send(json.dumps({'error': str(exc)}, ensure_ascii=False), 'application/json; charset=utf-8', 503)
    return True
