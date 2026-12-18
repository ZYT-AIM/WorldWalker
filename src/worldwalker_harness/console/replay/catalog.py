from collections import Counter, OrderedDict
import base64
import hashlib
import json
from pathlib import Path
import re
import threading

from worldwalker_harness.evaluation.recovery import episode_directory
from .timeline import make_timeline, message_time

DATASETS = {'r2r': 'R2R', 'rxr': 'RxR', 'hm3d_v2': 'HM3D v2', 'hm3d_ovon': 'HM3D-OVON'}


def json_read(path):
    with path.open(encoding='utf-8') as stream:
        return json.load(stream)


def inside(root, path):
    root, path = root.resolve(), path.resolve()
    if not path.is_relative_to(root):
        raise ValueError('Archive path falls outside the registered dataset')
    return path


def rows(path):
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Catalog:
    def __init__(self, config):
        self.config = config
        self.sources = {s['id']: dict(s, path=Path(s['root']).resolve()) for s in config['sources']}
        self.entries, self.by_id, self.errors = [], {}, []
        self.lock = threading.RLock()
        self.loaded = OrderedDict()
        for source in self.sources.values():
            try:
                self._index(source)
            except (OSError, ValueError, KeyError) as exc:
                self.errors.append(dict(source=source['id'], error=str(exc)))

    def _index(self, source):
        base = inside(source['path'], source['path']/source['archive'])
        layout = source.get('episode_layout', 'standard')
        if layout not in ('standard', 'flat'):
            raise ValueError('Unknown archive layout: '+str(layout))
        count = 0
        for row in rows(base/'manifest.jsonl'):
            dataset = row.get('category') if row['dataset'] == 'objectnav' else row['dataset']
            if dataset not in DATASETS:
                continue
            logical_id = row['logical_id']
            if not re.fullmatch(r'[a-f0-9]{16,64}', logical_id):
                raise ValueError('Invalid logical_id')
            key = source['id'] + ':' + logical_id
            if key in self.by_id:
                raise ValueError('Duplicate episode in manifest: ' + logical_id)
            if layout == 'flat':
                relative = Path('episodes')/dataset/logical_id
            else:
                relative = episode_directory(Path(), row)
            entry = dict(id=key, source=source['id'], logical_id=logical_id,
                         dataset=dataset, model=source['model'], map=source['map'],
                         scene=row['scene'], episode_id=str(row['episode_id']),
                         instruction=row['instruction'], split=row['split'])
            self.entries.append(entry)
            self.by_id[key] = (entry, row, base/relative)
            count += 1
        source['count'] = count

    def summary(self):
        counts = Counter(e['dataset'] for e in self.entries)
        return dict(datasets=[dict(id=k, label=v, count=counts[k]) for k, v in DATASETS.items()],
                    variants=[dict(source=s['id'], model=s['model'], map=s['map'],
                                   count=s.get('count', 0)) for s in self.sources.values()],
                    total=len(self.entries), errors=self.errors)

    def search(self, dataset='', model='', map_value='', query='', offset=0, limit=30):
        if dataset and dataset not in DATASETS:
            raise ValueError('Unknown dataset')
        if map_value not in ('', 'true', 'false'):
            raise ValueError('Unknown map label')
        query = query.casefold().strip()
        found = [e for e in self.entries if (not dataset or e['dataset'] == dataset)
                 and (not model or e['model'] == model)
                 and (map_value == '' or e['map'] == (map_value == 'true'))
                 and (not query or query in (e['scene']+' '+e['instruction']+' '+e['episode_id']+' '+e['logical_id']).casefold())]
        return dict(total=len(found), offset=offset, episodes=found[offset:offset+limit])

    def episode(self, key):
        with self.lock:
            if key in self.loaded:
                self.loaded.move_to_end(key)
                return self.loaded[key]
            if key not in self.by_id:
                raise KeyError('Unknown archived episode')
            entry, row, directory = self.by_id[key]
            root = self.sources[entry['source']]['path']
            directory = inside(root, directory)
            attempts = sorted(directory.glob('attempt-*'), reverse=True)
            attempt = None
            for candidate in attempts:
                candidate = inside(root, candidate)
                receipt = inside(candidate, candidate/'_SUCCESS.json')
                if receipt.is_file() and json_read(receipt).get('archive_complete') is True:
                    attempt = candidate
                    break
            if attempt is None:
                raise ValueError('No completed archived attempt found')
            def file(name):
                return inside(attempt, attempt/name)
            result = json_read(file('result.json'))
            if result['logical_id'] != row['logical_id'] or result['scene'] != row['scene']:
                raise ValueError('Archive identity does not match the manifest')
            if result.get('model') != entry['model']:
                raise ValueError('Archived model ID does not match the source label')
            trajectory = list(rows(file('controller/trajectory.jsonl')))
            initial = json_read(file('controller/initial-frame.json'))
            images = []
            if initial.get('image_data'):
                images.append(dict(data=initial['image_data'].split(',', 1)[-1], mime='image/jpeg', label='Initial observation'))
            initial_image = 0 if images else None
            messages = []
            for item in rows(file('session.jsonl')):
                message = item.get('message', {})
                role = message.get('role')
                if item.get('type') != 'message' or role not in ('assistant', 'toolResult', 'user'):
                    continue
                blocks = []
                for block in message.get('content', []):
                    kind = block.get('type')
                    if kind in ('text', 'thinking'):
                        blocks.append(dict(type=kind, text=block.get(kind, '')))
                    elif kind == 'toolCall':
                        blocks.append(dict(type='toolCall', id=block.get('id'), name=block.get('name', ''),
                                           text=json.dumps(block.get('arguments', {}), ensure_ascii=False, indent=2)))
                image_index = None
                if role == 'toolResult':
                    saved = (message.get('details') or {}).get('savedPath')
                    if saved and re.fullmatch(r'observation-\d+\.(jpg|png)', Path(saved).name):
                        image_path = file('workspace/observation/'+Path(saved).name)
                        if image_path.is_file():
                            image_index = len(images)
                            images.append(dict(path=image_path, mime='image/png' if image_path.suffix == '.png' else 'image/jpeg', label=Path(saved).name))
                    if image_index is None:
                        block = next((b for b in message.get('content', []) if b.get('type') == 'image'), None)
                        if block and block.get('data') and block.get('mimeType') in ('image/png', 'image/jpeg'):
                            image_index = len(images)
                            images.append(dict(data=block['data'], mime=block['mimeType'], label=message.get('toolName', 'Observation')))
                messages.append(dict(role=role, tool=message.get('toolName'), tool_call_id=message.get('toolCallId'), blocks=blocks,
                                     source_time=message_time(item), image=image_index,
                                     error=bool(message.get('isError'))))
            plan = make_timeline(trajectory, messages)
            from .markers import attach_targets
            attach_targets(plan)
            camera, asset_root, scene = self._render_spec(row, result, initial)
            revision = hashlib.sha256((digest(file('controller/trajectory.jsonl'))+
                                       digest(file('session.jsonl'))+digest(file('result.json'))).encode()).hexdigest()[:24]
            plan.update(id=key, revision=revision, entry=entry, camera=camera,
                        initial_image=initial_image,
                        result={k: result.get(k) for k in ('navigation_success', 'metrics', 'steps', 'reason', 'agent_turns', 'model')},
                        images=[dict(index=i, label=image['label']) for i, image in enumerate(images)])
            episode = dict(plan=plan, images=images, camera=camera, asset_root=asset_root, scene=scene,
                           kind='objectnav' if row['dataset'] == 'objectnav' else 'vln', attempt=attempt)
            self.loaded[key] = episode
            while len(self.loaded) > 4:
                self.loaded.popitem(last=False)
            return episode

    def _render_spec(self, row, result, initial):
        if row['dataset'] == 'objectnav':
            camera = result.get('camera')
            if not camera:
                raise ValueError('Missing camera parameters from the recorded run')
            root = Path(self.config['asset_roots']['objectnav']).resolve()
            asset = inside(root, Path(result['asset_path']))
            if result.get('asset_type') != 'mesh':
                raise ValueError('This replay entry point supports official mesh scenes only')
        else:
            if result.get('habitat_config_sha256') != self.config['vln_config_sha256']:
                raise ValueError('Historical R2R/RxR camera configuration is unregistered. Check its configuration hash.')
            camera = self.config['vln_camera']
            root = Path(self.config['asset_roots']['vln']).resolve()
            asset = inside(root, root/row['scene']/(row['scene']+'.glb'))
        if not asset.is_file():
            raise ValueError('Scene asset does not exist: '+str(asset))
        if (camera['width'], camera['height']) != (initial['width'], initial['height']):
            raise ValueError('Camera resolution differs from the archived observation')
        return dict(camera), root, str(asset.relative_to(root))

    def image(self, key, index):
        images = self.episode(key)['images']
        if not 0 <= index < len(images):
            raise ValueError('Unknown observation image')
        image = images[index]
        if 'path' in image:
            data = image['path'].read_bytes()
        else:
            data = base64.b64decode(image['data'], validate=True)
        return data, image['mime']
