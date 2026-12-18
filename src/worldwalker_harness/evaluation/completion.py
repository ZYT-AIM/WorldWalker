import hashlib
import json
from pathlib import Path

from worldwalker_harness.evaluation.camera_metadata import matches_row
from worldwalker_harness.evaluation.model_failure import scored_result
from worldwalker_harness.evaluation.recovery import episode_directory


def session_metadata(result, path):
    if result.get('thinking_level') is not None:
        return ([(result['model'], result['model_provider'])], [result['thinking_level']])
    models, levels = [], []
    with (path / 'session.jsonl').open() as stream:
        remaining = 65536
        while remaining > 0 and not (models and levels):
            line = stream.readline(remaining + 1)
            if not line or len(line) > remaining:
                break
            remaining -= len(line)
            entry = json.loads(line)
            if entry.get('type') == 'model_change':
                models.append((entry.get('modelId'), entry.get('provider')))
            elif entry.get('type') == 'thinking_level_change':
                levels.append(entry.get('thinkingLevel'))
    return models, levels


def load_completed(root, rows):
    from worldwalker_harness.simulators.objectnav.camera import default_profile
    found = {}
    for row in rows:
        for path in sorted(episode_directory(root, row).glob('attempt-*'), reverse=True):
            try:
                marker = json.loads((path / '_SUCCESS.json').read_text())
                manifest = json.loads((path / 'archive-manifest.json').read_text())
                result = json.loads((path / 'result.json').read_text())
                if (marker.get('archive_complete') is not True or marker.get('files') != len(manifest)
                        or marker.get('navigation_success') != result.get('navigation_success')
                        or not matches_row(result, row, camera_profile=default_profile()) or not scored_result(result)):
                    continue
                for name in ('controller/runtime-config.json', 'workspace/.runtime/agent-result.json',
                             'workspace/.runtime/tool-registration.json'):
                    if name not in manifest:
                        if name.endswith('tool-registration.json') and result.get('isolation') != 'workspace-public-https-v3':
                            continue
                        raise ValueError('completion missing metadata receipt: ' + name)
                    data = (path / name).read_bytes()
                    if {'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)} != manifest[name]:
                        raise ValueError('completion metadata hash mismatch: ' + name)
                evidence = result.get('model_failure_evidence')
                if evidence and (evidence.get('session_sha256') != manifest['session.jsonl']['sha256']
                                 or evidence.get('agent_report_sha256') != manifest['workspace/.runtime/agent-result.json']['sha256']):
                    raise ValueError('completion model failure evidence mismatch')
                result['archive'] = str(path)
                result['_completion_session_metadata'] = session_metadata(result, path)
                found[row['logical_id']] = result
                break
            except (OSError, ValueError, KeyError, TypeError) as exc:
                print('VLN_COMPLETION_REJECTED ' + json.dumps(dict(path=str(path), error=str(exc))), flush=True)
    return found
