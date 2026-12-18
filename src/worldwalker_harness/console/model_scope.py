
import json
import os
from pathlib import Path
import re

from worldwalker_harness.paths import CONFIGS


def navigation_model_patterns(env=None):
    env = os.environ if env is None else env
    inline, file = env.get('VLN_CUSTOM_MODELS'), env.get('VLN_CUSTOM_MODELS_FILE')
    if inline and file:
        raise ValueError('Set only one of VLN_CUSTOM_MODELS and VLN_CUSTOM_MODELS_FILE')
    if file and not Path(file).is_absolute():
        raise ValueError('VLN_CUSTOM_MODELS_FILE must be an absolute path')
    models = json.loads(inline or Path(file).read_text()) if inline or file else []
    if not isinstance(models, list):
        raise ValueError('Custom models must be a JSON array')
    ids = [model.get('id') if isinstance(model, dict) else None for model in models]
    if env.get('VLN_TEST_MODEL_ID'):
        ids.append(env['VLN_TEST_MODEL_ID'])
    if any(not isinstance(model, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', model)
           for model in ids):
        raise ValueError('Custom model id must contain only letters, numbers, dot, dash or underscore')
    preferred = [f'sglang-local/{model}:medium' for model in dict.fromkeys(ids)]
    settings = json.loads((CONFIGS / 'pi/WorldWalker/settings.json').read_text())
    return list(dict.fromkeys(preferred + settings['enabledModels']))
