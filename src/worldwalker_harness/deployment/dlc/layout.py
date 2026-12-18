import json
import os
from pathlib import Path
from urllib.parse import urlsplit
from worldwalker_harness.deployment.dlc.checkpoints import TEST_MODELS, ENV_PATH, ENV_MODEL, ENV_BASE


LEAN_MODELS = {
    'qwen36-35b': dict(tp_size=2, dp_size=8,
                       launcher='sglang/start-qwen3.6-35b-a3b.sh'),
    'qwen35-122b': dict(tp_size=8, dp_size=2, mem_fraction_static=0.6,
                       launcher='sglang/start-qwen3.5-122b-a10b.sh'),
}


def is_gateway(profile):
    return profile.startswith(('remote-models/', 'remote-api/'))


def evaluation_gpus(layout, profile):
    return 0 if layout == 'lean' and is_gateway(profile) else 16


def default_evaluation_layout(profile, datasets='r2r,rxr'):
    return ('lean' if (TEST_MODELS.get(profile, profile) in LEAN_MODELS or is_gateway(profile))
            and datasets in ('r2r', 'rxr', 'r2r,rxr', 'r2r,rxr,objectnav') else 'full')


def layout_name(layout=None):
    layout = os.environ.get('VLN_SERVICE_LAYOUT', 'full') if layout is None else layout
    if layout not in ('full', 'lean'):
        raise ValueError('service layout must be full or lean')
    return layout


def validate_layout(layout, profile, controller_url=None):
    layout = layout_name(layout)
    if layout == 'lean':
        if is_gateway(profile):
            from worldwalker_harness.evaluation.agent_models import model_choice
            model_choice(profile)
        elif TEST_MODELS.get(profile, profile) not in LEAN_MODELS:
            raise ValueError('lean layout supports registered gateways and local Qwen models only')
        target = urlsplit(controller_url or '')
        if (target.scheme not in ('http', 'https') or not target.hostname
                or target.path.rstrip('/') != '/v1' or target.query or target.fragment
                or target.username or target.password):
            raise ValueError('lean layout requires an explicit controller model URL ending in /v1')
    elif controller_url:
        raise ValueError('an external controller model is only supported by the lean layout')
    return layout


def model_config(repo, profile, layout=None, *, env=None):
    env = os.environ if env is None else env
    layout = layout_name(layout)
    profiles = json.loads((repo / 'serving/model-profiles.json').read_text())
    if profile not in profiles:
        raise ValueError('unknown agent model profile: ' + profile)
    config = profiles[profile]
    if layout == 'lean':
        if TEST_MODELS.get(profile, profile) not in LEAN_MODELS:
            raise ValueError('lean layout supports qwen36-35b and qwen35-122b only')
        config.update(LEAN_MODELS[TEST_MODELS.get(profile, profile)])
    if config.get('model_path') and not Path(config['model_path']).is_absolute():
        root = Path(env.get('WORLDWALKER_MODEL_ROOT', str(repo.parent.parent / 'models')))
        config['model_path'] = str((root / config['model_path']).resolve())
    if config.get('checkpoint_model'):
        base = profiles[TEST_MODELS[profile]]
        if env.get(ENV_BASE) != base['model_id'] or not env.get(ENV_MODEL):
            raise ValueError('test model requires its own checkpoint binding')
        config['model_path'] = env.get(ENV_PATH, '')
        config['model_id'] = env[ENV_MODEL]
    return config


def secondary_model_config(repo, profile, layout=None, *, env=None):
    if profile != 'qwen36-35b-test' or layout_name(layout) != 'full':
        raise ValueError('secondary model requires qwen36-35b-test in the full layout')
    config = model_config(repo, profile, 'full', env=env)
    reference = model_config(repo, 'qwen35-122b', 'full')
    for key in ('context_length', 'mem_fraction_static', 'chat_template'):
        config[key] = reference[key]
    config.update(tp_size=2, dp_size=1, cuda_visible_devices='8,9',
                  launcher='sglang/start-qwen3.6-35b-a3b.sh')
    return config
