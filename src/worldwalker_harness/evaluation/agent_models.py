import json
from pathlib import Path
from worldwalker_harness.paths import REPO
from worldwalker_harness.deployment.dlc.layout import model_config

DEFAULT_AGENT_PROFILE = 'qwen36-35b'


def model_choice(profile=DEFAULT_AGENT_PROFILE, layout=None):
    if profile.startswith(('remote-models/', 'remote-api/')):
        import re
        provider, model_id = profile.split('/', 1)
        source = (REPO / 'configs/pi/project-models.ts').read_text()
        gateway = source.split('pi.registerProvider("remote-models"', 1)[0]
        if provider == 'remote-api':
            gateway = source.split('models: gateway.models.filter', 1)[1].split('includes(model.id)', 1)[0]
            registered = re.findall('"([^"]+)"', gateway)
        else:
            registered = re.findall('id: "([^"]+)"', gateway)
        if model_id not in registered:
            raise ValueError('gateway model is not registered in project-models.ts: ' + model_id)
        return dict(provider=provider, model_id=model_id, gateway=True)
    return dict(model_config(REPO, profile, layout), provider='sglang-local')

def validate_agent_config(config):
    profile = config.get('agent_profile', DEFAULT_AGENT_PROFILE)
    spec = model_choice(profile)
    if spec.get('gateway'):
        if any((config.get(k) for k in ('agent_server_job_id', 'agent_server_status_file'))):
            raise ValueError('gateway models use the existing project provider configuration')
        return
    if not any(config.get(k) for k in ('server_job_id', 'agent_server_job_id', 'agent_server_status_file', 'agent_acceptance_file')):
        return
    if config.get('server_job_id') and config.get('agent_server_job_id') != config['server_job_id']:
        raise ValueError('agent model and renderer must belong to the same job')
    if not config.get('agent_server_job_id'):
        raise ValueError('selected model requires its own agent_server_job_id')
    if not config.get('agent_server_status_file') or not config.get('agent_acceptance_file'):
        raise ValueError('selected model requires status and acceptance receipt files')

def validate_acceptance(config):
    spec = model_choice(config['agent_profile'])
    binding = config['agent_server_binding']
    receipt = json.loads(Path(config['agent_acceptance_file']).read_text())
    if spec.get('checkpoint_model'):
        from worldwalker_harness.deployment.dlc.checkpoints import checkpoint_identity
        if receipt.get('checkpoint') != checkpoint_identity(spec):
            raise ValueError('checkpoint acceptance identity mismatch')
    urls = {f"http://{host}:{spec['port']}" for host in binding['hosts']}
    if not (receipt.get('passed') is True and receipt.get('hostname') == binding['pod_id'] and (receipt.get('model_id') == spec['model_id']) and (receipt.get('url', '').rstrip('/') in urls) and all((receipt.get(key) is True for key in ('text', 'image', 'tools'))) and (max(receipt.get('cached_tokens', [0])) > 0)):
        raise ValueError('selected model requires matching real inference/cache acceptance')
    if spec.get('dp_size', 1) > 1 or spec.get('required_layout') == 'lean':
        caches = receipt.get('cached_tokens_by_rank', {})
        if not (receipt.get('tp_size') == spec['tp_size'] and receipt.get('dp_size') == spec['dp_size'] and (receipt.get('rank_coverage') == list(range(spec['dp_size']))) and (receipt.get('tool_image') is True) and isinstance(caches, dict) and all((max(caches.get(str(rank), [0])[1:] or [0]) > 0 for rank in range(spec['dp_size'])))):
            raise ValueError('selected model requires image/tool/cache acceptance on every DP rank')

def validate_thinking_level(profile, level):
    import os
    import subprocess
    spec = model_choice(profile)
    result = subprocess.run([os.environ.get('VLN_NODE', 'node'), str(Path(__file__).with_name('validate_thinking.mjs')), spec['provider'], spec['model_id'], level], capture_output=True, text=True, timeout=300)
    if result.returncode:
        detail = next((line.removeprefix('Error: ') for line in result.stderr.splitlines() if line.startswith('Error: ')), 'could not validate the registered thinking level')
        raise ValueError(detail)
    receipt = json.loads(result.stdout)
    if receipt.get('thinking_level') != level:
        raise ValueError('thinking validation changed the explicit request')
    return receipt
