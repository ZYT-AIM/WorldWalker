import hashlib
import json
import math
import os
import re
from pathlib import Path

from worldwalker_harness.paths import REPO

TEST_MODELS = {'qwen36-35b-test': 'qwen36-35b', 'qwen35-122b-test': 'qwen35-122b'}
ENV_PATH = 'VLN_TEST_CHECKPOINT'
ENV_ID = 'VLN_TEST_CHECKPOINT_ID'
ENV_MODEL = 'VLN_TEST_MODEL_ID'
ENV_BASE = 'VLN_TEST_MODEL_BASE'
ENV_DATASET = 'VLN_TEST_TRAINING_DATASET'
CHECKPOINT_ENV = (ENV_PATH, ENV_ID, ENV_MODEL, ENV_BASE, ENV_DATASET)


def checkpoint_name(profile, root, dataset=None):
    size = {'qwen36-35b-test': '35B-A3B', 'qwen35-122b-test': '122B-A10B'}[profile]
    step = re.fullmatch(r'checkpoint-(\d+)', root.name)
    if not step and root.name == 'huggingface' and root.parent.name == 'model' and root.parent.parent.name == 'actor':
        step = re.fullmatch(r'global_step_(\d+)', root.parents[2].name)
    if not step:
        aliases = REPO / 'configs/checkpoint-aliases.json'
        alias = json.loads(aliases.read_text()).get(root.name) if aliases.exists() else None
        if alias and alias['profile'] == profile and (Path(os.environ.get('WORLDWALKER_MODEL_ROOT', str(REPO.parent.parent / 'models'))) / alias['path']).resolve() == root.resolve():
            return dict(dataset=dataset or alias['dataset'], step=None, model_id=root.name)
        raise ValueError('checkpoint directory must be checkpoint-<step>, global_step_<step>/actor/model/huggingface or a registered named export')
    if dataset is None:
        for parent in root.parents:
            match = re.fullmatch(r'Qwen[\d.]+-' + re.escape(size) + r'-(.+)-\d+k', parent.name)
            if match:
                dataset = match[1]
                break
    if not dataset or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', dataset):
        raise ValueError('provide --training-dataset (letters, numbers, dot, dash or underscore)')
    return dict(dataset=dataset, step=int(step[1]), model_id=f'{size}-{dataset}-S{int(step[1])}')


def checkpoint_receipt(profile, path, dataset=None):
    if profile not in TEST_MODELS:
        raise ValueError('--checkpoint requires a registered self-trained Qwen test model')
    root = Path(path).resolve(strict=True)
    if not root.is_dir():
        raise ValueError('checkpoint must be a local or shared model directory')
    naming = checkpoint_name(profile, root, dataset)
    registry = json.loads((REPO/'serving/model-profiles.json').read_text())
    model_root = Path(os.environ.get('WORLDWALKER_MODEL_ROOT', str(REPO.parent.parent / 'models')))
    base = json.loads((model_root / registry[TEST_MODELS[profile]]['model_path'] / 'config.json').read_text())
    actual = json.loads((root/'config.json').read_text())
    if actual.get('architectures') != base.get('architectures'):
        raise ValueError('checkpoint architecture differs from the selected test model')
    for section, keys in [('text_config', ('hidden_size', 'num_hidden_layers', 'num_experts',
                                         'num_attention_heads', 'num_key_value_heads')),
                          ('vision_config', ('hidden_size', 'depth', 'out_hidden_size'))]:
        for key in keys:
            if actual.get(section, {}).get(key) != base.get(section, {}).get(key):
                raise ValueError('checkpoint model size differs: '+section+'.'+key)
    files = {}
    metadata = ('config.json', 'tokenizer_config.json', 'tokenizer.json',
                'preprocessor_config.json', 'processor_config.json', 'chat_template.jinja',
                'model.safetensors.index.json')
    if naming['step'] is None:
        generation = json.loads((root/'generation_config.json').read_text())
        if not generation.get('eos_token_id'):
            raise ValueError('named export is missing valid generation EOS settings')
        metadata += ('generation_config.json',)
    if not (root/'preprocessor_config.json').exists():
        processor = json.loads((root/'processor_config.json').read_text())
        if not processor.get('processor_class') or not processor.get('image_processor', {}).get('image_processor_type'):
            raise ValueError('checkpoint is missing its image processor configuration')
        metadata = tuple(name for name in metadata if name != 'preprocessor_config.json')
    for name in metadata:
        data = (root/name).read_bytes()
        if not data:
            raise ValueError('empty checkpoint file: '+name)
        files[name] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    index = json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
    if not index:
        raise ValueError('checkpoint has no indexed weights')
    tensors = {}
    dtype_bytes = {'BF16': 2, 'F16': 2, 'F32': 4, 'F64': 8, 'I64': 8,
                   'I32': 4, 'I16': 2, 'I8': 1, 'U8': 1, 'BOOL': 1}
    for name in sorted(set(index.values())):
        file = root/name
        if not file.resolve().is_relative_to(root):
            raise ValueError('weight shard escapes checkpoint directory')
        before = file.stat()
        with file.open('rb') as stream:
            size = int.from_bytes(stream.read(8), 'little')
            if not 0 < size < min(before.st_size, 100_000_000):
                raise ValueError('invalid safetensors header: '+name)
            header = stream.read(size)
        fields = json.loads(header)
        spans = []
        for tensor, item in fields.items():
            if tensor == '__metadata__':
                continue
            start, end = item['data_offsets']
            if (tensor in tensors or item['dtype'] not in dtype_bytes or start < 0
                    or end-start != math.prod(item['shape'])*dtype_bytes[item['dtype']]):
                raise ValueError('invalid tensor layout: '+tensor)
            tensors[tensor] = name
            if end > start:
                spans.append((start, end))
        cursor = 0
        for start, end in sorted(spans):
            if start != cursor:
                raise ValueError('noncontiguous tensor data: '+name)
            cursor = end
        if cursor+size+8 != before.st_size or (file.stat().st_size, file.stat().st_mtime_ns) != (before.st_size, before.st_mtime_ns):
            raise ValueError('truncated or changing weight shard: '+name)
        files[name] = dict(bytes=before.st_size, mtime_ns=before.st_mtime_ns,
                          header_sha256=hashlib.sha256(header).hexdigest())
    if tensors != index:
        raise ValueError('weight index and shard headers disagree')
    fingerprint = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return dict(path=str(root), family=TEST_MODELS[profile], fingerprint=fingerprint,
                tensors=len(tensors), files=files, **naming)


def same_checkpoint(saved, current):
    if saved == current:
        return True
    if not saved.get('files') or not current.get('files'):
        return False
    def content(receipt):
        return dict(**{k: v for k, v in receipt.items() if k not in ('files', 'fingerprint')},
                    files={name: {k: v for k, v in fields.items() if k != 'mtime_ns'}
                           for name, fields in receipt['files'].items()})
    return content(saved) == content(current)


def bind_checkpoint(profile, receipt, *, verify=False):
    if profile not in TEST_MODELS:
        if receipt:
            raise ValueError('--checkpoint is only supported by the test model names')
        for key in CHECKPOINT_ENV:
            os.environ.pop(key, None)
        return
    os.environ.update(checkpoint_environment(profile, receipt, verify=verify))


def checkpoint_environment(profile, receipt, *, verify=False):
    if profile not in TEST_MODELS:
        raise ValueError('checkpoint environment requires a registered test model')
    if (not isinstance(receipt, dict) or receipt.get('family') != TEST_MODELS[profile]
            or not receipt.get('path') or not receipt.get('fingerprint')):
        raise ValueError('test model requires --checkpoint with a complete HF export')
    naming = checkpoint_name(profile, Path(receipt['path']), receipt.get('dataset'))
    if any(receipt.get(k) != v for k, v in naming.items()):
        raise ValueError('checkpoint model name does not match dataset and step')
    if verify and not same_checkpoint(receipt, checkpoint_receipt(profile, receipt['path'], receipt['dataset'])):
        raise ValueError('checkpoint changed since the evaluation plan was prepared')
    base = {'qwen36-35b-test': 'qwen3.6-35b-a3b',
            'qwen35-122b-test': 'qwen3.5-122b-a10b'}[profile]
    return {ENV_PATH: receipt['path'], ENV_ID: receipt['fingerprint'],
            ENV_MODEL: receipt['model_id'], ENV_DATASET: receipt['dataset'], ENV_BASE: base}


def checkpoint_identity(spec):
    if not spec.get('checkpoint_model'):
        return None
    if not spec.get('model_path') or not os.environ.get(ENV_ID):
        raise ValueError('test model requires an explicitly bound checkpoint')
    return dict(path=spec['model_path'], fingerprint=os.environ[ENV_ID])
