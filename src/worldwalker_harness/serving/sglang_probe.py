"""Verify text, image, native tool calls and measured prefix reuse before batch admission."""
import argparse
import base64
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
from worldwalker_harness.paths import REPO
import statistics
import struct
import sys
import threading
import time
from urllib.parse import urlsplit
from urllib.request import Request, ProxyHandler, build_opener
import zlib
from worldwalker_harness.serving.sglang_server import checked_info
from worldwalker_harness.deployment.dlc.layout import model_config

def cached_tokens(response):
    usage = response.get('usage') or {}
    return (usage.get('prompt_tokens_details') or {}).get('cached_tokens', 0)

def red_image():

    def chunk(kind, data):
        return struct.pack('!I', len(data)) + kind + data + struct.pack('!I', zlib.crc32(kind + data))
    raw = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('!2I5B', 128, 128, 8, 2, 0, 0, 0))
    raw += chunk(b'IDAT', zlib.compress((b'\x00' + b'\xff\x00\x00' * 128) * 128)) + chunk(b'IEND', b'')
    return 'data:image/png;base64,' + base64.b64encode(raw).decode()

def probe_qwen(config, call, server_info):
    chunk_size = server_info.get('chunked_prefill_size') or 8192
    prompt = 'Read this reference: ' + 'navigation observation and action. ' * max(2048, chunk_size // 4) + '\nReply OK.'
    common = dict(model=config['model_id'], temperature=0, max_tokens=32, chat_template_kwargs={'enable_thinking': False})
    tool = {'type': 'function', 'function': {'name': 'report_status', 'description': 'Report status', 'parameters': {'type': 'object', 'properties': {'status': {'type': 'string', 'enum': ['ok']}}, 'required': ['status']}}}
    tool_messages = [{'role': 'user', 'content': 'Call report_status with status ok.'}]
    caches = {}
    for rank in range(config.get('dp_size', 1)):
        request = dict(common, data_parallel_rank=rank)
        hits = []
        for repeat in range(3):
            response = call(f'rank-{rank}-prefix-{repeat}', '/v1/chat/completions', dict(request, messages=[{'role': 'user', 'content': prompt}]))
            if not response['choices'][0]['message'].get('content'):
                raise ValueError(f'DP rank {rank}: empty text response')
            if (response.get('usage') or {}).get('prompt_tokens', 0) <= chunk_size:
                raise ValueError('cache-capability probe did not cross a prefill chunk boundary')
            hits.append(cached_tokens(response))
        if max(hits[1:]) <= 0:
            raise ValueError(f'DP rank {rank} did not report prefix-cache hits')
        caches[str(rank)] = hits
        response = call(f'rank-{rank}-vision', '/v1/chat/completions', dict(request, messages=[{'role': 'user', 'content': [{'type': 'text', 'text': 'What is the image color? Reply with one English color word.'}, {'type': 'image_url', 'image_url': {'url': red_image()}}]}]))
        if 'red' not in str(response['choices'][0]['message'].get('content', '')).lower():
            raise ValueError(f'DP rank {rank}: image inference did not identify the red test image')
        response = call(f'rank-{rank}-tool', '/v1/chat/completions', dict(request, max_tokens=128, messages=tool_messages, tools=[tool], tool_choice={'type': 'function', 'function': {'name': 'report_status'}}))
        message = response['choices'][0]['message']
        calls = message.get('tool_calls', [])
        if not calls or calls[0]['function']['name'] != 'report_status' or json.loads(calls[0]['function']['arguments']) != {'status': 'ok'}:
            raise ValueError(f'DP rank {rank}: native tool-call parsing failed')
        result = {'role': 'user', 'content': [{'type': 'text', 'text': '<tool_response>\nStatus ok. Returned observation:\n'}, {'type': 'image_url', 'image_url': {'url': red_image()}}, {'type': 'text', 'text': '\n</tool_response>\nReport the image color in one English word.'}]}
        response = call(f'rank-{rank}-tool-image', '/v1/chat/completions', dict(request, messages=tool_messages + [message, result]))
        if 'red' not in str(response['choices'][0]['message'].get('content', '')).lower():
            raise ValueError(f'DP rank {rank}: multimodal tool-result inference failed')
    return dict(tp_size=config['tp_size'], dp_size=config.get('dp_size', 1), rank_coverage=list(range(config.get('dp_size', 1))), cached_tokens=[hit for hits in caches.values() for hit in hits], cached_tokens_by_rank=caches, text=True, image=True, tools=True, tool_image=True)

def probe(url, config, status_file, output, concurrency=128):
    return _probe(url, config, status_file, output, concurrency)

def _probe(url, config, status_file, output, concurrency):
    output.mkdir(parents=True, exist_ok=False)
    status = json.loads(status_file.read_text())
    age = (datetime.now(timezone.utc) - datetime.fromisoformat(status['updated_at'])).total_seconds()
    if not (status['state'] == 'ready' and status['model_id'] == config['model_id'] and (0 <= age < 120)):
        raise ValueError('fresh matching model supervisor required')
    opener = build_opener(ProxyHandler({}))
    request_timeout = 300 if config.get('direct_policy') else 600

    def call(name, path, payload=None, *, endpoint=None):
        data = None if payload is None else json.dumps(payload).encode()
        request = Request((endpoint or url).rstrip('/') + path, data=data, headers={'Content-Type': 'application/json'})
        with opener.open(request, timeout=request_timeout) as response:
            result = json.load(response)
        (output / (name + '.json')).write_text(json.dumps(result, indent=2) + '\n')
        return result
    receipt = dict(passed=False, model_id=config['model_id'], hostname=status['hostname'], url=url)
    if config.get('checkpoint_model'):
        from worldwalker_harness.deployment.dlc.checkpoints import checkpoint_identity
        receipt['checkpoint'] = checkpoint_identity(config)
        if status.get('checkpoint') != receipt['checkpoint']:
            raise ValueError('checkpoint supervisor identity mismatch')
    try:
        server_info = call('server-info', '/server_info')
        checked_info(server_info, config)
        receipt.update(probe_qwen(config, call, server_info))
        receipt.update(passed=True, checked_at=datetime.now(timezone.utc).isoformat())
    except Exception as exc:
        receipt['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        (output / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return receipt
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', required=True)
    parser.add_argument('--layout', choices=('full', 'lean'))
    parser.add_argument('--url', required=True, help='http://DLC_IP:PORT without /v1')
    parser.add_argument('--status-file', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--concurrency', type=int, default=128, help='native action checkpoint admission concurrency, maximum 256')
    args = parser.parse_args()
    config = model_config(REPO, args.profile, args.layout)
    print(json.dumps(probe(args.url, config, args.status_file, args.output_dir, args.concurrency), indent=2))
