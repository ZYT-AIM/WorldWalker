import hashlib
import json
import re
from pathlib import Path

REASON = 'model_output_length'
DISPOSITION = 'model_output_failure_zero'
CONTEXT_REASON = 'model_context_length'
CONTEXT_DISPOSITION = 'model_context_failure_zero'
CONTEXT_ERROR = re.compile(r"Requested token count exceeds the model's maximum context length of (\d+) tokens\. You requested a total of (\d+) tokens: (\d+) tokens from the input messages and (\d+) tokens for the completion")


def length_evidence(workspace, session):
    workspace, session = Path(workspace), Path(session)
    report_file = workspace / '.runtime/agent-result.json'
    report_bytes = report_file.read_bytes()
    report = json.loads(report_bytes)
    if report.get('termination') not in ('length', 'error') or report.get('lastStopReason') != 'length':
        raise ValueError('agent did not report a model length termination')
    last = None
    digest = hashlib.sha256()
    with session.open('rb') as stream:
        for line in stream:
            digest.update(line)
            if not line.strip():
                continue
            event = json.loads(line)
            message = event.get('message', {})
            if message.get('role') == 'assistant':
                last = message
    if not last or last.get('stopReason') != 'length' or last.get('errorMessage'):
        raise ValueError('missing final assistant length response')
    output = (last.get('usage') or {}).get('output')
    content = last.get('content') or []
    if (type(output) is not int or output <= 0 or not any(
            isinstance(part, dict) and (part.get('text') or part.get('thinking')) for part in content)):
        raise ValueError('length response has no model output evidence')
    return dict(stop_reason='length', output_tokens=output,
                session_sha256=digest.hexdigest(),
                agent_report_sha256=hashlib.sha256(report_bytes).hexdigest())


def context_evidence(workspace, session):
    report_bytes = (Path(workspace)/'.runtime/agent-result.json').read_bytes()
    report = json.loads(report_bytes)
    if report.get('termination') not in ('error', 'context_length'):
        raise ValueError('agent did not terminate on context overflow')
    data = Path(session).read_bytes()
    messages = [e.get('message', {}) for line in data.splitlines() if line.strip()
                for e in [json.loads(line)] if e.get('message', {}).get('role') == 'assistant']
    if not messages or messages[-1].get('stopReason') != 'error':
        raise ValueError('missing final assistant context error')
    match = CONTEXT_ERROR.search(messages[-1].get('errorMessage', ''))
    if not match:
        raise ValueError('error is not explicit context overflow')
    limit, total, input_tokens, reserved = map(int, match.groups())
    evidence = dict(stop_reason='context_length', context_window=limit, total_tokens=total,
                    input_tokens=input_tokens, reserved_output_tokens=reserved,
                    session_sha256=hashlib.sha256(data).hexdigest(),
                    agent_report_sha256=hashlib.sha256(report_bytes).hexdigest())
    if not valid_evidence(CONTEXT_REASON, evidence):
        raise ValueError('invalid context overflow counts')
    return evidence


def valid_evidence(reason, evidence):
    try:
        if any(len(evidence[key]) != 64 for key in ('session_sha256', 'agent_report_sha256')):
            return False
        if reason == REASON:
            return evidence['stop_reason'] == 'length' and type(evidence['output_tokens']) is int and evidence['output_tokens'] > 0
        if reason == CONTEXT_REASON:
            keys = ('context_window', 'total_tokens', 'input_tokens', 'reserved_output_tokens')
            return (evidence['stop_reason'] == 'context_length'
                    and all(type(evidence[key]) is int and evidence[key] >= 0 for key in keys)
                    and evidence['context_window'] > 0
                    and evidence['input_tokens'] + evidence['reserved_output_tokens'] == evidence['total_tokens']
                    and evidence['total_tokens'] > evidence['context_window'])
    except (KeyError, TypeError):
        pass
    return False


def zero_result(result, evidence):
    updated = dict(result)
    metrics = dict(result.get('metrics') or {})
    metrics.update(success=0.0, spl=0.0)
    context = evidence.get('stop_reason') == 'context_length'
    updated.update(state='finished', reason=CONTEXT_REASON if context else REASON, explicit_stop=False,
                   navigation_success=False, metrics=metrics,
                   score_disposition=CONTEXT_DISPOSITION if context else DISPOSITION, model_failure_evidence=evidence)
    return updated


def scored_result(result):
    from worldwalker_harness.evaluation.navigation_metrics import finite_result
    if result.get('state') != 'finished' or not finite_result(result):
        return False
    if result.get('reason') == 'stop':
        return True
    return (result.get('reason') in (REASON, CONTEXT_REASON) and result.get('score_disposition') == (CONTEXT_DISPOSITION if result.get('reason') == CONTEXT_REASON else DISPOSITION)
            and result.get('explicit_stop') is False and result.get('navigation_success') is False
            and result.get('metrics', {}).get('success') == 0
            and result.get('metrics', {}).get('spl') == 0
            and bool(result.get('model_failure_evidence')))


def validate_archive(result, directory):
    if result.get('reason') not in (REASON, CONTEXT_REASON):
        return
    directory = Path(directory)
    reader = context_evidence if result.get('reason') == CONTEXT_REASON else length_evidence
    evidence = reader(directory/'workspace', directory/'session.jsonl')
    if not scored_result(result) or evidence != result.get('model_failure_evidence'):
        raise ValueError('model failure zero score has invalid evidence')
