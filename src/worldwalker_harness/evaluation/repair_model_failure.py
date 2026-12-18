"""Recompute scores for truncated responses in a separate resumable archive."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

from worldwalker_harness.evaluation.model_failure import length_evidence, context_evidence, zero_result
from worldwalker_harness.evaluation.workspace import archive, inventory, verified_result


def repair(source, destination):
    source, destination = Path(source).resolve(strict=True), Path(destination).resolve()
    if destination == source or destination.is_relative_to(source) or source.is_relative_to(destination):
        raise ValueError('source and repaired archive must be separate')
    if destination.exists():
        raise FileExistsError(destination)
    original = verified_result(source)
    if (original.get('state') != 'failed' or original.get('reason') not in ('agent_length', 'agent_error', 'agent_context_length')
            or original.get('agent_returncode') not in (0, 1)):
        raise ValueError('only an evidenced model failure with agent returncode 0 or 1 can be repaired')
    before = inventory(source)
    report = json.loads((source/'workspace/.runtime/agent-result.json').read_text())
    reader = length_evidence if original['reason'] == 'agent_length' or report.get('lastStopReason') == 'length' else context_evidence
    if original.get('agent_returncode') == 1 and reader is not length_evidence:
        raise ValueError('nonzero agent exit requires a final model length response')
    evidence = reader(source/'workspace', source/'session.jsonl')
    result = zero_result(original, evidence)
    result.update(original_state=original['state'], original_reason=original['reason'],
                  scoring_source_archive=str(source))
    with tempfile.TemporaryDirectory(prefix='nav-score-repair-') as tmp:
        payload = Path(tmp)/'payload'
        shutil.copytree(source, payload, symlinks=True)
        originals = payload/'scoring-source'
        if originals.exists():
            raise ValueError('archive already has a scoring-source directory')
        originals.mkdir()
        for name in ('result.json', 'archive-manifest.json', '_SUCCESS.json'):
            (payload/name).rename(originals/name)
        evaluator = payload/'controller/evaluator.json'
        if evaluator.exists():
            evaluator.rename(originals/'evaluator.json')
        evaluator.parent.mkdir(exist_ok=True)
        evaluator.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
        (payload/'score-adjudication.json').write_text(json.dumps(dict(
            version=1, disposition=result['score_disposition'], source=str(source),
            source_files=before, evidence=evidence,
            missing_metrics=sorted({'distance_to_goal'}-result['metrics'].keys())),
            ensure_ascii=False, indent=2)+'\n')
        if inventory(source) != before:
            raise ValueError('source changed during repair')
        archive(payload, destination, result)
    repaired = verified_result(destination)
    if inventory(source) != before:
        raise ValueError('source changed after repair')
    return repaired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = repair(args.source, args.output)
    print(json.dumps(dict(archive=str(args.output), logical_id=result['logical_id'],
                         reason=result['reason'], metrics=result['metrics']), ensure_ascii=False))


if __name__ == '__main__':
    main()
