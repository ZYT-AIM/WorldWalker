from collections import Counter
import json
from pathlib import Path

from .config import CONTROLLER_CONFIG, LEGACY_ISOLATION, STRICT_ISOLATION
from .model_failure import scored_result
from .navigation_metrics import finite_result


def report(rows, results):
    datasets = {}
    groups = sorted({r.get("category", r["dataset"]) for r in rows})
    for dataset in groups:
        selected = [
            results.get(r["logical_id"], {"reason": "pending"})
            for r in rows
            if r.get("category", r["dataset"]) == dataset
        ]
        valid = [r for r in selected if scored_result(r)]
        budget_exhausted = sum((r.get("reason") == "timeout" for r in selected))
        invalid_episodes = sum(
            (
                r.get("reason") in ("invalid_geometry", "invalid_metrics")
                or (r.get("reason") == "stop" and (not finite_result(r)))
                for r in selected
            )
        )
        complete = len(valid) == len(selected)
        successes = sum(bool(r.get("navigation_success")) for r in valid)
        pending = sum(r.get("reason") == "pending" for r in selected)
        datasets[dataset] = dict(
            episodes=len(selected),
            completed=len(valid),
            incomplete=len(selected) - len(valid),
            time_budget_exhausted=budget_exhausted,
            invalid_episodes=invalid_episodes,
            infrastructure_failures=len(selected)
            - len(valid)
            - budget_exhausted
            - invalid_episodes
            - pending,
            pending=pending,
            score_final=complete,
            model_output_failures=sum(
                (
                    r.get("score_disposition")
                    in ("model_output_failure_zero", "model_context_failure_zero")
                    for r in valid
                )
            ),
            successes=successes,
            success_rate=successes / len(selected) if complete else None,
            reasons=dict(Counter((r.get("reason") for r in selected))),
        )
        if not complete:
            continue
        turn_key = "agent_turns"
        turns = [r.get(turn_key) for r in valid]
        missing_turns = sum((type(value) is not int or value < 1 for value in turns))
        datasets[dataset].update(
            turns_metric=turn_key,
            turns_missing=missing_turns,
            average_turns=sum(turns) / len(turns) if turns and (not missing_turns) else None,
            action_budget_exhausted=sum(
                (r.get("policy_termination") == "action_limit" for r in valid)
            ),
        )
        metric_names = {key for r in valid for key in r.get("metrics", {})}
        datasets[dataset]["completed_metrics_mean"] = {}
        for key in sorted(metric_names):
            values = [
                r["metrics"][key]
                for r in valid
                if isinstance(r.get("metrics", {}).get(key), (float, int))
            ]
            if len(values) == len(selected):
                datasets[dataset]["completed_metrics_mean"][key] = dict(
                    mean=sum(values) / len(values), n=len(values)
                )
    return datasets


def validate_reuse_result(result, current, *, session_metadata=None):
    from worldwalker_harness.evaluation.agent_models import DEFAULT_AGENT_PROFILE, model_choice

    spec = model_choice(current["settings"].get("agent_profile") or DEFAULT_AGENT_PROFILE)
    if (result.get("model"), result.get("model_provider")) != (spec["model_id"], spec["provider"]):
        raise ValueError("archived agent model/provider mismatch")
    if spec.get("checkpoint_model"):
        expected = current["settings"].get("checkpoint") or {}
        if result.get("checkpoint") != {k: expected.get(k) for k in ("path", "fingerprint")}:
            raise ValueError("archived checkpoint identity mismatch")
    if result.get("controller_model") != "Qwen3.6-35B":
        raise ValueError("archived controller model mismatch")
    if result.get("render_mode") != (current["settings"].get("render_mode") or "batch"):
        raise ValueError("archived render mode mismatch")
    if result.get("tool_setting", "standard") != (
        current["settings"].get("tool_setting") or "standard"
    ):
        raise ValueError("archived tool setting mismatch")
    archived_isolation = result.get("isolation", LEGACY_ISOLATION)
    if archived_isolation == "private-user-mount-pid-namespaces-readonly-host":
        archived_isolation = LEGACY_ISOLATION
    if archived_isolation != (current["settings"].get("isolation") or LEGACY_ISOLATION):
        raise ValueError("archived isolation protocol mismatch")
    if archived_isolation == STRICT_ISOLATION:
        registration = json.loads(
            (Path(result["archive"]) / "workspace/.runtime/tool-registration.json").read_text()
        )
        if registration.get("isolation") != STRICT_ISOLATION:
            raise ValueError("archived agent isolation receipt mismatch")
    metrics = result.get("metrics", {})
    if (
        metrics.get("success") not in (0, 1)
        or not isinstance(metrics.get("spl"), (int, float))
        or (not 0 <= metrics["spl"] <= 1)
        or (bool(metrics["success"]) != bool(result.get("navigation_success")))
        or (not metrics["success"] and metrics["spl"] != 0)
    ):
        raise ValueError("archived success/SPL invalid or missing")
    path = Path(result["archive"])
    controller = json.loads((path / "controller/runtime-config.json").read_text())
    if (
        any((controller["config"].get(k) != v for k, v in CONTROLLER_CONFIG.items()))
        or controller["model_endpoint"][1] != "Qwen3.6-35B"
    ):
        raise ValueError("archived controller configuration mismatch")
    models, levels = session_metadata or ([], [])
    if session_metadata is None:
        with (path / "session.jsonl").open() as session:
            for line in session:
                if '"model_change"' not in line and '"thinking_level_change"' not in line:
                    continue
                entry = json.loads(line)
                if entry.get("type") == "model_change":
                    models.append((entry.get("modelId"), entry.get("provider")))
                elif entry.get("type") == "thinking_level_change":
                    levels.append(entry.get("thinkingLevel"))
    if not models or any((m != (spec["model_id"], spec["provider"]) for m in models)):
        raise ValueError("archived session model mismatch")
    if not levels or any(
        (level != (current["settings"].get("thinking_level") or "medium") for level in levels)
    ):
        raise ValueError("archived thinking level mismatch")
