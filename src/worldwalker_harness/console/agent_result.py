"""Score an interactive agent's final pose on a copy of the STOP score state."""
from copy import copy
import math
import os
from uuid import UUID

from worldwalker_harness.simulators.metrics import navigation_success


def stop_scores(env):
    # SharedSimEnv forwards properties, so copy its underlying Habitat Env/task.
    host = getattr(env, "_env", env)
    metrics = host.get_metrics()
    if not math.isfinite(float(metrics.get("distance_to_goal", float("nan")))):
        return metrics
    if hasattr(host, "task"):
        task = copy(host.task)
        task.measurements = copy(host.task.measurements)
        task.measurements.measures = dict(host.task.measurements.measures)
        task.is_stop_called = True
        # The official Success/SPL implementations read current distance and
        # accumulated path length. Only their copies receive the STOP update;
        # no action, reset, path counter or live measurement is changed.
        for name in ("success", "spl"):
            measure = copy(task.measurements.measures[name])
            task.measurements.measures[name] = measure
            measure.update_metric(episode=host.current_episode, task=task)
            metrics[name] = measure.get_metric()
        return metrics
    if hasattr(host, "_stopped"):
        stopped = copy(host)
        stopped._stopped = True
        return stopped.get_metrics()
    raise ValueError("当前数据集不支持保留现场的 STOP 评分")


def identity(session):
    return tuple(session.STATE[key] for key in
                 ("backend", "scene", "episode_id", "episode_generation"))


def queue_result(session, query, *, agent_control):
    if not agent_control or os.environ.get("VLN_BATCH_TOKEN"):
        return "agent_result 仅用于网页 pi-agent"
    try:
        run_id = str(UUID(query["run_id"][0]))
        bound = (query["backend"][0], query["scene"][0],
                 query["episode_id"][0], int(query["episode_generation"][0]))
    except (KeyError, IndexError, ValueError):
        return "bad agent_result"
    with session.LOCK:
        if run_id in session.AGENT_RESULT_IDS:
            return "ok"
        if bound != identity(session):
            return "agent_result 回合已切换或重置"
        if len(session.CMD["agent_results"]) >= 16:
            return "agent_result 队列已满"
        session.AGENT_RESULT_IDS.append(run_id)
        session.CMD["agent_results"].append((run_id, bound))
    return "ok"


def publish_results(session, env):
    # This runs on the sole simulator thread, never on an HTTP/PTY thread.
    with session.LOCK:
        pending = session.CMD["agent_results"][:]
        session.CMD["agent_results"].clear()
    for run_id, bound in pending:
        if bound != identity(session) or any(session.CMD[key] for key in ("switch", "reset")):
            continue
        try:
            metrics = stop_scores(env)
            distance = float(metrics.get("distance_to_goal", float("nan")))
            if not math.isfinite(distance):
                text = "pi-agent 最终判定 · 本场景无可评分目标 · 可继续操作"
            else:
                success = "是" if navigation_success(metrics) else "否"
                spl = float(metrics.get("spl", float("nan")))
                text = f"pi-agent 最终判定（按 STOP 评分） · 距目标 {distance:.2f} m · 成功 {success}"
                if math.isfinite(spl):
                    text += f" · SPL {spl:.3f}"
                text += " · 可继续操作"
            session.push_event("done", text=text, agent_run_id=run_id)
        except Exception as exc:
            session.push_event("sys", text=f"pi-agent 最终判定未完成：{exc}")
