from collections import deque
import threading
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
from uuid import uuid4

import pytest

from worldwalker_harness.console.agent_result import stop_scores, queue_result, publish_results
from worldwalker_harness.simulators.objectnav.env import ObjectNavEnv


@pytest.mark.parametrize('distance,success', [(.2, 1.), (.5, 0.), (.6, 0.)])
def test_objectnav_scores_stop_on_copy_and_keeps_live_episode(distance, success):
    env = ObjectNavEnv.__new__(ObjectNavEnv)
    env.current_episode = NS(record={'success_distance_m': .5,
                                    'scoring': 'official_category_viewpoints'})
    env._initial_distance, env._minimum_distance = 10., distance
    env._stopped = False
    env.step = Mock(side_effect=AssertionError('must not move or stop live episode'))
    with patch('worldwalker_harness.simulators.hsim.env.HabSceneEnv.get_metrics',
               return_value={'path_length_m': 12.}), \
            patch.object(ObjectNavEnv, 'distance', return_value=distance):
        first = stop_scores(env)
        second = stop_scores(env)
        assert first == second
        assert first['success'] == success
        assert first['spl'] == pytest.approx(success * 10 / 12)
        assert env.get_metrics()['success'] == 0
    assert not env._stopped
    env.step.assert_not_called()


def session():
    return NS(LOCK=threading.Lock(), STATE=dict(backend='rxr', scene='house',
              episode_id='4', episode_generation=3), AGENT_RESULT_IDS=deque(maxlen=256),
              CMD=dict(agent_results=[], switch=None, reset=False), push_event=Mock())


def query():
    return {k: [str(v)] for k, v in dict(run_id=uuid4(), backend='rxr', scene='house',
             episode_id='4', episode_generation=3).items()}


def test_result_is_once_only_and_rejects_reset_same_episode(monkeypatch):
    monkeypatch.delenv('VLN_BATCH_TOKEN', raising=False)
    s, q = session(), query()
    assert queue_result(s, q, agent_control=False) != 'ok'
    assert queue_result(s, q, agent_control=True) == 'ok'
    assert queue_result(s, q, agent_control=True) == 'ok'
    assert len(s.CMD['agent_results']) == 1
    with patch('worldwalker_harness.console.agent_result.stop_scores',
               return_value=dict(distance_to_goal=.46, success=1., spl=.37)):
        publish_results(s, NS())
        publish_results(s, NS())
    assert s.push_event.call_count == 1
    assert '成功 是 · SPL 0.370 · 可继续操作' in s.push_event.call_args.kwargs['text']
    assert queue_result(s, query(), agent_control=True) == 'ok'
    s.STATE['episode_generation'] += 1
    publish_results(s, NS())
    assert s.push_event.call_count == 1
    assert queue_result(s, query(), agent_control=True) != 'ok'


def test_batch_cannot_publish_interactive_result(monkeypatch):
    monkeypatch.setenv('VLN_BATCH_TOKEN', 'private')
    s = session()
    assert queue_result(s, query(), agent_control=True) != 'ok'
    assert not s.CMD['agent_results']


@pytest.mark.parametrize('distance,success', [(.46, 1.), (3., 0.)])
def test_habitat_original_success_spl_and_shared_rxr_remain_unchanged(distance, success):
    nav = pytest.importorskip('habitat.tasks.nav.nav')
    import numpy as np
    from worldwalker_harness.simulators.rxr import SharedSimEnv
    position = np.array([1., 0., 2.])
    sim = NS(get_agent_state=lambda: NS(position=position))
    measure = nav.Success.__new__(nav.Success)
    measure._metric, measure._success_distance = 0., 3.
    spl = nav.SPL.__new__(nav.SPL)
    spl._metric, spl._sim = 0., sim
    spl._previous_position = position.copy()
    spl._start_end_episode_distance, spl._agent_episode_distance = 10., 12.
    task = NS(is_stop_called=False, measurements=NS(measures=dict(
        distance_to_goal=NS(get_metric=lambda: distance), success=measure, spl=spl)))
    host = NS(task=task, current_episode=NS(), _elapsed_steps=91, _episode_over=False,
              get_metrics=lambda: dict(distance_to_goal=distance, success=0., spl=0.))
    env = SharedSimEnv(host, [])
    scores = stop_scores(env)
    assert scores['success'] == success
    assert scores['spl'] == pytest.approx(success * 10 / 12)
    assert not task.is_stop_called and not host._episode_over
    assert host._elapsed_steps == 91
    assert measure.get_metric() == spl.get_metric() == 0.
    assert spl._agent_episode_distance == 12.
    np.testing.assert_array_equal(spl._previous_position, position)
