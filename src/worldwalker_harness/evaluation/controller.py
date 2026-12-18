import hmac
import json
import os
from pathlib import Path
import threading
import time
from urllib.parse import urlparse, parse_qs
from worldwalker_harness.evaluation.navigation_metrics import scalar_metrics, initial_geometry_error
from worldwalker_harness.simulators.four_views import TOOL_VIEW_SETTINGS
from worldwalker_harness.simulators.metrics import navigation_success

def install(module):
    token = os.environ.get('VLN_BATCH_TOKEN')
    if not token:
        return lambda env: None
    os.environ.setdefault('VLN_RENDER_MODE', 'batch')
    output = Path(os.environ['VLN_BATCH_OUTPUT'])
    output.mkdir(parents=True, exist_ok=True)
    finish = threading.Event()
    result = {}
    model_failure = {}
    geometry = {}
    camera = {}
    original_get, original_post = (module.Handler.get_default, module.Handler.post_default)
    setting = os.environ.get('VLN_BATCH_TOOL_SETTING')
    compact_view = setting in TOOL_VIEW_SETTINGS
    allowed_paths = {'/status', '/frame.jpg', '/frame-snapshot', '/cmd'}
    allowed_actions = {'start', 'stop'}
    if compact_view:
        allowed_paths.add('/four-view-snapshot')
        allowed_actions.add('view_point_move')
    controller_url = os.environ['VLN_BATCH_CONTROLLER_MODEL_URL'].rstrip('/').removesuffix('/v1')
    label, _, model_id, desc = module.P.MODELS['qwen35b']
    module.P.MODELS['qwen35b'] = (label, controller_url, model_id, desc)

    def reply(handler, payload, code=200):
        handler._send(json.dumps(payload), 'application/json', code)

    def authorized(handler):
        if not hmac.compare_digest(handler.headers.get('X-VLN-Batch-Token', ''), token):
            reply(handler, {'error': 'unauthorized'}, 403)
            return False
        return True

    def get(handler):
        if not authorized(handler):
            return
        parsed = urlparse(handler.path)
        if parsed.path == '/batch-config':
            sampling, thinking = module.P.sampling_params(module.CFG['mode'], module.CFG['temp'])
            reply(handler, dict(config=module.CFG, model_endpoint=module.P.model_endpoint(module.CFG['model']), sampling=sampling, enable_thinking=thinking, geometry=geometry, **camera, prompt=handler._prompt({})))
            return
        if parsed.path == '/batch-result':
            reply(handler, result or {'state': 'stop_requested' if finish.is_set() else 'pending'})
            return
        if parsed.path not in allowed_paths:
            reply(handler, {'error': 'endpoint unavailable in isolated episode'}, 403)
            return
        query = parse_qs(parsed.query)
        action = query.get('do', [''])[0]
        if (parsed.path == '/four-view-snapshot' or action == 'view_point_move') and query.get('setting') != [setting]:
            reply(handler, {'error': 'view mode differs from isolated episode'}, 403)
            return
        if parsed.path == '/cmd':
            if result or action not in allowed_actions:
                reply(handler, {'error': 'episode reset/switch/settings unavailable'}, 403)
                return
            with (output / 'commands.jsonl').open('a') as stream:
                stream.write(json.dumps({'time': time.time(), 'query': query}, ensure_ascii=False) + '\n')
        return original_get(handler)

    def post(handler):
        if not authorized(handler):
            return
        path = urlparse(handler.path).path
        if path in ('/batch-finish', '/batch-model-failure'):
            length = int(handler.headers.get('Content-Length', '0'))
            if not 0 <= length <= 1024:
                reply(handler, {'error': 'oversized request'}, 400)
                return
            data = handler.rfile.read(length)
            if path == '/batch-model-failure':
                from worldwalker_harness.evaluation.model_failure import valid_evidence
                try:
                    payload = json.loads(data)
                    evidence = payload['evidence']
                    if not valid_evidence(payload['reason'], evidence):
                        raise ValueError('invalid model failure evidence')
                except (ValueError, KeyError, TypeError):
                    reply(handler, {'error': 'invalid model failure evidence'}, 400)
                    return
            if module.STATE['status'] in ('running', 'loading'):
                reply(handler, {'error': 'wait for current action to finish'}, 409)
                return
            if result or finish.is_set():
                reply(handler, {'error': 'episode already finalized'}, 409)
                return
            if path == '/batch-model-failure':
                model_failure.update(evidence)
            finish.set()
            reply(handler, {'state': 'stop_requested'})
            return
        if path != '/react-reference' or result:
            reply(handler, {'error': 'endpoint unavailable in isolated episode'}, 403)
            return
        return original_post(handler)
    module.http_get, module.http_post = (get, post)

    def on_observation(env, obs, step_id):
        state = env.sim.get_agent_state()
        with (output / 'trajectory.jsonl').open('a') as stream:
            stream.write(json.dumps({'time': time.time(), 'position': state.position.tolist(), 'rotation_wxyz': [state.rotation.w, state.rotation.x, state.rotation.y, state.rotation.z], 'step': module.STATE.get('step'), 'seq': module.STATE.get('seq')}) + '\n')
    module.on_observation = on_observation

    def before_episode_load(env, ep, args):
        seed = int(os.environ.get('VLN_BATCH_SEED', '0'))
        if callable(env.seed):
            env.seed(seed)
        else:
            env.seed = seed

    def on_episode_loaded(env, ep, args, obs):
        row = getattr(getattr(env, 'sim', None), 'row', {})
        if hasattr(env, 'camera_profile') and row.get('dataset') == 'objectnav':
            from worldwalker_harness.simulators.objectnav.camera import camera_spec
            camera.update(camera=camera_spec(row, env.camera_profile), camera_profile=env.camera_profile)
        if getattr(env.sim, 'config', None) is not None:
            agent = env.sim.config.agents[0]
            geometry.update(agent_height=float(agent.height), agent_radius=float(agent.radius))
            mesh = env.sim.pathfinder.nav_mesh_settings
            geometry.update(navmesh_height=float(mesh.agent_height), navmesh_radius=float(mesh.agent_radius))
        metrics = env.get_metrics()
        if initial_geometry_error(metrics):
            values, invalid = scalar_metrics(metrics)
            result.update(state='failed', reason='invalid_geometry', explicit_stop=False, navigation_success=False, metrics=values, invalid_metrics=invalid, geometry_validation='initial_goal_unreachable', steps=0)
            (output / 'evaluator.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
            module.set_state(status='error', result='Goal unreachable from the start.')
    module.before_episode_load = before_episode_load
    module.on_episode_loaded = on_episode_loaded

    def tick(env):
        if result:
            return
        if not finish.is_set():
            return
        if not model_failure:
            env.step(module.STOP)
        metrics = env.get_metrics()
        values, invalid = scalar_metrics(metrics)
        result.update(state='finished', reason='stop', explicit_stop=True, navigation_success=navigation_success(values), metrics=values, steps=env._elapsed_steps, protocol='external_reads_and_network_allowed')
        if model_failure:
            from worldwalker_harness.evaluation.model_failure import zero_result
            result.update(zero_result(result, dict(model_failure)))
        if invalid:
            result.update(state='failed', reason='invalid_metrics', invalid_metrics=invalid, navigation_success=False)
        (output / 'evaluator.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        module.set_state(status='finished')
    return tick
