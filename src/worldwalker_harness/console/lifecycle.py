from worldwalker_harness import paths
import os
import time
import threading
import argparse
import socket
from worldwalker_harness.models import prompts as P
from worldwalker_harness.console import webui
from worldwalker_harness.control import agent_tools as A

class LifecycleMethods:

    def local_ips(self):
        seen, out = (set(), [])
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                s.connect(('8.8.8.8', 80))
                ip = s.getsockname()[0]
                if ip not in seen and (not ip.startswith('127.')):
                    seen.add(ip)
                    out.append(ip)
            finally:
                s.close()
        except OSError:
            pass
        try:
            for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
                ip = info[4][0]
                if ip not in seen and (not ip.startswith('127.')):
                    seen.add(ip)
                    out.append(ip)
        except socket.gaierror:
            pass
        return out or ['<local IP>']

    def run(self):
        batch_tick = lambda env: None
        if os.environ.get('VLN_BATCH_TOKEN'):
            from worldwalker_harness.evaluation.controller import install
            batch_tick = install(self)
        ap = argparse.ArgumentParser()
        ap.add_argument('--backend', default=os.environ.get('DEMO_BACKEND', 'all'), help='Choose all or a comma-separated list of backends: ' + ', '.join(self.BACKENDS))
        ap.add_argument('--scene', default=os.environ.get('DEMO_SCENE', ''), help='Initial scene. Defaults to the first available scene.')
        ap.add_argument('--episode_id', default=os.environ.get('DEMO_EPISODE_ID', '11'))
        ap.add_argument('--split', default=os.environ.get('DEMO_SPLIT', 'val_unseen'))
        ap.add_argument('--port', type=int, default=int(os.environ.get('DEMO_HTTP_PORT', '5000')))
        ap.add_argument('--step_delay', type=float, default=float(os.environ.get('DEMO_STEP_DELAY', '0.05')))
        ap.add_argument('--out', default=os.environ.get('DEMO_OUTPUT_PATH', str(paths.RUNTIME_ROOT / 'console')))
        args = ap.parse_args()
        split_label = args.split.replace('_', ' ').title()
        self.BACKENDS['habitat']['label'] = 'R2R-CE / ' + split_label
        self.BACKENDS['habitat']['desc'] = 'R2R_VLNCE_v1 / %s / English / MP3D / Habitat' % args.split
        from worldwalker_harness.simulators import rxr as _rxr
        self.BACKENDS['rxr']['label'] = 'RxR-CE / %s / %s' % (split_label, _rxr.ROLES.title())
        self.BACKENDS['rxr']['desc'] = 'RxR_VLNCE_v0 / %s / %s / %s / MP3D / Habitat' % (args.split, _rxr.ROLES, _rxr.LANGUAGES)
        self.mount_backends(args)
        scene_eps, per_set, episode_dimensions = ({}, {}, {})
        episode_languages = {}
        for name, e in self.ENVS.items():
            for ep_ in e.episodes:
                sc = self.scene_of(ep_)
                episode_id = str(ep_.episode_id)
                scene_eps.setdefault(sc, []).append(episode_id)
                per_set.setdefault(name, set()).add(sc)
                language = getattr(getattr(ep_, 'instruction', None), 'language', '')
                if language:
                    episode_languages.setdefault(sc, {})[episode_id] = language
                instruction_type = str(getattr(ep_, 'info', {}).get('instruction_type', ''))
                if instruction_type.lower().startswith('capability/') or instruction_type.lower().startswith('curriculum/'):
                    dimension = instruction_type.split('/', 1)[1].strip().lower()
                    if dimension:
                        episode_dimensions.setdefault(sc, {})[episode_id] = dimension
        for sc in scene_eps:
            scene_eps[sc].sort(key=lambda x: (not x.isdigit(), int(x) if x.isdigit() else x))
        scene_titles = self.SCENE_TITLES
        scene_labels = {}
        for name, e in self.ENVS.items():
            if hasattr(e, 'title_of'):
                for sc in per_set.get(name, ()):
                    ttl = e.title_of(sc)
                    if ttl:
                        scene_titles[sc] = ttl
            if hasattr(e, 'display_label_of'):
                for sc in per_set.get(name, ()):
                    scene_labels[sc] = e.display_label_of(sc)
        asset_sets = [(name, self.BACKENDS[name]['label'], self.BACKENDS[name]['desc'], sorted(per_set[name], key=lambda s: (scene_labels.get(s, scene_titles.get(s, '')), s))) for name in self.BACKENDS if per_set.get(name)]
        scenes = sorted(scene_eps)
        self.SCENE_NAMES.clear()
        self.SCENE_NAMES.update(self.disambiguate_scene_names(scenes, scene_titles))
        default_scene = asset_sets[0][3][0]
        cur_scene = args.scene if args.scene in scene_eps else default_scene
        env = self.use_backend(self.backend_of(cur_scene))
        ep = self.select_episode(env, cur_scene, args.episode_id) or self.select_episode(env, cur_scene, scene_eps[cur_scene][0])
        if ep is None:
            raise SystemExit(f'no episode for scene={cur_scene}')
        ev = self.ACTIVE['ev']
        _dm = os.environ.get('DEMO_DEFAULT_MODEL')
        if _dm and _dm in P.MODELS:
            self.CFG['model'] = _dm
            self.set_state(model=_dm)
        for name, e in self.ENVS.items():
            ids = {n: A.action_id(e, n) for n in ('move_forward', 'turn_left', 'turn_right')}
            want = {'move_forward': self.FWD, 'turn_left': self.LEFT, 'turn_right': self.RIGHT}
            if ids != want:
                print(f'!! {name} action id mismatch: sim={ids} task={want} !!', flush=True)
            print(f"[sim] {self.BACKENDS[name]['label']}: {len(e.episodes)} episodes, step size {A.default_amounts(e)}  action_id {ids}", flush=True)
        self.apply_model(ev)
        for k, (lbl, url, _, _) in P.MODELS.items():
            print(f"[model] {lbl:14s} {url}  {('online' if self.model_alive(k) else 'offline (service stopped)')}{('  ← default' if k == self.CFG['model'] else '')}", flush=True)
        if self.load_sysprompt():
            print(f"[prompt] Using custom system prompt ({len(self.CFG['sysprompt'])} characters, {self.SYSPROMPT_FILE})" + ('' if P.prompt_has_tools(self.CFG['sysprompt']) else '  ⚠ No <tools> block. The model may skip tool calls.'), flush=True)
        from worldwalker_harness.console.http_listener import create_server
        srv = create_server(args.port, self.Handler)
        srv.daemon_threads = True
        srv.web_config = webui.config(
            scenes, cur_scene, scene_eps,
            modes=P.mode_list(), cur_mode=self.CFG['mode'],
            models=P.model_list(), cur_model=self.CFG['model'],
            maxtools=self.CFG['maxtools'], maxtools_min=P.TOOL_BUDGET_MIN,
            maxtools_max=P.TOOL_BUDGET_MAX, asset_sets=asset_sets, scene_titles=scene_titles,
            scene_labels=scene_labels, hold_speed=self.HOLD_SPEED_MPS, hold_turn=self.HOLD_TURN_DPS,
            episode_dimensions=episode_dimensions, episode_languages=episode_languages,
            cur_dimension=episode_dimensions.get(cur_scene, {}).get(str(ep.episode_id), ''),
        )
        self.MODEL_AVAILABILITY.start()
        self.FOUR_VIEWS.enabled = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        obs = self.load_episode(env, ep, args)
        trail = []
        hold = self.new_hold_state()
        print('=' * 70, flush=True)
        print(f"VLN console  scene={cur_scene} ep={ep.episode_id}")
        ips = self.local_ips()
        host = ips[0] if ips else '127.0.0.1'
        print(f'Open http://{host}:{args.port}' + (f"   (other reachable IP: {', '.join(ips[1:])})" if len(ips) > 1 else ''))
        print('Local:   http://127.0.0.1:%d   (ssh -L %d:127.0.0.1:%d <host>)' % (args.port, args.port, args.port))
        print('=' * 70, flush=True)
        try:
            while True:
                batch_tick(env)
                from worldwalker_harness.console.agent_result import publish_results
                publish_results(self, env)
                if self.CMD['clearlog']:
                    self.CMD['clearlog'] = False
                    self.clear_events()
                if self.CMD['switch'] is not None:
                    scene, ep_id = self.CMD['switch']
                    self.CMD['switch'] = None
                    self.CMD['stop'] = False
                    self.set_state(status='loading', result='')
                    self.push_event('sys', text=f'正在加载 {scene} 回合 {ep_id} …')
                    t0 = time.time()
                    target = self.backend_of(scene)
                    nenv = self.ENVS.get(target, env)
                    nep = self.select_episode(nenv, scene, ep_id)
                    if nep is None and getattr(nenv, 'episode_for', None):
                        nep = nenv.episode_for(scene, ep_id)
                    if nep is None:
                        self.push_event('err', text=f'{scene} 没有回合 {ep_id}，保留当前回合。')
                        self.set_state(status='idle')
                    else:
                        try:
                            switched = target != self.ACTIVE['backend']
                            env = self.use_backend(target)
                            obs = self.load_episode(env, nep, args)
                            ep, cur_scene = (nep, scene)
                            trail = []
                            hold = self.new_hold_state()
                            if switched:
                                self.push_event('sys', text='已切换到资产集 ' + self.BACKENDS[target]['label'])
                            txt = f'已加载 {cur_scene} 回合 {ep.episode_id}（{time.time() - t0:.1f} 秒）'
                            itext = ep.instruction.instruction_text
                            if itext and itext != (ep.info or {}).get('scene_description', ''):
                                txt += ': ' + itext
                            self.push_event('sys', text=txt)
                        except Exception as exc:
                            self.push_event('err', text=f'加载失败，{exc}')
                            self.set_state(status='error')
                    continue
                if self.CMD['reset']:
                    self.CMD['reset'] = False
                    self.CMD['stop'] = False
                    obs = self.load_episode(env, ep, args)
                    trail = []
                    hold = self.new_hold_state()
                    self.push_event('sys', text='已回到回合起点')
                    continue
                if self.CMD['goto'] is not None:
                    fx, fy = self.CMD['goto']
                    self.CMD['goto'] = None
                    obs = self.do_goto(env, obs, fx, fy)
                    continue
                if self.CMD['manual_start']:
                    self.CMD['manual_start'] = False
                    trail = []
                    hold = self.new_hold_state()
                    self.set_trail(actions=trail, moves=[], motion={'dist': 0.0, 'bearing': 0.0, 'yaw': 0.0, 'steps': 0})
                    self.set_state(status='manual', manual=True, result='')
                    self.push_event('sys', text='手动模式下长按 W/A/S/D 控制移动，点击“开始”交由模型控制。')
                    continue
                keys = self.held_keys()
                if self.CMD['start'] or self.CMD['manual_start']:
                    keys = frozenset()
                if keys and env.episode_over:
                    if not hold['on']:
                        hold['on'] = True
                        self.push_event('sys', text='回合已结束，请回到起点或选择其他回合。')
                elif keys:
                    if not hold['on']:
                        self.check_actuation(env)
                        hold.update(on=True, t=time.time(), deg=0.0, m=0.0, blocked=False, id=hold['id'] + 1)
                        self.set_state(status='manual', manual=True, result='')
                    obs = self.drive_hold(env, keys, hold, obs)
                    continue
                elif hold['on']:
                    hold['on'] = False
                    self.refresh(env, obs, self.STATE['motion']['steps'], force_map=True)
                    continue
                if self.CMD['manual'] is not None:
                    act = self.CMD['manual']
                    self.CMD['manual'] = None
                    if env.episode_over:
                        self.push_event('sys', text='回合已结束，请回到起点或选择其他回合。')
                    elif act == self.STOP:
                        self.set_state(status='idle')
                        self.push_event('sys', text='已手动停止')
                    else:
                        self.check_actuation(env)
                        if act == 'back':
                            obs2, info = A.drive_backward(env, A.SUBSTEP_M)
                            obs = obs2 or obs
                            moves = list(self.STATE['moves']) + [{'kind': 'back', 'm': info['moved_m'], 'req': info['requested_m'], 'blocked': bool(info['blocked'])}]
                            self.set_trail(moves=moves)
                            if info['blocked']:
                                self.push_event('sys', text='后方受阻，未后退。')
                        else:
                            obs = env.step(act)
                            trail.append(act)
                            self.set_trail(actions=trail)
                        self.set_state(status='manual', manual=True)
                        self.refresh(env, obs, len(trail), force_map=True)
                    continue
                if self.CMD['point_move'] is not None:
                    request = self.CMD['point_move']
                    self.CMD['point_move'] = None
                    self.CMD['stop'] = False
                    current_source = (self.STATE['scene'], self.STATE['episode_id'], self.STATE['seq'])
                    generation = request.get('episode_generation', self.STATE['episode_generation'])
                    if tuple(request['source']) != current_source or generation != self.STATE['episode_generation']:
                        message = '点导航开始前画面已更新，未执行移动。'
                        self.set_state(status='error', result=message)
                        self.push_event('err', text=message)
                        self.clear_react_reference(only_kind='point')
                        continue
                    trail = []
                    hold = self.new_hold_state()
                    self.set_state(manual=False)
                    view_options = {key: request[key] for key in ('view_depth', 'view_yaw') if key in request}
                    obs, trail = self.run_direct_point(env, request['instruction'], request['point'], args, obs, trail, **view_options)
                    continue
                if self.CMD["start"]:
                    with self.LOCK:
                        self.CMD["start"] = False
                        direct_turn = self.CMD.pop("direct_turn", None)
                        if direct_turn is None:
                            self.CMD["stop"] = False
                        else:
                            self.STATE["status"] = "running"
                    if direct_turn is not None:
                        hold = self.new_hold_state()
                        obs, trail = self.run_direct_turn(env, obs, *direct_turn)
                        continue
                    instr = (self.CFG.get('instruction') or '').strip() or ep.instruction.instruction_text
                    if not instr:
                        self.push_event('err', text='当前场景没有指令，请先输入指令或使用手动控制。')
                        self.set_state(status='idle')
                        continue
                    try:
                        label = self.apply_model(ev)
                    except Exception as exc:
                        self.push_event('err', text=f'模型服务配置失败，{exc}')
                        self.set_state(status='error')
                        continue
                    if not self.model_alive(self.CFG['model']):
                        self.push_event('err', text=f'{label} 模型服务不可用（{ev.vllm_server_url}，预期模型 {ev.args.vllm_model_name}）。请按 serving/ 中的配置启动对应服务。')
                        self.set_state(status='error')
                        continue
                    trail = []
                    hold = self.new_hold_state()
                    self.set_state(manual=False)
                    self.set_trail(actions=trail, moves=[], motion={'dist': 0.0, 'bearing': 0.0, 'yaw': 0.0, 'steps': 0})
                    print(f"[run] {cur_scene} ep{ep.episode_id} model={label} mode={self.CFG['mode']} maxtools={self.CFG['maxtools']} sys={('custom' if self.CFG['sysprompt'] else 'default')}: {instr}", flush=True)
                    obs, trail = self.run_agent(env, ev, instr, args, obs, trail)
                    continue
                if self.CMD['stop']:
                    self.CMD['stop'] = False
                time.sleep(0.05)
        except KeyboardInterrupt:
            pass
        finally:
            self.SHUTDOWN.set()
            self.TERMINAL.close()
            for terminal in self.VIEW_TERMINALS.values():
                terminal.close()
            with self.FRAME_CV:
                self.FRAME_CV.notify_all()
            srv.shutdown()
