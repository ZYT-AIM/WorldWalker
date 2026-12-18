import os
import copy
from worldwalker_harness.control import agent_tools as A

class CatalogMethods:

    def load_habitat(self):
        if self.base_maps is None:
            from habitat.utils.visualizations import maps
            from worldwalker_harness.simulators.remote_habitat.client import install
            from worldwalker_harness.simulators.vln_geometry import register
            install()
            register()
            self.base_maps = maps

    def scene_of(self, episode):
        return getattr(episode, 'scene', None) or episode.scene_id.split('/')[-2]

    def _load_episode(self, env, episode, args):
        self.clear_react_reference(only_kind='bbox')
        self.clear_react_reference(only_kind='point')
        from worldwalker_harness.simulators.vln_geometry import configure_episode
        with self.LOCK:
            self.STATE['episode_generation'] += 1
        configure_episode(env, episode)
        env.current_episode = episode
        obs = env.reset()
        instruction = episode.instruction.instruction_text
        if self.load_episode_reference(episode):
            from worldwalker_harness.runtime.task_reference import reference_instruction
            instruction = reference_instruction(instruction)
        sc = self.scene_of(episode)
        desc = (episode.info or {}).get('scene_description', '')
        self.set_state(instruction=instruction, status='loading', result='', scene=sc, episode_id=str(episode.episode_id), scene_title=self.SCENE_TITLES.get(sc, ''), scene_name=self.SCENE_NAMES.get(sc, self.SCENE_TITLES.get(sc) or sc), actions=[], moves=[], motion={'dist': 0.0, 'bearing': 0.0, 'yaw': 0.0, 'steps': 0})
        if desc:
            self.push_event('sys', text='Scene: ' + desc)
        self.CFG['instruction'] = ''
        self.refresh(env, obs, 0, force_map=True)
        self.set_state(status='idle')
        return obs

    def select_episode(self, env, scene, ep_id):
        selector = getattr(env, 'select_episode', None)
        if selector is not None:
            return selector(scene, ep_id)
        by_id = getattr(env, 'by_id', None)
        if by_id is not None:
            episode = by_id.get(str(ep_id))
            return episode if episode is not None and self.scene_of(episode) == scene else None
        for e in env.episodes:
            if self.scene_of(e) == scene and str(e.episode_id) == str(ep_id):
                return e
        return None

    def build_habitat(self, args):
        from worldwalker_harness.models.simulator_client import from_env
        from worldwalker_harness.simulators.vln import make_env
        self.load_habitat()
        return make_env(self.DEMO_CONFIG, args.split), from_env()

    def build_rxr(self, args):
        from worldwalker_harness.simulators import rxr as _rxr
        self.load_habitat()
        host, ev = (self.ENVS.get('habitat'), self.EVS.get('habitat'))
        if host is None:
            host, ev = self.build_habitat(args)
        eps, missing = _rxr.load_episodes(split=args.split)
        if not eps:
            raise SystemExit('No RxR episodes available. Check that %s exists and matches RXR_LANGUAGES=%s' % (_rxr.DATA_PATH.format(split=args.split, role=_rxr.ROLES.split(',')[0]), _rxr.LANGUAGES))
        if missing:
            print('[sim] RxR skipped %d scenes with missing MP3D meshes: %s' % (len(missing), ','.join(missing)), flush=True)
        print(f'[sim] RxR {args.split}: {len(eps)} episodes', flush=True)
        return (_rxr.SharedSimEnv(host, eps), ev)

    def build_vlnce_train(self, args, family, role='guide'):
        from worldwalker_harness.simulators import vlnce_training
        self.load_habitat()
        keys = ('habitat', 'rxr', 'habitat_train', 'rxr_train_guide', 'rxr_train_follower')
        name = next((key for key in keys if key in self.ENVS), None)
        if name is None:
            host_args = copy.copy(args)
            host_args.split = 'train'
            host, ev = self.build_habitat(host_args)
        else:
            host, ev = (self.ENVS[name], self.EVS[name])
        episodes, missing = vlnce_training.load_episodes(family, r2r_config=host._config.dataset, role=role)
        if not episodes:
            raise RuntimeError('%s train has no episodes with available MP3D meshes' % family)
        print('[sim] %s train %s: %d episodes / %d scenes; missing meshes: %s' % (family, role if family == 'rxr' else '', len(episodes), len({self.scene_of(ep) for ep in episodes}), ','.join(missing) or 'none'), flush=True)
        return (vlnce_training.SharedSimEnv(host, episodes), ev)

    def build_objectnav(self, args, category=None):
        from worldwalker_harness.simulators.objectnav.env import ObjectNavEnv
        from worldwalker_harness.models.simulator_client import from_env
        return (ObjectNavEnv(category=category), from_env())

    def resolve_backends(self, spec):
        if spec == 'all':
            return [k for k, b in self.BACKENDS.items() if not b.get('hidden')]
        names = [s.strip() for s in spec.split(',') if s.strip()]
        bad = [n for n in names if n not in self.BACKENDS]
        if bad or not names:
            raise SystemExit('Unrecognized --backend %s. Choose from %s or all' % (','.join(bad) or 'empty', '/'.join(self.BACKENDS)))
        return names

    def disambiguate_scene_names(self, scenes, titles):
        groups = {}
        for scene in scenes:
            name = titles.get(scene) or scene
            groups.setdefault(name, []).append(scene)
        names = {}
        for name, ids in groups.items():
            ordered = sorted(ids)
            if len(ordered) == 1:
                names[ordered[0]] = name
            else:
                for number, scene in enumerate(ordered, 1):
                    names[scene] = '%s %d' % (name, number)
        return names

    def mount_backends(self, args):
        wanted = self.resolve_backends(args.backend)
        wanted = [k for k in self.BACKENDS if k in set(wanted)]
        for name in wanted:
            try:
                env, ev = self.BACKENDS[name]['build'](args)
            except BaseException as exc:
                if len(wanted) == 1:
                    raise
                print('[sim] Skipping unavailable backend %s: %s' % (self.BACKENDS[name]['label'], exc), flush=True)
                continue
            self.ENVS[name] = env
            self.EVS[name] = ev
            for ep in env.episodes:
                self.SCENE_BACKEND[self.scene_of(ep)] = name
        if not self.ENVS:
            raise SystemExit('No backend could start')
        self.ACTIVE['ev'] = self.EVS.get('habitat') or next(iter(self.EVS.values()))
        return self.SCENE_BACKEND

    def use_backend(self, name):
        if name not in self.ENVS or name == self.ACTIVE['backend']:
            return self.ACTIVE['env']
        self.ACTIVE['backend'] = name
        self.ACTIVE['env'] = self.ENVS[name]
        self.BASE_AMOUNTS = A.default_amounts(self.ACTIVE['env'])
        self.set_state(backend=name, backend_label=self.BACKENDS[name]['label'])
        return self.ACTIVE['env']

    def backend_of(self, scene, default=None):
        return self.SCENE_BACKEND.get(scene, default or self.ACTIVE['backend'])

    def habitat_sim_params(self, config_path):
        import yaml
        out = {}
        try:
            p = config_path if os.path.isabs(config_path) else os.path.join(os.path.dirname(os.path.abspath(__file__)), config_path)
            with open(p) as f:
                cfg = (yaml.safe_load(f) or {}).get('habitat', {}).get('simulator', {})
            sens = ((cfg.get('agents', {}) or {}).get('main_agent', {}).get('sim_sensors', {}) or {}).get('rgb_sensor', {}) or {}
            for key, src in (('width', 'width'), ('height', 'height'), ('hfov', 'hfov')):
                if src in sens:
                    out[key] = sens[src]
            if 'forward_step_size' in cfg:
                out['forward_step'] = float(cfg['forward_step_size'])
            if 'turn_angle' in cfg:
                out['turn_angle'] = float(cfg['turn_angle'])
            v0 = cfg.get('habitat_sim_v0', {}) or {}
            if 'allow_sliding' in v0:
                out['allow_sliding'] = bool(v0['allow_sliding'])
        except Exception as exc:
            print(f'[sim] Could not read {config_path} ({exc}). Using the built-in default.', flush=True)
        return out

    def load_episode(self, env, episode, args):
        if self.before_episode_load is not None:
            self.before_episode_load(env, episode, args)
        obs = self._load_episode(env, episode, args)
        if self.on_episode_loaded is not None:
            self.on_episode_loaded(env, episode, args, obs)
        return obs
