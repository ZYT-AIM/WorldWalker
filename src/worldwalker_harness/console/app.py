from worldwalker_harness import paths
import sys
import os
import threading
from collections import deque
from worldwalker_harness.models import prompts as P
from worldwalker_harness.control import agent_tools as A
from worldwalker_harness.control import visual_navigation_tools as VNT
from worldwalker_harness.simulators.objectnav.categories import backend_definitions as objectnav_backend_definitions
from worldwalker_harness.console.state import StateMethods
from worldwalker_harness.console.reference import ReferenceMethods
from worldwalker_harness.console.frames import FramesMethods
from worldwalker_harness.console.display import DisplayMethods
from worldwalker_harness.console.maps import MapsMethods
from worldwalker_harness.console.motion import MotionMethods
from worldwalker_harness.console.runs import RunsMethods
from worldwalker_harness.console.catalog import CatalogMethods
from worldwalker_harness.models.client import ClientMethods
from worldwalker_harness.policies.react import ReactMethods
from worldwalker_harness.console.lifecycle import LifecycleMethods
from .model_availability import ModelAvailability
from .four_views import FourViews
from worldwalker_harness.simulators.four_views import VIEW_SETTINGS
from .http import handler_for
from .terminal import WebTerminal
from worldwalker_harness.models.client import ContextOverflow

class NavigationSession(StateMethods, ReferenceMethods, FramesMethods, DisplayMethods, MapsMethods, MotionMethods, RunsMethods, CatalogMethods, ClientMethods, ReactMethods, LifecycleMethods):

    def __init__(self):
        self.P, self.A, self.VNT = (P, A, VNT)
        self.ContextOverflow = ContextOverflow
        self.http_get = self.http_post = None
        self.before_episode_load = self.on_episode_loaded = None
        self.on_observation = None
        self.Handler = handler_for(self)
        self.DEMO_CONFIG = os.environ.get('DEMO_CONFIG', str(paths.CONFIGS / 'simulator.yaml'))
        self.REPO_ROOT = str(paths.REPO)
        if self.REPO_ROOT not in sys.path:
            sys.path.insert(0, self.REPO_ROOT)
        self.base_maps = None
        self.FWD, self.LEFT, self.RIGHT, self.STOP = (P.FWD, P.LEFT, P.RIGHT, P.STOP)
        self.SUCCESS_RADIUS = 3.0
        self.MAX_TURNS = 100
        self.KEEP_LAST_IMAGES = int(os.environ.get('WORLDWALKER_HISTORY_IMAGES', '8'))
        if self.KEEP_LAST_IMAGES <= 0:
            raise SystemExit('WORLDWALKER_HISTORY_IMAGES must be a positive integer')
        self.THINKING_HISTORY = os.environ.get('WORLDWALKER_THINKING_HISTORY', 'keep_thinking')
        if self.THINKING_HISTORY not in A.THINKING_HISTORY_MODES:
            raise SystemExit(f"WORLDWALKER_THINKING_HISTORY must be {'/'.join(A.THINKING_HISTORY_MODES)}, got {self.THINKING_HISTORY!r}")
        self.LAST_USAGE = {}
        self.BASE_AMOUNTS = {}
        self.LOCK = threading.Lock()
        self.SHUTDOWN = threading.Event()
        self.MODEL_AVAILABILITY = ModelAvailability(self)
        self.FRAME_CV = threading.Condition(self.LOCK)
        self.FOUR_VIEWS = FourViews(self)
        self.FRAME_TS = deque(maxlen=40)
        self.STATE = {'frame_jpg': None, 'display_base_jpg': None, 'display_frame_jpg': None, 'frame_size': [0, 0], 'map_jpg': None, 'tool_map_jpg': None, 'map_heading_deg': 0.0, 'seq': 0, 'display_seq': 0, 'map_seq': 0, 'instruction': '', 'status': 'idle', 'step': 0, 'dist': float('nan'), 'result': '', 'scene': '', 'episode_id': '', 'episode_generation': 0, 'actions': [], 'stream': {'active': False, 'text': '', 'reasoning': '', 'n': 0, 'dt': 0.0}, 'motion': {'dist': 0.0, 'bearing': 0.0, 'yaw': 0.0, 'steps': 0}, 'moves': [], 'driver': P.DEFAULT_DRIVER, 'model': P.DEFAULT_MODEL, 'react_reference': {'active': False, 'kind': '', 'name': '', 'point': None, 'bbox': None, 'version': 0}, 'backend': '', 'backend_label': '', 'scene_title': '', 'scene_name': '', 'manual': False, 'locked': os.environ.get('DEMO_LOCK', '') == '1'}
        self.CURRENT_FRAME = {'image': None, 'depth': None, 'scene': '', 'episode_id': '', 'seq': 0, 'episode_generation': 0}
        self.ACTIVE_VISUAL_TARGET = {'marker': None}
        self.TRANSIENT_SCREEN_MARKER = {'point': None, 'expires_at': 0.0, 'version': 0}
        self.LOCKED_MSG = '智能体正在使用控制台，人工操作已锁定。'
        self.AGENT_CONTROL_HEADER = 'X-VLN-Control-Source'
        self.AGENT_CONTROL_VALUE = 'pi-agent'
        self.CMD = {'start': False, 'stop': False, 'switch': None, 'manual': None, 'manual_start': False, 'reset': False, 'clearlog': False, 'goto': None, 'point_move': None, 'agent_results': []}
        self.AGENT_RESULT_IDS = deque(maxlen=256)
        self.REACT_REFERENCE = {'image': None}
        self.MAX_REFERENCE_POST_BYTES = 12 * 1024 * 1024
        self.MAX_REFERENCE_IMAGE_BYTES = 8 * 1024 * 1024
        self.MAX_REFERENCE_PIXELS = 16000000
        self.HOLD = {'keys': frozenset(), 't': 0.0}
        self.HOLD_TIMEOUT = float(os.environ.get('DEMO_HOLD_TIMEOUT', '0.6'))
        self.HOLD_SPEED_MPS = float(os.environ.get('DEMO_HOLD_SPEED', '1.0'))
        self.HOLD_TURN_DPS = float(os.environ.get('DEMO_HOLD_TURN', '45'))
        self.HOLD_MAX_DT = 0.3
        self.HOLD_MIN_M = float(os.environ.get('DEMO_HOLD_MIN_M', '0.02'))
        self.CFG = {'mode': os.environ.get('DEMO_DEFAULT_MODE', P.DEFAULT_MODE), 'temp': None, 'frompose': True, 'instruction': '', 'driver': P.DEFAULT_DRIVER, 'model': P.DEFAULT_MODEL, 'maxtools': int(os.environ.get('DEMO_MAX_TOOL_CALLS', str(P.DEFAULT_MAX_TOOL_CALLS))), 'sysprompt': ''}
        self.SYSPROMPT_FILE = os.environ.get('DEMO_SYSPROMPT_FILE', os.path.join(os.path.expanduser('~'), '.cache', 'vln_demo', 'system_prompt.txt'))
        self.SYSPROMPT_MAX_CHARS = 100000
        self.TERMINAL_CWD = str(paths.WORKSPACE)
        self.TERMINAL_MAX_BUFFER = 4 * 1024 * 1024
        self.TERMINAL_MAX_INPUT = 64 * 1024
        self.TERMINAL = WebTerminal(self, self.TERMINAL_CWD)
        self.VIEW_TERMINALS = {setting: WebTerminal(self, paths.WORKSPACE.with_name(f'{paths.WORKSPACE.name}-{setting}'), view_setting=setting) for setting in VIEW_SETTINGS}
        self.EVENTS = deque(maxlen=400)
        self.EV_NEXT = 0
        self.EV_MIN = 0
        self.DEBUG_REQUESTS = {}
        self.DEBUG_REQUEST_ORDER = deque()
        self.DEBUG_REQUEST_NEXT = 0
        self.DEBUG_REQUEST_LIMIT = 128
        self.DEBUG_IMAGES = {}
        self.DEBUG_IMAGE_ORDER = deque()
        self.DEBUG_IMAGE_OBJECTS = {}
        self.DEBUG_IMAGE_NEXT = 0
        self.DEBUG_IMAGE_LIMIT = 128
        self.FOG_DIM = float(os.environ.get('DEMO_FOG_DIM', '0.82'))
        self.MAP_MIN_DT = float(os.environ.get('DEMO_MAP_MIN_DT', '0.25'))
        self.MAP_LAST = [0.0]
        self.MAP_GEOM = {'kind': '', 'rot': False, 'shape': (0, 0)}
        self._OVERFLOW_MARKS = ('maximum context length', 'context_length_exceeded', 'longer than the maximum model length', 'reduce the length of the messages')
        self.BACKENDS = {'habitat': {'label': 'R2R-CE / Val Unseen', 'desc': 'R2R val_unseen: human-written navigation instructions with ground-truth paths for scoring.', 'build': lambda a: self.build_habitat(a)}, 'rxr': {'label': 'RxR-CE / Val Unseen / Guide', 'desc': 'RxR val_unseen English guide annotations use the same simulator and 11 MP3D scenes as R2R. Longer instructions describe successive landmarks along each route. Scoring is available.', 'build': lambda a: self.build_rxr(a)}, 'habitat_train': {'label': 'R2R-CE / Train', 'desc': 'R2R_VLNCE_v1 / train / English / MP3D / Habitat', 'build': lambda a: self.build_vlnce_train(a, 'r2r')}, 'rxr_train_guide': {'label': 'RxR-CE / Train / Guide', 'desc': 'RxR_VLNCE_v0 / train / Guide / English, Hindi, Telugu / MP3D / Habitat', 'build': lambda a: self.build_vlnce_train(a, 'rxr', 'guide')}, 'rxr_train_follower': {'label': 'RxR-CE / Train / Follower', 'desc': 'RxR_VLNCE_v0 / train / Follower / English, Hindi, Telugu / MP3D / Habitat', 'build': lambda a: self.build_vlnce_train(a, 'rxr', 'follower')}, 'objectnav': {'label': 'ObjectNav / official dataset', 'desc': 'Original benchmark episodes with all category goals', 'hidden': True, 'build': self.build_objectnav}}
        self.BACKENDS.update(objectnav_backend_definitions(self.build_objectnav, bool(os.environ.get('OBJECTNAV_MANIFEST'))))
        self.ACTIVE = {'env': None, 'ev': None, 'backend': ''}
        self.SCENE_TITLES = {}
        self.SCENE_NAMES = {}
        self.ENVS = {}
        self.EVS = {}
        self.SCENE_BACKEND = {}

def main():
    NavigationSession().run()
if __name__ == '__main__':
    main()
