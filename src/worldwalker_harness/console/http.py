import os
from worldwalker_harness.console.direct_turn import parse_direct_turn
import base64
import binascii
import json
import time
import math
from pathlib import Path
from http.server import BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
from worldwalker_harness.models import prompts as P
from worldwalker_harness.console import webui
from worldwalker_harness.control import visual_navigation_tools as VNT

class ConsoleRequestHandler(BaseHTTPRequestHandler):

    def _is_agent_control(self):
        return self.headers.get(self.session.AGENT_CONTROL_HEADER, '') == self.session.AGENT_CONTROL_VALUE

    def _terminal(self, query):
        setting = query.get('view', [''])[0]
        if setting:
            if setting not in self.session.VIEW_TERMINALS:
                raise ValueError('无效的视角模式')
            return self.session.VIEW_TERMINALS[setting]
        return self.session.TERMINAL
    protocol_version = 'HTTP/1.1'

    def log_message(self, *a):
        pass

    def _send(self, body, ctype, code=200):
        if isinstance(body, str):
            body = body.encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def get_default(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path == '/replay' or u.path.startswith('/replay/'):
            from worldwalker_harness.console.replay.http import handle
            if handle(self, u.path, q):
                return
        if u.path == '/frame.jpg':
            self._img(self.session.STATE['frame_jpg'])
        elif u.path in ('/four-view-snapshot', '/four-view-preview'):
            try:
                from worldwalker_harness.simulators.four_views import TOOL_VIEW_SETTINGS, VIEW_SETTINGS
                setting = q.get('setting', [''])[0]
                valid = VIEW_SETTINGS if u.path == '/four-view-preview' else TOOL_VIEW_SETTINGS
                if setting not in valid:
                    raise ValueError('无效的视角模式')
                four_views = self.session.FOUR_VIEWS
                if u.path == '/four-view-preview':
                    payload = four_views.preview(int(q.get('after', ['-1'])[0]), setting)
                else:
                    payload = four_views.snapshot(setting)
                self._send(json.dumps(payload), 'application/json; charset=utf-8')
            except (ValueError, RuntimeError, OSError) as exc:
                self._send(json.dumps({'ok': False, 'err': str(exc)}, ensure_ascii=False), 'application/json; charset=utf-8', 409)
        elif u.path == '/frame-snapshot':
            try:
                payload = self.session.frame_snapshot_payload()
                self._send(json.dumps(payload, ensure_ascii=False), 'application/json; charset=utf-8')
            except ValueError as exc:
                self._send(json.dumps({'ok': False, 'err': str(exc)}, ensure_ascii=False), 'application/json; charset=utf-8', 404)
        elif u.path == '/vln-map-snapshot':
            try:
                payload = self.session.map_snapshot_payload()
                self._send(json.dumps(payload, ensure_ascii=False), 'application/json; charset=utf-8')
            except ValueError as exc:
                self._send(json.dumps({'ok': False, 'err': str(exc)}, ensure_ascii=False), 'application/json; charset=utf-8', 404)
        elif u.path == '/react-reference.jpg':
            self._img(self.session.react_reference_jpeg())
        elif u.path.startswith('/debug-image/') and u.path.endswith('.jpg'):
            try:
                image_id = int(u.path.rsplit('/', 1)[1][:-4])
            except ValueError:
                image_id = -1
            data = self.session.debug_image(image_id)
            if data is None:
                self._send('debug image not found', 'text/plain; charset=utf-8', 404)
            else:
                self._img(data)
        elif u.path.startswith('/debug-request/'):
            try:
                request_id = int(u.path.rsplit('/', 1)[1])
            except ValueError:
                request_id = -1
            request = self.session.debug_request(request_id)
            if request is None:
                self._send(json.dumps({'ok': False, 'err': '调试快照已过期'}, ensure_ascii=False), 'application/json; charset=utf-8', 404)
            else:
                self._send(json.dumps({'ok': True, 'request': request}, ensure_ascii=False), 'application/json; charset=utf-8')
        elif u.path == '/map.jpg':
            self._img(self.session.STATE['map_jpg'])
        elif u.path == '/vln-map.jpg':
            self._img(self.session.STATE['tool_map_jpg'])
        elif u.path == '/stream.mjpg':
            self._stream('display_frame_jpg', 'display_seq')
        elif u.path == '/stream_map.mjpg':
            self._stream('map_jpg', 'map_seq')
        elif u.path == '/status':
            self._send(json.dumps(self._status(q), ensure_ascii=False), 'application/json; charset=utf-8')
        elif u.path == '/terminal':
            try:
                since = int(q.get('since', ['0'])[0])
                generation = int(q.get('generation', ['0'])[0])
                wait = float(q.get('wait', ['15'])[0])
                result = self._terminal(q).snapshot(since, generation, wait)
                self._send(json.dumps(result), 'application/json; charset=utf-8')
            except (ValueError, OSError) as exc:
                self._send(json.dumps({'ok': False, 'err': str(exc)}, ensure_ascii=False), 'application/json; charset=utf-8', 400)
        elif u.path == '/cmd':
            self._send(self._cmd(q, agent_control=self._is_agent_control()), 'text/plain; charset=utf-8')
        elif u.path == '/prompt':
            self._send(json.dumps(self._prompt(q), ensure_ascii=False), 'application/json; charset=utf-8')
        elif u.path == '/config.json':
            self._send(json.dumps(dict(self.server.web_config, model_availability=self.session.MODEL_AVAILABILITY.snapshot()), ensure_ascii=False, separators=(',', ':')), 'application/json; charset=utf-8')
        elif u.path.startswith('/static/'):
            got = webui.static(u.path[len('/static/'):])
            if got is None:
                self._send('not found', 'text/plain; charset=utf-8', 404)
            else:
                self._send(got[0], got[1])
        else:
            self._send(webui.page(), 'text/html; charset=utf-8')

    def post_default(self):
        u = urlparse(self.path)
        if u.path not in ('/sysprompt', '/react-reference', '/terminal'):
            self._send('not found', 'text/plain; charset=utf-8', 404)
            return
        try:
            n = int(self.headers.get('Content-Length') or 0)
        except ValueError:
            n = 0
        max_body = self.session.TERMINAL_MAX_INPUT * 2 if u.path == '/terminal' else self.session.MAX_REFERENCE_POST_BYTES
        if n < 0 or n > max_body:
            self.close_connection = True
            self._send(json.dumps({'ok': False, 'err': 'Request body too large'}, ensure_ascii=False), 'application/json; charset=utf-8', 413)
            return
        raw = self.rfile.read(n) if n > 0 else b''
        if u.path == '/terminal':
            try:
                payload = json.loads(raw.decode('utf-8')) if raw else {}
                op = payload.get('op')
                terminal = self._terminal(parse_qs(u.query))
                if op == 'restart':
                    result = terminal.restart(payload.get('cols', 100), payload.get('rows', 30))
                elif op == 'prepare_task':
                    origin = self.headers.get('Origin')
                    if origin and urlparse(origin).netloc != self.headers.get('Host'):
                        raise ValueError('Task preparation requires a same-origin request')
                    if not isinstance(payload.get('instruction', ''), str):
                        raise ValueError('The instruction must be a string')
                    cwd = payload.get('cwd')
                    if not isinstance(cwd, str) or Path(cwd).resolve() != Path(terminal.cwd).resolve():
                        raise ValueError('请在当前视角的工作区中运行 pi-agent')
                    result = {'ok': True, 'instruction': self.session.prepare_episode_prompt(terminal, payload)}
                elif op == 'reset_workspace':
                    origin = self.headers.get('Origin')
                    if origin and urlparse(origin).netloc != self.headers.get('Host'):
                        raise ValueError('Workspace reset requires a same-origin request')
                    result = terminal.reset_workspace(payload.get('generation', -1), payload.get('cols', 100), payload.get('rows', 30))
                elif op == 'input':
                    if 'binary' in payload:
                        data = base64.b64decode(payload['binary'], validate=True)
                    else:
                        data = str(payload.get('data') or '').encode('utf-8')
                    terminal.write(data)
                    result = {'ok': True}
                elif op == 'resize':
                    terminal.resize(payload.get('cols', 100), payload.get('rows', 30))
                    result = {'ok': True}
                else:
                    raise ValueError('terminal op must be input, resize, restart, prepare_task or reset_workspace')
                self._send(json.dumps(result), 'application/json; charset=utf-8')
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError, binascii.Error, OSError, RuntimeError) as exc:
                self._send(json.dumps({'ok': False, 'err': str(exc)}, ensure_ascii=False), 'application/json; charset=utf-8', 400)
            return
        with self.session.LOCK:
            locked = self.session.STATE['locked']
        agent_control = u.path == '/react-reference' and self._is_agent_control()
        if locked and (not agent_control):
            self._send(json.dumps({'ok': False, 'locked': True, 'err': self.session.LOCKED_MSG}, ensure_ascii=False), 'application/json; charset=utf-8')
            return
        if u.path == '/react-reference':
            try:
                payload = json.loads(raw.decode('utf-8')) if raw else {}
                meta = self.session.set_react_reference(payload)
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                self._send(json.dumps({'ok': False, 'err': str(exc)}, ensure_ascii=False), 'application/json; charset=utf-8', 400)
                return
            if meta['active']:
                if meta['kind'] == 'upload':
                    label = f"Uploaded image {meta['name']}"
                elif meta['kind'] == 'point':
                    label = f"Current frame with selected point {meta['point']}"
                else:
                    label = f"Current frame with red box {meta['bbox']}"
                self.session.push_event('sys', text=f'Movement reference set: {label}')
            else:
                self.session.push_event('sys', text='Movement reference cleared')
            self._send(json.dumps({'ok': True, 'reference': meta}, ensure_ascii=False), 'application/json; charset=utf-8')
            return
        body = raw.decode('utf-8', 'replace')
        text, err = self.session.save_sysprompt(body)
        if text:
            self.session.push_event('sys', text='已启用自定义系统提示词（%d 字）%s' % (len(text), '' if P.prompt_has_tools(text) else ' ⚠ 没有工具说明，模型可能跳过工具调用。'))
        else:
            self.session.push_event('sys', text='已恢复默认系统提示词')
        self._send(json.dumps({'ok': True, 'custom': bool(text), 'len': len(text), 'tools': P.prompt_has_tools(P.agent_system_prompt(text, tool_specs=self.session.active_tool_profile().tool_specs)), 'saved': not err, 'err': err}, ensure_ascii=False), 'application/json; charset=utf-8')

    def _img(self, data):
        if data is None:
            self._send(b'', 'image/jpeg', 204)
        else:
            self._send(data, 'image/jpeg')

    def _stream(self, jpg_key, seq_key):
        self.close_connection = True
        bound = b'vlnframe'
        self.send_response(200)
        self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=' + bound.decode())
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        last = -1
        try:
            self.wfile.write(b'--' + bound + b'\r\n')
            while not self.session.SHUTDOWN.is_set():
                with self.session.FRAME_CV:
                    if self.session.STATE[seq_key] == last:
                        self.session.FRAME_CV.wait(2.0)
                    data, last = (self.session.STATE[jpg_key], self.session.STATE[seq_key])
                if data is None:
                    time.sleep(0.1)
                    continue
                self.wfile.write(b'Content-Type: image/jpeg\r\nContent-Length: ' + str(len(data)).encode() + b'\r\n\r\n' + data + b'\r\n--' + bound + b'\r\n')
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError, ValueError):
            pass

    def _status(self, q):
        try:
            since = int(q.get('since', ['0'])[0])
        except ValueError:
            since = 0
        with self.session.LOCK:
            s = {k: self.session.STATE[k] for k in ('instruction', 'status', 'step', 'dist', 'result', 'scene', 'episode_id', 'episode_generation', 'seq', 'map_seq', 'map_heading_deg', 'manual', 'locked', 'actions', 'stream', 'motion', 'moves', 'driver', 'model', 'react_reference', 'backend', 'backend_label', 'scene_title', 'scene_name')}
            evs = list(self.session.EVENTS)
            ev_next, ev_min = (self.session.EV_NEXT, self.session.EV_MIN)
        s['model_availability'] = self.session.MODEL_AVAILABILITY.snapshot()
        s['fps'] = self.session.frame_rate()
        s['mode'] = self.session.CFG['mode']
        if not isinstance(s['dist'], float) or math.isnan(s['dist']):
            s['dist'] = None
        reset_log = since < ev_min or since > ev_next
        s['events'] = evs if reset_log else [e for e in evs if e['i'] >= since]
        s['since'] = ev_next
        s['reset_log'] = reset_log
        return s

    def _prompt(self, q):
        """Preview the ReAct system prompt and first user message."""
        instr = (
            q.get("instruction", [""])[0].strip()
            or self.session.CFG["instruction"]
            or self.session.STATE["instruction"]
            or "（这里会填入你输入的导航指令）"
        )
        reference_kind = q.get("reference_kind", [""])[0]
        if reference_kind not in ("upload", "point", "bbox"):
            reference_kind = None
        profile = self.session.active_tool_profile()
        sys_edit_text = P.agent_system_prompt(
            self.session.CFG["sysprompt"], tool_specs=profile.tool_specs
        )
        sys_text = P.agent_system_prompt(
            self.session.CFG["sysprompt"],
            reference_kind,
            tool_specs=profile.tool_specs,
        )
        # Labelled with the role names so it is unambiguous that these are
        # two separate messages (see the msgs list in run_agent) rather than
        # one blob of text. The labels exist only in this preview -- the
        # request itself carries the two bodies with nothing prepended.
        if reference_kind == "upload":
            user_preview = (
                "[当前起点第一人称画面]\n"
                + P.agent_current_view_text()
                + "\n\n"
                + "[额外参考图]\n\n"
                + P.agent_task_text(instr)
            )
        elif reference_kind == "bbox":
            user_preview = (
                "[当前第一视角画面｜已绘制红色 bbox]\n"
                "上面这张图片是机器人当前看到的第一视角画面。"
                "用户指定的 bbox 已作为红色矩形框直接绘制在图片上。\n"
                "红框内的物体或区域是本次局部移动的视觉目标；"
                "请结合完整画面判断可行路径。\n\n"
                + "bbox 使用 0 到 1000 归一化整数坐标：[x1,y1,x2,y2]；"
                "左上角为 (0,0)，x 向右增大，y 向下增大。\n\n"
                + P.agent_task_text(instr)
            )
        elif reference_kind == "point":
            user_preview = (
                "[当前第一视角画面｜已绘制红色视觉 point]\n"
                "point 是当前画面中的视觉目标像素；只要该像素具有"
                "有效同帧深度即可使用。\n"
                "point 使用 0 到 1000 归一化整数坐标 [x,y]；"
                "左上角为 (0,0)，x 向右增大，y 向下增大。\n\n"
                + P.agent_task_text(instr)
            )
        else:
            user_preview = (
                "[当前起点第一人称画面]\n"
                + P.agent_current_view_text()
                + "\n\n"
                + P.agent_task_text(instr)
            )
        text = (
            "system prompt：\n\n"
            + sys_text
            + "\n\n"
            + "user prompt：\n\n"
            + user_preview
        )
        # Preview the requested budget even while a settings update is in flight.
        try:
            mt = max(
                P.TOOL_BUDGET_MIN,
                min(P.TOOL_BUDGET_MAX, int(q.get("maxtools", [""])[0])),
            )
        except (ValueError, TypeError):
            mt = self.session.CFG["maxtools"]
        return {
            "label": "ReAct · 工具调用",
            "max_calls_per_turn": P.MAX_CALLS_PER_TURN,
            "maxtools": mt,
            # sys_text is handed over separately from `text` because the
            # page also uses it to prefill the editor -- feeding the
            # labelled blob back in would save "system prompt：" as part
            # of the prompt.
            "sys_text": sys_text,
            "sys_edit_text": sys_edit_text,
            "reference_kind": reference_kind or "none",
            "sys_custom": bool(self.session.CFG["sysprompt"]),
            "sys_tools": P.prompt_has_tools(sys_edit_text),
            "instruction": instr,
            "text": text,
        }

    def _cmd(self, q, agent_control=False):
        do = q.get('do', [''])[0]
        if do not in ('lock', 'unlock') and (not agent_control):
            with self.session.LOCK:
                if self.session.STATE['locked']:
                    return 'locked: ' + self.session.LOCKED_MSG
        if do == 'agent_result':
            from worldwalker_harness.console.agent_result import queue_result
            return queue_result(self.session, q, agent_control=agent_control)

        def _num(key, cast, lo, hi, default):
            try:
                return max(lo, min(hi, cast(q.get(key, [''])[0])))
            except (ValueError, TypeError):
                return default

        def _temp(key):
            raw = q.get(key, [''])[0].strip().lower()
            if raw in ('', 'auto'):
                return None
            try:
                return max(0.0, min(2.0, float(raw)))
            except ValueError:
                return self.session.CFG['temp']
        if do in ('lock', 'unlock'):
            want = do == 'lock'
            with self.session.LOCK:
                changed = self.session.STATE['locked'] != want
                self.session.STATE['locked'] = want
                if want:
                    self.session.HOLD['keys'] = frozenset()
                    self.session.HOLD['t'] = time.time()
            if changed:
                self.session.push_event('sys', text='🔒 已锁定前端，' + self.session.LOCKED_MSG if want else '🔓 已解锁前端，恢复人工操作')
            return 'ok'
        if do in ("start", "manual_start"):
            if q.get("driver", [""])[0] not in ("", P.DEFAULT_DRIVER):
                return "Unsupported navigation driver"
            text = q.get("instruction", [""])[0].strip()
            if do == "start" and not os.environ.get("VLN_BATCH_POLICY"):
                try:
                    turn = parse_direct_turn(text)
                except ValueError as exc:
                    return str(exc)
                with self.session.LOCK:
                    if self.session.CMD.get("direct_turn") is not None:
                        return "已有移动正在执行或等待"
                    if turn is not None:
                        if (self.session.STATE.get("status") in ("running", "loading")
                                or self.session.CMD.get("start") or self.session.CMD.get("point_move")):
                            return "已有移动正在执行或等待"
                        self.session.CMD.update(start=True, stop=False, direct_turn=(text, *turn))
                        return "ok"
            if do == "start" or q.get("model", [""])[0]:
                model = q.get("model", [""])[0] or self.session.CFG["model"]
                state = self.session.MODEL_AVAILABILITY.check(model)
                if not state["available"]:
                    return state["reason"]
            episode = getattr(getattr(self.session, 'ACTIVE', {}).get('env'), 'current_episode', None)
            if do == 'start' and (not agent_control) and (episode is not None) and self.session.episode_reference_path(episode):
                try:
                    text = self.session.prepare_episode_prompt(self._terminal(q), {'instruction': text})
                except (OSError, ValueError) as exc:
                    return str(exc)
            self.session.CFG['instruction'] = text
            mdl = q.get('model', [''])[0]
            if mdl in P.MODELS:
                self.session.CFG['model'] = mdl
                self.session.set_state(model=mdl)
            mode = q.get('mode', [''])[0]
            if mode in P.MODES:
                self.session.CFG['mode'] = mode
            self.session.CFG['maxtools'] = _num('maxtools', int, P.TOOL_BUDGET_MIN, P.TOOL_BUDGET_MAX, self.session.CFG['maxtools'])
            if 'temp' in q:
                self.session.CFG['temp'] = _temp('temp')
            if do == "start":
                with self.session.LOCK:
                    if self.session.CMD.get("direct_turn") is not None:
                        return "已有移动正在执行或等待"
                    self.session.CMD["start"] = True
            else:
                self.session.CMD["manual_start"] = True
            return "ok"
        if do == 'view_point_move':
            try:
                self.session.FOUR_VIEWS.queue_point(q)
            except ValueError as exc:
                return str(exc)
            return 'ok'
        if do == 'screen_point_move':
            try:
                point = VNT.parse_point_2d([q.get('x', [''])[0], q.get('y', [''])[0]])
                with self.session.LOCK:
                    source = {key: self.session.CURRENT_FRAME[key] for key in ('scene', 'episode_id', 'seq')}
                self.session.set_react_reference({'kind': 'point', 'point': point, 'source': source})
            except (TypeError, ValueError) as exc:
                message = f'Double-click move failed: {exc}'
                self.session.push_event('err', text=message)
                return message
            current_source = (source['scene'], source['episode_id'], source['seq'])
            self.session.CMD['point_move'] = {'point': point, 'instruction': '移动到画面中双击选定的点。', 'source': current_source}
            return 'ok'
        if do == 'stop':
            self.session.CMD['stop'] = True
            return 'ok'
        if do == 'reset':
            self.session.CMD['reset'] = True
            return 'ok'
        if do == 'clearlog':
            self.session.CMD['clearlog'] = True
            return 'ok'
        if do == 'set_mode':
            mode = q.get('mode', [''])[0]
            if mode in P.MODES:
                self.session.CFG['mode'] = mode
            return 'ok'
        if do == 'set_model':
            mdl = q.get('model', [''])[0]
            if mdl not in P.MODELS:
                return 'bad model'
            state = self.session.MODEL_AVAILABILITY.check(mdl)
            if not state['available']:
                return state['reason']
            self.session.CFG['model'] = mdl
            self.session.set_state(model=mdl)
            return 'ok'
        if do == 'set_maxtools':
            self.session.CFG['maxtools'] = _num('n', int, P.TOOL_BUDGET_MIN, P.TOOL_BUDGET_MAX, self.session.CFG['maxtools'])
            return 'ok'
        if do == 'set_temp':
            self.session.CFG['temp'] = _temp('t')
            return 'ok'
        if do == 'hold':
            keys = frozenset((c for c in q.get('k', [''])[0].lower() if c in 'wasd'))
            with self.session.LOCK:
                self.session.HOLD['keys'] = keys
                self.session.HOLD['t'] = time.time()
            return 'ok'
        if do == 'manual':
            amap = {'w': self.session.FWD, 'a': self.session.LEFT, 'd': self.session.RIGHT, 'x': self.session.STOP, 's': 'back'}
            a = q.get('a', [''])[0]
            if a in amap:
                self.session.CMD['manual'] = amap[a]
                return 'ok'
            return 'bad action'
        if do == 'goto':
            try:
                fx = float(q.get('x', [''])[0])
                fy = float(q.get('y', [''])[0])
            except (ValueError, TypeError):
                return 'need x+y in 0..1'
            self.session.CMD['goto'] = (fx, fy)
            return 'ok'
        if do == 'switch':
            scene = q.get('scene', [''])[0].strip()
            ep = q.get('episode_id', [''])[0].strip()
            if scene and ep:
                self.session.CMD['switch'] = (scene, ep)
                return 'ok'
            return 'need scene+episode_id'
        return '?'

    def do_GET(self):
        if self.session.http_get is not None:
            return self.session.http_get(self)
        return self.get_default()

    def do_POST(self):
        if self.session.http_post is not None:
            return self.session.http_post(self)
        return self.post_default()

def handler_for(session):

    class BoundHandler(ConsoleRequestHandler):
        pass
    BoundHandler.session = session
    return BoundHandler
