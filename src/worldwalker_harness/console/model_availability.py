"""Bounded service probes kept off the console's frame/status request path."""

from concurrent.futures import ThreadPoolExecutor
import threading
import time
import urllib.request

from worldwalker_harness.models import prompts as P


class ModelAvailability:
    def __init__(self, session, interval=10, timeout=3):
        self.session = session
        self.interval, self.timeout = interval, timeout
        self._lock = threading.Lock()
        self._states = {}

    def check(self, key):
        available, reason = False, "模型未部署或服务不可用"
        try:
            if key not in P.MODELS:
                raise ValueError("未知模型")
            if not self.session.model_alive(key, timeout=self.timeout):
                raise ValueError("模型未部署、服务不可用或模型身份不匹配")
            url, _ = self.session._model_endpoint(key)
            with urllib.request.urlopen(url + "/health", timeout=self.timeout) as response:
                if response.status != 200:
                    raise ValueError("模型服务尚未就绪")
            available, reason = True, ""
        except Exception as exc:
            if isinstance(exc, ValueError):
                reason = str(exc)
        state = dict(available=available, reason=reason)
        with self._lock:
            self._states[key] = (time.monotonic(), state)
        return dict(state)

    def snapshot(self):
        now = time.monotonic()
        with self._lock:
            return {
                key: dict(self._states[key][1])
                if key in self._states and now - self._states[key][0] < self.interval * 3
                else dict(available=False, reason="正在检测模型服务")
                for key in P.MODELS
            }

    def start(self):
        def watch():
            with ThreadPoolExecutor(max_workers=min(8, len(P.MODELS))) as pool:
                while not self.session.SHUTDOWN.is_set():
                    list(pool.map(self.check, tuple(P.MODELS)))
                    self.session.SHUTDOWN.wait(self.interval)

        threading.Thread(target=watch, daemon=True, name="model-availability").start()
