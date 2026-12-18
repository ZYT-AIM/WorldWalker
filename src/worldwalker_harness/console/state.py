import os
from worldwalker_harness.control import agent_tools as A

class StateMethods:

    def active_tool_profile(self):
        return A.get_tool_profile('primitive')

    def load_sysprompt(self):
        try:
            with open(self.SYSPROMPT_FILE, encoding='utf-8') as fh:
                text = fh.read().strip()
        except OSError:
            return ''
        self.CFG['sysprompt'] = text[:self.SYSPROMPT_MAX_CHARS]
        return self.CFG['sysprompt']

    def save_sysprompt(self, text):
        text = (text or '').strip()[:self.SYSPROMPT_MAX_CHARS]
        self.CFG['sysprompt'] = text
        try:
            os.makedirs(os.path.dirname(self.SYSPROMPT_FILE), exist_ok=True)
            if text:
                with open(self.SYSPROMPT_FILE, 'w', encoding='utf-8') as fh:
                    fh.write(text)
            elif os.path.exists(self.SYSPROMPT_FILE):
                os.remove(self.SYSPROMPT_FILE)
            return (text, '')
        except OSError as exc:
            return (text, str(exc))

    def set_state(self, **kw):
        with self.LOCK:
            self.STATE.update(kw)

    def push_event(self, t, **kw):
        with self.LOCK:
            kw['t'] = t
            kw['i'] = self.EV_NEXT
            self.EV_NEXT += 1
            self.EVENTS.append(kw)
            if self.EVENTS[0]['i'] > self.EV_MIN:
                self.EV_MIN = self.EVENTS[0]['i']

    def clear_events(self):
        with self.LOCK:
            self.EVENTS.clear()
            self.EV_MIN = self.EV_NEXT
            self.DEBUG_REQUESTS.clear()
            self.DEBUG_REQUEST_ORDER.clear()
            self.DEBUG_IMAGES.clear()
            self.DEBUG_IMAGE_ORDER.clear()
            self.DEBUG_IMAGE_OBJECTS.clear()

    def interrupted(self):
        return self.CMD['stop'] or self.CMD['switch'] is not None or self.CMD['reset']
