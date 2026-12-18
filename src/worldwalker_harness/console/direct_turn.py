"""Parse a standalone Chinese turn instruction for the interactive console."""

import re
import unicodedata

from worldwalker_harness.control.agent_tools import MIN_TURN_DEG


_TURN = re.compile(
    r"(?:请\s*)?(?:原地\s*)?(?:向\s*|往\s*)?([左右])\s*(?:旋\s*)?转\s*"
    r"([+-]?[0-9]+(?:\.[0-9]+)?)\s*(?:度|°)\s*[。.!！]?"
)
_MAX_ROTATION_DEG = 360.0


def parse_direct_turn(instruction):
    match = _TURN.fullmatch(unicodedata.normalize("NFKC", instruction).strip())
    if match is None:
        return None
    direction, angle = match.groups()
    degrees = float(angle)
    if not MIN_TURN_DEG <= degrees <= _MAX_ROTATION_DEG:
        raise ValueError(f"原地转向需在 {MIN_TURN_DEG:g}–{_MAX_ROTATION_DEG:g} 度之间")
    return ("left" if direction == "左" else "right"), degrees
