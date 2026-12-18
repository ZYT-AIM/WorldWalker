import math
import os

VIEWS = {"front": 0, "left": -90, "back": 180, "right": 90}
VIEW_SETTINGS = {
    "three-view": ("front", "left", "right"),
    "four-view": tuple(VIEWS),
}
TOOL_VIEW_SETTINGS = {"single-view": ("front",), **VIEW_SETTINGS}
HFOV = 90.0
VIEW_RENDER_TIMEOUT = 25.0
BATCH_FRONT_RENDER_TIMEOUT = 120.0
BATCH_SNAPSHOT_TIMEOUT = BATCH_FRONT_RENDER_TIMEOUT + len(VIEWS) * VIEW_RENDER_TIMEOUT + 15.0


def capture_rotated(position, rotation, render):
    import quaternion
    position = position.tolist()
    batch = os.environ.get("VLN_BATCH_TOOL_SETTING") in VIEW_SETTINGS

    def capture(view, *, want_depth=True):
        q = quaternion.from_rotation_vector([0, -math.radians(VIEWS[view]), 0]) * rotation
        timeout = BATCH_FRONT_RENDER_TIMEOUT if batch and view == "front" else VIEW_RENDER_TIMEOUT
        return render(position, [float(q.x), float(q.y), float(q.z), float(q.w)], want_depth, timeout)

    return capture


def validate_snapshot(snapshot, setting, frame_source, generation):
    """Verify view order, camera and frame identity before starting an episode."""
    expected = TOOL_VIEW_SETTINGS[setting]
    source = snapshot.get("source") or {}
    images = snapshot.get("views") or []
    if (
        not snapshot.get("ok")
        or any(source.get(key) != frame_source[key] for key in ("scene", "episode_id", "seq"))
        or source.get("episode_generation") != generation
        or (setting in VIEW_SETTINGS and snapshot.get("hfov") != HFOV)
        or tuple(item.get("view") for item in images) != expected
        or any(not item.get("image_data", "").startswith("data:image/jpeg;base64,") for item in images)
    ):
        raise RuntimeError(f"Invalid controller observation for {setting}")
