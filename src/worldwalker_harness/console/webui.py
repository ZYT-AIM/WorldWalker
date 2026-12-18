import os
from worldwalker_harness import paths

WEB_DIR = str(paths.WEB)
CTYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
    ".ttf": "font/ttf",
}


def static(rel):
    rel = (rel or "").lstrip("/")
    if not rel:
        return None
    path = os.path.realpath(os.path.join(WEB_DIR, rel))
    root = os.path.realpath(WEB_DIR)
    if path != root and (not path.startswith(root + os.sep)):
        return None
    if path.startswith(os.path.join(root, "test") + os.sep):
        return None
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        body = f.read()
    ctype = CTYPES.get(os.path.splitext(path)[1].lower(), "application/octet-stream")
    return (body, ctype)


def page():
    got = static("index.html")
    if got is None:
        return "<h1>src/web/index.html is missing</h1>"
    return got[0]


def config(
    scenes,
    cur_scene,
    scene_eps,
    *,
    modes=(),
    cur_mode="",
    models=(),
    cur_model="",
    maxtools=10,
    maxtools_min=1,
    maxtools_max=500,
    asset_sets=(),
    scene_titles=None,
    hold_speed=1.0,
    hold_turn=45.0,
    episode_dimensions=None,
    cur_dimension="",
    episode_languages=None,
    scene_labels=None,
):
    titles = scene_titles or {}

    def label_of(s):
        ttl = titles.get(s)
        n = len(scene_eps.get(s, ()))
        label = (scene_labels or {}).get(s) or ("%s · %s" % (ttl, s) if ttl and ttl != s else s)
        return label + (" (%d)" % n if n > 1 else "")

    def model_item(entry):
        key, label, desc, is_fm = entry
        return {"key": key, "label": label, "desc": desc, "fm": bool(is_fm)}

    sets = list(asset_sets) or [("all", "全部场景", "", list(scenes))]
    scene_set = {s: key for key, _, _, scs in sets for s in scs}
    ep_dims = episode_dimensions or {}
    canonical_dims = ["perception", "grounding", "planning", "recovery", "execution"]
    present_dims = {dim for by_episode in ep_dims.values() for dim in by_episode.values()}
    dimensions = [dim for dim in canonical_dims if dim in present_dims]
    dimensions += sorted(present_dims.difference(dimensions))
    dim_counts = {
        dim: sum((value == dim for by_episode in ep_dims.values() for value in by_episode.values()))
        for dim in dimensions
    }
    return {
        "assets": [
            {"key": key, "label": lbl, "desc": desc, "scenes": [[s, label_of(s)] for s in scs]}
            for key, lbl, desc, scs in sets
        ],
        "scene_of": scene_set,
        "episodes": scene_eps,
        "episode_languages": episode_languages or {},
        "episode_dimensions": ep_dims,
        "dimension_label": "课程阶段"
        if dimensions and all((dim in ("p0", "p1", "p2") for dim in dimensions))
        else "能力维度",
        "capability_dimensions": [
            {"key": dim, "label": dim.title(), "count": dim_counts[dim]} for dim in dimensions
        ],
        "modes": [{"key": k, "label": l, "desc": d} for k, l, d in modes],
        "models": [model_item(entry) for entry in models],
        "cur": {
            "set": scene_set.get(cur_scene, sets[0][0]),
            "scene": cur_scene,
            "mode": cur_mode,
            "model": cur_model,
            "maxtools": int(maxtools),
            "capability": cur_dimension,
        },
        "maxtools": {"min": int(maxtools_min), "max": int(maxtools_max)},
        "hold": {"speed": float(hold_speed), "turn": float(hold_turn)},
    }
