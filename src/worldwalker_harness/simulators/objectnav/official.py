from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path

FORMAT = "habitat-objectnav-official-v1"


@lru_cache(maxsize=2)
def read_shard(path, expected_sha256):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("official ObjectNav shard hash mismatch: " + path)
    return json.loads(gzip.decompress(raw))


def goal_objects(row):
    ref = row["official_episode"]
    data = read_shard(ref["path"], ref["sha256"])
    episode = data["episodes"][ref["index"]]
    if (
        str(episode["episode_id"]) != ref["episode_id"]
        or episode["object_category"] != row["target_label"]
    ):
        raise ValueError("official ObjectNav episode identity mismatch")
    basename = Path(episode["scene_id"]).name
    primary = basename + "_" + episode["object_category"]
    goals = data["goals_by_category"].get(primary)
    if not goals:
        raise ValueError("official ObjectNav primary goal set missing")
    goals = list(goals)
    for category in episode.get("children_object_categories") or []:
        goals.extend(data["goals_by_category"].get(basename + "_" + category, []))
    return goals


def goal_viewpoints(row):
    import numpy as np

    points = np.asarray(
        [v["agent_state"]["position"] for g in goal_objects(row) for v in g.get("view_points", [])],
        dtype=np.float32,
    )
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError("official ObjectNav has no valid complete viewpoint set")
    return points


def episode_row(catalog, dataset, split, shard, index):
    spec = catalog["datasets"][dataset]
    data = read_shard(shard["path"], shard["sha256"])
    episode = data["episodes"][index]
    profile = spec["profile"]
    source_scene = episode["scene_id"].removeprefix("data/scene_datasets/")
    asset = Path(catalog["scene_root"]) / source_scene
    scene = f"objectnav-{dataset}-{split}-{Path(source_scene).stem}"
    identity = json.dumps([dataset, split, shard["sha256"], index], separators=(",", ":"))
    logical = hashlib.sha256(identity.encode()).hexdigest()[:24]
    render_identity = hashlib.sha256(
        json.dumps([dataset, split, source_scene]).encode()
    ).hexdigest()[:24]
    return dict(
        dataset="objectnav",
        category=dataset,
        split=split,
        role="guide" if split == "train" else "eval",
        language="en",
        seed=0,
        logical_id=logical,
        episode_id=str(index),
        source_episode_id=str(episode["episode_id"]),
        source_scene=source_scene,
        scene=scene,
        instruction="Go to the " + episode["object_category"] + ".",
        target_label=episode["object_category"],
        start_position=episode["start_position"],
        start_rotation=episode["start_rotation"],
        asset_type="mesh",
        asset_path=str(asset),
        navmesh=str(
            asset.with_suffix("." + profile.get("navmesh_suffix", profile["body"]) + ".navmesh")
        ),
        camera=profile["camera"],
        agent=profile["agent"],
        forward_step_m=profile["forward_step_m"],
        turn_angle_deg=profile["turn_angle_deg"],
        scoring="official_category_viewpoints",
        success_distance_m=profile["success_distance_m"],
        render_asset_id=render_identity,
        official_episode=dict(
            path=shard["path"],
            sha256=shard["sha256"],
            index=index,
            episode_id=str(episode["episode_id"]),
        ),
    )


def catalog_rows(catalog, category=None, split=None):
    if catalog.get("format") != FORMAT:
        raise ValueError("not an official ObjectNav catalog")
    if category and category not in catalog["datasets"]:
        raise ValueError("unknown official ObjectNav dataset: " + category)
    rows = []
    for dataset, spec in catalog["datasets"].items():
        if category and dataset != category:
            continue
        expected = "val" if dataset == "hm3d_v2" else "val_unseen"
        selected = split or expected
        if selected not in spec["splits"]:
            raise ValueError("official ObjectNav split unavailable: " + dataset + "/" + selected)
        if selected != expected:
            raise ValueError("Expected an ObjectNav validation split")
        rows.extend(iter_episodes(catalog, dataset, selected))
    return rows


def iter_episodes(catalog, dataset, split):
    spec = catalog["datasets"][dataset]["splits"][split]
    if sum(shard["episodes"] for shard in spec["shards"]) != spec["episodes"]:
        raise ValueError("ObjectNav split count mismatch")
    for shard in spec["shards"]:
        episodes = read_shard(shard["path"], shard["sha256"])["episodes"]
        if len(episodes) != shard["episodes"]:
            raise ValueError("ObjectNav shard count mismatch")
        for index in range(len(episodes)):
            yield episode_row(catalog, dataset, split, shard, index)
