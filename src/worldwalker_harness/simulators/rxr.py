import gzip
import json
import os
from pathlib import Path

from worldwalker_harness.paths import VLN_DATA


SPLIT = os.environ.get("RXR_SPLIT", "val_unseen")
ROLES = os.environ.get("RXR_ROLES", "guide")
DATA_PATH = os.environ.get(
    "RXR_DATA_PATH", str(VLN_DATA / "datasets/rxr/{split}/{split}_{role}.json.gz"))
SCENES_DIR = os.environ.get("RXR_SCENES_DIR", str(VLN_DATA / "scene_datasets"))
LANGUAGES = os.environ.get("RXR_LANGUAGES", "en,en-US,en-IN")
PREFIX = "rxr-"


def _csv(spec):
    return [s.strip() for s in spec.split(",") if s.strip()]


def _mp3d_id(episode):
    return episode.scene_id.split("/")[-2]


def load_episodes(split=None, languages=None, roles=None,
                  prefix=PREFIX):
    from habitat.tasks.nav.nav import NavigationGoal
    from habitat.tasks.vln.vln import InstructionData, VLNEpisode

    split = split or SPLIT
    selected_roles = _csv(roles or ROLES)
    if selected_roles == ["*"]:
        selected_roles = ["guide", "follower"]
    wanted = set(_csv(languages or LANGUAGES)) or {"*"}
    episodes = []
    for role in selected_roles:
        if role not in ("guide", "follower"):
            raise ValueError("Unknown RxR role: " + role)
        with gzip.open(DATA_PATH.format(split=split, role=role), "rt", encoding="utf-8") as stream:
            rows = json.load(stream)["episodes"]
        for row in rows:
            annotation = row["instruction"]
            if "*" not in wanted and annotation.get("language", "en") not in wanted:
                continue
            scene = Path(row["scene_id"].removeprefix("data/scene_datasets/"))
            if scene.is_absolute() or ".." in scene.parts:
                raise ValueError("Expected relative MP3D scene path")
            instruction = InstructionData(annotation["instruction_text"], annotation.get("instruction_tokens"))
            instruction.language = annotation.get("language")
            episodes.append(VLNEpisode(
                episode_id=str(row["episode_id"]), scene_id=str(Path(SCENES_DIR) / scene),
                start_position=row["start_position"], start_rotation=row["start_rotation"],
                instruction=instruction, trajectory_id=row.get("trajectory_id", row["episode_id"]),
                reference_path=row.get("reference_path") or [], info=row.get("info") or {},
                goals=[NavigationGoal(**goal) for goal in row.get("goals") or []],
            ))

    have, missing = [], set()
    meshes = {path: os.path.isfile(path) for path in
              {ep.scene_id for ep in episodes}}
    for ep in episodes:
        if meshes[ep.scene_id]:
            have.append(ep)
        else:
            missing.add(_mp3d_id(ep))

    by_scene = {}
    for ep in have:
        by_scene.setdefault(_mp3d_id(ep), []).append(ep)

    out = []
    for scene, eps in sorted(by_scene.items()):
        eps.sort(key=lambda e: int(e.episode_id) if str(e.episode_id).isdigit()
                 else str(e.episode_id))
        for ep in eps:
            ep.scene = prefix + scene
            out.append(ep)
    return out, sorted(missing)


class SharedSimEnv:

    def __init__(self, env, episodes):
        self._env = env
        self.episodes = list(episodes)

    def __getattr__(self, name):
        if name == "_env":
            raise AttributeError(name)
        return getattr(self._env, name)

    def __setattr__(self, name, value):
        if name in ("_env", "episodes"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._env, name, value)
