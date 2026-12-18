"""从本地标注读取完整的导航验证集。"""

import gzip
import hashlib
from itertools import zip_longest
import json

from worldwalker_harness.paths import VLN_DATA
from worldwalker_harness.simulators.objectnav.catalog_io import load_catalog
from worldwalker_harness.simulators.objectnav.official import iter_episodes

EXPECTED = {"r2r": 1839, "rxr": 3669, "hm3d_v2": 1000, "hm3d_ovon": 3000}
OBJECTNAV = ("hm3d_v2", "hm3d_ovon")
JOINT = "r2r,rxr,objectnav"
DATASETS = ("r2r", "rxr", "r2r,rxr", "rxr,r2r", *OBJECTNAV, "objectnav", JOINT)


def vln_rows(dataset, split="val_unseen"):
    filename = split + ("_guide" if dataset == "rxr" else "") + ".json.gz"
    path = VLN_DATA / "datasets" / dataset / split / filename
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        episodes = json.load(stream)["episodes"]
    seen = set()
    for ep in episodes:
        instruction = ep["instruction"]
        language = instruction.get("language", "en")
        if dataset == "rxr" and language not in ("en", "en-US", "en-IN"):
            continue
        identity = str(ep["episode_id"])
        if identity in seen:
            raise ValueError(f"Duplicate {dataset} episode {identity}")
        seen.add(identity)
        row = dict(
            dataset=dataset,
            split=split,
            role="guide",
            language=language,
            scene=ep["scene_id"].split("/")[-2],
            episode_id=identity,
            seed=0,
            instruction=instruction["instruction_text"],
            source_file=str(path),
        )
        row["logical_id"] = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()[
            :20
        ]
        yield row


def full_validation(datasets, catalog_path=None):
    if datasets not in DATASETS:
        raise ValueError(f"Unknown navigation datasets: {datasets}")
    names = datasets.replace("objectnav", ",".join(OBJECTNAV)).split(",")
    needs_catalog = any(name in OBJECTNAV for name in names)
    if bool(catalog_path) != needs_catalog:
        raise ValueError("Supply the ObjectNav catalog only for runs that include ObjectNav")
    catalog = load_catalog(catalog_path) if needs_catalog else None
    pools = []
    for name in names:
        if name in OBJECTNAV:
            split = "val" if name == "hm3d_v2" else "val_unseen"
            rows = list(iter_episodes(catalog, name, split))
        else:
            rows = list(vln_rows(name))
        if len(rows) != EXPECTED[name]:
            raise ValueError(
                f"{name} requires {EXPECTED[name]} validation episodes, got {len(rows)}"
            )
        pools.append(rows)
    rows = [row for wave in zip_longest(*pools) for row in wave if row is not None]
    if len({row["logical_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate validation episode")
    return rows
