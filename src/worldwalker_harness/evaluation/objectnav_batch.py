import hashlib
import json
from pathlib import Path

from worldwalker_harness.simulators.objectnav.categories import OFFICIAL_CATEGORIES

MESH_CATEGORIES = OFFICIAL_CATEGORIES
CATEGORIES = MESH_CATEGORIES


def execution_order(rows, seed=20260927):
    if not rows or not all(
        r.get("dataset") == "objectnav"
        and r.get("split") == "train"
        and r.get("category") in MESH_CATEGORIES
        for r in rows
    ):
        return rows
    return sorted(
        rows,
        key=lambda r: (
            hashlib.sha256(f"objectnav-train-shuffle:{seed}:{r['logical_id']}".encode()).digest(),
            r["logical_id"],
        ),
    )


def validate_cpu_manifest(path):
    from worldwalker_harness.simulators.objectnav.catalog_io import read_catalog

    rows = read_catalog(path)
    if not rows:
        raise ValueError("CPU ObjectNav requires a nonempty mesh manifest")
    if any(
        row["category"] not in MESH_CATEGORIES or row.get("asset_type") != "mesh" for row in rows
    ):
        raise ValueError("CPU ObjectNav requires mesh categories only")
    for row in rows:
        for key in ("asset_path", "navmesh"):
            if not Path(row[key]).is_file():
                raise FileNotFoundError(row[key])
    return rows


def controller_environment(row, output, render_url):
    path = Path(output) / "episode.jsonl"
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n")
    from worldwalker_harness.simulators.objectnav.categories import backend_key

    return dict(
        DEMO_BACKEND=backend_key(row["category"]),
        OBJECTNAV_MANIFEST=str(path),
        OBJECTNAV_EPISODE=row["logical_id"],
        OBJECTNAV_RENDER_URL=render_url,
    )
