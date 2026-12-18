"""Read an ObjectNav catalog or the current controller episode."""

import gzip
import hashlib
import json
import os
from pathlib import Path

from .categories import OFFICIAL_CATEGORIES
from .official import FORMAT, catalog_rows


def load_catalog(path):
    path = Path(path)
    raw = path.read_bytes()
    lock_path = path.with_suffix(".lock.json")
    if not lock_path.is_file():
        lock_path = path.with_name("catalog.lock.json")
    lock = json.loads(lock_path.read_text())
    if hashlib.sha256(raw).hexdigest() != lock["catalog_sha256"]:
        raise ValueError("ObjectNav catalog hash mismatch")
    catalog = json.loads(raw)
    if catalog.get("format") != FORMAT:
        raise ValueError("Expected an official ObjectNav catalog")
    catalog["datasets"] = {k: v for k, v in catalog["datasets"].items() if k in OFFICIAL_CATEGORIES}
    return catalog


def read_catalog(path, category=None):
    path = Path(path)
    if path.suffix == ".json":
        return catalog_rows(
            load_catalog(path),
            category=category or os.environ.get("OBJECTNAV_DATASET"),
            split=os.environ.get("OBJECTNAV_SPLIT"),
        )
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]
