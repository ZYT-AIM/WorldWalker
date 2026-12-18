"""Reference operations owned by a navigation session."""

import os
import io
import base64
import binascii
import math
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from worldwalker_harness.control import visual_navigation_tools as VNT


class ReferenceMethods:
    @staticmethod
    def episode_reference_path(episode):
        row = getattr(episode, "record", None) or {}
        return row.get("reference_image")

    def prepare_episode_prompt(self, terminal, payload):
        with self.LOCK:
            keys = ("scene", "episode_id", "episode_generation")
            identity = tuple(self.STATE[key] for key in keys)
            if any(key in payload and payload[key] != value for key, value in zip(keys, identity)):
                raise ValueError("回合已切换，请重新准备指令")
            text = (payload.get("instruction") or "").strip() or self.STATE["instruction"]
            episode = getattr(self.ACTIVE.get("env"), "current_episode", None)
            source = self.episode_reference_path(episode)
            if not source:
                return text
            if (episode.scene, str(episode.episode_id)) != identity[:2]:
                raise ValueError("回合正在切换，请重新准备指令")
            return terminal.prepare_reference_prompt(source, text)

    def react_reference_snapshot(self):
        """Return a detached ``(image, metadata)`` pair for one ReAct run."""
        with self.LOCK:
            image = self.REACT_REFERENCE["image"]
            return (
                image.copy() if image is not None else None,
                dict(self.STATE["react_reference"]),
            )

    def clear_react_reference(self, only_kind=None):
        """Clear the shared reference, optionally only when it is one kind."""
        with self.LOCK:
            current = self.STATE["react_reference"]
            if only_kind and current.get("kind") != only_kind:
                return False
            version = int(current.get("version") or 0) + 1
            self.REACT_REFERENCE["image"] = None
            self.STATE["react_reference"] = {
                "active": False,
                "kind": "",
                "name": "",
                "point": None,
                "bbox": None,
                "version": version,
            }
        return True

    def _store_react_reference(
        self, image, kind, name="", point=None, bbox=None, source=None
    ):
        with self.LOCK:
            version = int(self.STATE["react_reference"].get("version") or 0) + 1
            meta = {
                "active": True,
                "kind": kind,
                "name": name,
                "point": point,
                "bbox": bbox,
                "version": version,
            }
            if source:
                meta.update(source)
            self.REACT_REFERENCE["image"] = image.copy()
            self.STATE["react_reference"] = meta
            return dict(meta)

    def load_episode_reference(self, episode):
        """Replace an automatic reference when the selected episode changes."""
        with self.LOCK:
            previous = dict(self.STATE["react_reference"])
        path = self.episode_reference_path(episode)
        if path:
            with Image.open(path) as image:
                reference = image.convert("RGB")
            self._store_react_reference(reference, "upload", name="任务参考图",
                                        source={"episode_reference": True})
        elif previous.get("episode_reference"):
            self.clear_react_reference()
        return bool(path)

    def _uploaded_reference(self, value):
        if not isinstance(value, str) or not value:
            raise ValueError("缺少 image_data")
        encoded = (
            value.split(",", 1)[1]
            if value.startswith("data:") and "," in value
            else value
        )
        try:
            raw = base64.b64decode(encoded, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise ValueError("图片不是有效的 base64") from exc
        if not raw or len(raw) > self.MAX_REFERENCE_IMAGE_BYTES:
            raise ValueError("图片必须大于 0 且不超过 8 MB")
        try:
            with Image.open(io.BytesIO(raw)) as opened:
                if opened.width * opened.height > self.MAX_REFERENCE_PIXELS:
                    raise ValueError("图片像素数不能超过 1600 万")
                opened.load()
                image = ImageOps.exif_transpose(opened).convert("RGB")
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("无法解码图片，仅支持 Pillow 可读取的图片格式") from exc
        return image

    def set_react_reference(self, payload):
        """Apply one UI/API reference request and return JSON-safe metadata.

        ``upload`` keeps an arbitrary image as an extra first-turn reference.
        ``point`` and ``bbox`` use 0-to-1000 normalized coordinates and draw on a
        snapshot of the current simulator frame. ``clear`` removes any kind.
        """
        if not isinstance(payload, dict):
            raise ValueError("请求体必须是 JSON object")
        kind = str(payload.get("kind") or "").strip().lower()
        if kind == "clear":
            self.clear_react_reference()
            with self.LOCK:
                return dict(self.STATE["react_reference"])
        if kind == "upload":
            image = self._uploaded_reference(payload.get("image_data"))
            name = os.path.basename(str(payload.get("name") or "参考图"))[:120]
            return self._store_react_reference(image, "upload", name=name)
        if kind not in ("point", "bbox"):
            raise ValueError("kind 必须是 upload、point、bbox 或 clear")

        field = "point" if kind == "point" else "bbox"
        expected = 2 if kind == "point" else 4
        raw_coords = payload.get(field)
        if not isinstance(raw_coords, (list, tuple)) or len(raw_coords) != expected:
            shape = "[x,y]" if kind == "point" else "[x1,y1,x2,y2]"
            raise ValueError(f"{field} 必须是 {shape}")
        try:
            coords = [float(v) for v in raw_coords]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field} 坐标必须是数字") from exc
        valid = all(
            math.isfinite(v) and v.is_integer() and 0 <= v <= 1000 for v in coords
        )
        if kind == "bbox" and valid:
            valid = coords[0] < coords[2] and coords[1] < coords[3]
        if not valid and kind == "point":
            raise ValueError("point 必须是两个 0 到 1000 的归一化整数 [x,y]")
        if not valid:
            raise ValueError("bbox 必须是整数并满足 0≤x1<x2≤1000 且 0≤y1<y2≤1000")
        coords = [int(v) for v in coords]
        with self.LOCK:
            frame = self.CURRENT_FRAME["image"]
            image = frame.copy() if frame is not None else None
            depth = self.CURRENT_FRAME["depth"]
            depth = depth.copy() if depth is not None else None
            source = {
                key: self.CURRENT_FRAME[key] for key in ("scene", "episode_id", "seq")
            }
        if image is None:
            raise ValueError("当前还没有可标注的第一视角画面")

        # A drawn point/bbox carries the atomic snapshot token returned by
        # /frame-snapshot.  Rejecting a stale token is essential: otherwise a box
        # drawn on frame A is silently painted at the same coordinates on frame B
        # if the simulator moves before the user presses Start.  API callers that
        # type coordinates without opening the picker may omit the token and target
        # the current frame, preserving the existing API.
        requested = payload.get("source")
        view = payload.get("view")
        if kind == "bbox" and view is not None:
            image = self._uploaded_reference(self.FOUR_VIEWS.reference_image(view, requested, payload.get("setting", "")))
            source["view"] = view
        if requested is not None:
            if not isinstance(requested, dict):
                raise ValueError(f"{field} source 必须是 frame snapshot object")
            try:
                requested_seq = int(requested.get("seq"))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{field} source 缺少有效 seq") from exc
            same_source = (
                requested_seq == source["seq"]
                and str(requested.get("scene", "")) == str(source["scene"])
                and str(requested.get("episode_id", "")) == str(source["episode_id"])
            )
            if not same_source:
                raise ValueError("标记所依据的画面已经变化，请重新观察后标记")
        if kind == "point":
            if depth is None:
                raise ValueError("point 缺少同帧 metric depth")
            try:
                VNT.point_sample({"rgb": np.asarray(image), "depth": depth}, coords)
            except (TypeError, ValueError):
                self.show_invalid_point(coords, seconds=2.0)
                raise
            # Never attach a point sampled from a frame that moved concurrently.
            with self.LOCK:
                current_source = {
                    key: self.CURRENT_FRAME[key]
                    for key in ("scene", "episode_id", "seq")
                }
            if current_source != source:
                raise ValueError("标记采样期间画面已经变化，请重新观察后选点")
        w, h = image.size
        draw = ImageDraw.Draw(image)
        width = max(3, min(w, h) // 100)
        if kind == "point":
            u = round(coords[0] * (w - 1) / 1000)
            v = round(coords[1] * (h - 1) / 1000)
            radius = max(8, min(w, h) // 40)
            draw.ellipse(
                (u - radius, v - radius, u + radius, v + radius),
                outline=(255, 32, 32),
                width=width,
            )
            draw.line((u - radius, v, u + radius, v), fill=(255, 32, 32), width=width)
            draw.line((u, v - radius, u, v + radius), fill=(255, 32, 32), width=width)
            return self._store_react_reference(
                image, "point", name="归一化视觉点", point=coords, source=source
            )
        xy = [
            round(coords[0] * (w - 1) / 1000),
            round(coords[1] * (h - 1) / 1000),
            round(coords[2] * (w - 1) / 1000),
            round(coords[3] * (h - 1) / 1000),
        ]
        draw.rectangle(xy, outline=(255, 0, 0), width=width)
        return self._store_react_reference(
            image, "bbox", name="归一化 bbox", bbox=coords, source=source
        )

    def react_reference_jpeg(self):
        image, _ = self.react_reference_snapshot()
        return self.jpg_bytes(image, q=92) if image is not None else None

    def frame_snapshot_payload(self):
        """Return one atomic, JSON-safe picker snapshot and its source token."""
        with self.LOCK:
            data = self.STATE["frame_jpg"]
            size = list(self.STATE["frame_size"])
            source = {
                key: self.CURRENT_FRAME[key] for key in ("scene", "episode_id", "seq")
            }
        if data is None:
            raise ValueError("当前还没有第一视角画面")
        return {
            "ok": True,
            "image_data": "data:image/jpeg;base64," + base64.b64encode(data).decode(),
            "width": size[0],
            "height": size[1],
            "source": source,
        }

    def map_snapshot_payload(self):
        """Return one atomic tool-map image with matching compass metadata."""
        with self.LOCK:
            data = self.STATE["tool_map_jpg"]
            heading = float(self.STATE["map_heading_deg"])
            scene_name = (
                self.STATE["scene_name"]
                or self.STATE["scene_title"]
                or self.STATE["scene"]
            )
            map_seq = self.STATE["map_seq"]
        if data is None:
            raise ValueError("当前还没有俯视地图")
        return {
            "ok": True,
            "image_data": "data:image/jpeg;base64," + base64.b64encode(data).decode(),
            "scene_name": scene_name,
            "map_heading_deg": heading,
            "map_seq": map_seq,
        }
