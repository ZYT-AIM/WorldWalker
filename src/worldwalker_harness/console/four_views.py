"""On-demand four-view observations and same-frame point selection."""
import base64
from functools import partial
import threading

from worldwalker_harness.control.visual_navigation.targets import depth_image, parse_point_2d, project_camera_point
from worldwalker_harness.simulators.four_views import HFOV, VIEWS, VIEW_SETTINGS, TOOL_VIEW_SETTINGS

SOURCE_KEYS = ("scene", "episode_id", "seq", "episode_generation")


class FourViews:
    def __init__(self, session):
        self.session = session
        self.enabled = False
        self.render_lock = threading.Lock()
        self.source = None
        self.capture = None
        self.target = None
        self.images = {}
        self.depths = {}
        self.preview_seq = 0
        self.preview_capture = None
        self.preview_target = None
        self.preview_frames = {}

    def publish(self, capture, target=None):
        """Called under the frame condition lock with the new frame identity."""
        self.source = {key: self.session.STATE[key] for key in SOURCE_KEYS}
        self.capture = capture
        self.target = target
        self.images.clear()
        self.depths.clear()
        self.publish_preview(capture, target)

    def publish_preview(self, capture, target=None):
        self.preview_seq += 1
        self.preview_capture = capture
        self.preview_target = target

    def _render(self, capture, setting, *, depth_required, target=None):
        images, depths = [], {}
        for view in VIEW_SETTINGS[setting]:
            projector = None
            if target is not None:
                marker, (position, heading) = target
                project = partial(project_camera_point, position=position,
                                  heading=heading + VIEWS[view], hfov=HFOV)
                if self.session.visual_target_projection(project, marker, (640, 480)) is not None:
                    projector = project
            obs = capture(view) if depth_required else capture(view, want_depth=projector is not None)
            image = self.session.observation_image(obs)
            if depth_required:
                depth = depth_image(obs)
                if image.size != (depth.shape[1], depth.shape[0]):
                    raise ValueError("多视角 RGB 与深度尺寸不一致")
                depths[view] = depth
            if projector is not None:
                image = self.session.visual_target_frame(None, obs, image, marker, project=projector)
            jpg = self.session.jpg_bytes(image)
            images.append({"view": view, "image_data": "data:image/jpeg;base64,"
                           + base64.b64encode(jpg).decode("ascii")})
        return images, depths

    def preview(self, after, setting):
        """Wait for a display pose. Movement can advance while its RGB is rendered."""
        session = self.session
        with session.FRAME_CV:
            session.FRAME_CV.wait_for(lambda: self.preview_seq != after, timeout=2)
            if self.preview_seq == after:
                return {"ok": True}
        with self.render_lock:
            with session.LOCK:
                seq, source, capture = self.preview_seq, self.source, self.preview_capture
                target = self.preview_target
                if capture is None:
                    raise ValueError("当前场景未提供多视角 RGB-D")
                cached = self.preview_frames.get(setting)
                if (cached and cached["cursor"] != after
                        and (after < cached["cursor"] or after > seq)
                        and cached["source"]["episode_generation"] == source["episode_generation"]):
                    return cached
                selectable = capture is self.capture
                images = self.images.get(setting) if selectable and target is None else None
            if images is None:
                images, _ = self._render(capture, setting, depth_required=False, target=target)
            with session.LOCK:
                if any(session.STATE[key] != source[key] for key in SOURCE_KEYS if key != "seq"):
                    raise ValueError("场景或回合已切换")
                frame = {"ok": True, "cursor": seq, "source": source,
                         "selectable": selectable, "hfov": HFOV, "views": images}
                self.preview_frames[setting] = frame
                return frame

    def snapshot(self, setting):
        if setting == "single-view":
            # Use the regular camera's clean frame and token, without a second render.
            with self.session.LOCK:
                data = self.session.STATE["frame_jpg"]
                source = {key: self.session.CURRENT_FRAME[key] for key in SOURCE_KEYS}
                if data is None or any(self.session.STATE[key] != value for key, value in source.items()):
                    raise ValueError("当前前视画面尚未就绪，请重试")
            return {"ok": True, "source": source, "views": [{
                "view": "front", "image_data": "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii"),
            }]}
        with self.render_lock:
            with self.session.LOCK:
                source, capture = self.source, self.capture
                images = self.images.get(setting)
                if source is not None and any(self.session.STATE[key] != value for key, value in source.items()):
                    raise ValueError("当前画面正在更新，请重试")
            if capture is None:
                raise ValueError("当前场景未提供多视角 RGB-D")
            if images is None:
                images, depths = self._render(capture, setting, depth_required=True)
                with self.session.LOCK:
                    if (self.source is not source
                            or any(self.session.STATE[key] != value for key, value in source.items())):
                        raise ValueError("渲染期间画面已更新，请重试")
                    self.images[setting], self.depths[setting] = images, depths
            return {"ok": True, "source": source, "hfov": HFOV, "views": images}

    def queue_point(self, q):
        setting = q.get("setting", [""])[0]
        view = q.get("view", [""])[0]
        if view not in TOOL_VIEW_SETTINGS.get(setting, ()):
            raise ValueError("所选视角不适用于当前模式")
        point = parse_point_2d([q.get(k, [""])[0] for k in ("x", "y")])
        if any(not x.is_integer() for x in point):
            raise ValueError("point 坐标必须是 0~1000 的整数")
        instruction = q.get("instruction", ["移动到指定视角的视觉点。"])[0].strip()
        if not instruction or len(instruction) > 120:
            raise ValueError("instruction 必须为 1~120 个字符")
        session = self.session
        with session.LOCK:
            current = {key: session.STATE[key] for key in SOURCE_KEYS}
            single = setting == "single-view"
            if (any(q.get(key, [""])[0] != str(value) for key, value in current.items())
                    or (single and any(session.CURRENT_FRAME[key] != value for key, value in current.items()))
                    or (not single and (self.source != current or setting not in self.depths))):
                raise ValueError("观察已过期，请重新观察")
            if session.STATE["status"] in ("running", "loading") or session.CMD["point_move"] is not None:
                raise ValueError("已有移动正在执行或等待")
            request = {
                "source": tuple(current[key] for key in SOURCE_KEYS[:3]),
                "episode_generation": current["episode_generation"],
                "point": point,
                "instruction": instruction,
            }
            if not single:
                request.update(view_depth=self.depths[setting][view], view_yaw=VIEWS[view])
            session.CMD["point_move"] = request

    def reference_image(self, view, source, setting):
        with self.session.LOCK:
            if (not isinstance(source, dict) or setting not in self.images or self.source != source
                    or any(self.session.STATE[key] != source[key] for key in SOURCE_KEYS)):
                raise ValueError("多视角观察已过期，请重新观察")
            for image in self.images[setting]:
                if image["view"] == view:
                    return image["image_data"]
        raise ValueError("所选视角不适用于当前模式")
