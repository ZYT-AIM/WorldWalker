import io
from functools import partial
import time
import math
import threading
import numpy as np
from PIL import Image, ImageDraw
from worldwalker_harness.control import visual_navigation_tools as VNT
from worldwalker_harness.control.visual_navigation.targets import camera_pose

class FramesMethods:

    def _draw_invalid_screen_point(self, image, point):
        image = image.convert('RGB').copy()
        w, h = image.size
        u = round(float(point[0]) * (w - 1) / 1000.0)
        v = round(float(point[1]) * (h - 1) / 1000.0)
        radius = max(10, min(w, h) // 28)
        width = max(4, min(w, h) // 80)
        draw = ImageDraw.Draw(image)
        halo = width + 4
        draw.ellipse((u - radius, v - radius, u + radius, v + radius), outline=(20, 20, 20), width=halo)
        draw.line((u - radius, v - radius, u + radius, v + radius), fill=(20, 20, 20), width=halo)
        draw.line((u - radius, v + radius, u + radius, v - radius), fill=(20, 20, 20), width=halo)
        draw.ellipse((u - radius, v - radius, u + radius, v + radius), outline=(255, 35, 35), width=width)
        draw.line((u - radius, v - radius, u + radius, v + radius), fill=(255, 35, 35), width=width)
        draw.line((u - radius, v + radius, u + radius, v - radius), fill=(255, 35, 35), width=width)
        return image

    def _display_with_transient_marker(self, base_jpg, point):
        if base_jpg is None or point is None:
            return base_jpg
        with Image.open(io.BytesIO(base_jpg)) as image:
            return self.jpg_bytes(self._draw_invalid_screen_point(image, point))

    def _clear_invalid_point(self, version):
        with self.FRAME_CV:
            if self.TRANSIENT_SCREEN_MARKER['version'] != version:
                return
            self.TRANSIENT_SCREEN_MARKER['version'] = version + 1
            self.TRANSIENT_SCREEN_MARKER['point'] = None
            self.TRANSIENT_SCREEN_MARKER['expires_at'] = 0.0
            self.STATE['display_frame_jpg'] = self.STATE['display_base_jpg'] or self.STATE['frame_jpg']
            self.STATE['display_seq'] += 1
            self.FRAME_CV.notify_all()

    def show_invalid_point(self, point, seconds=2.0):
        coords = VNT.parse_point_2d(point)
        with self.FRAME_CV:
            version = int(self.TRANSIENT_SCREEN_MARKER['version']) + 1
            self.TRANSIENT_SCREEN_MARKER.update(point=list(coords), expires_at=time.monotonic() + seconds, version=version)
            base = self.STATE['display_base_jpg'] or self.STATE['frame_jpg']
            self.STATE['display_frame_jpg'] = self._display_with_transient_marker(base, coords)
            self.STATE['display_seq'] += 1
            self.FRAME_CV.notify_all()
        timer = threading.Timer(max(0.0, float(seconds)), self._clear_invalid_point, args=(version,))
        timer.daemon = True
        timer.start()

    def publish_frame(self, image, frame_jpg, step_id, distance, map_jpg=None, tool_map_jpg=None, map_heading_deg=None, display_frame_jpg=None, depth=None, four_views=None, four_view_target=None):
        with self.FRAME_CV:
            seq = self.STATE['seq'] + 1
            display_base = display_frame_jpg or frame_jpg
            point = self.TRANSIENT_SCREEN_MARKER['point']
            if point is not None and time.monotonic() >= self.TRANSIENT_SCREEN_MARKER['expires_at']:
                point = None
                self.TRANSIENT_SCREEN_MARKER['version'] += 1
                self.TRANSIENT_SCREEN_MARKER['point'] = None
                self.TRANSIENT_SCREEN_MARKER['expires_at'] = 0.0
            self.STATE.update(frame_jpg=frame_jpg, display_base_jpg=display_base, frame_size=list(image.size), seq=seq, step=step_id, dist=distance)
            self.STATE['display_frame_jpg'] = self._display_with_transient_marker(display_base, point)
            self.STATE['display_seq'] += 1
            if map_jpg is not None:
                self.STATE['map_jpg'] = map_jpg
                self.STATE['tool_map_jpg'] = tool_map_jpg
                if map_heading_deg is not None:
                    self.STATE['map_heading_deg'] = float(map_heading_deg) % 360.0
                self.STATE['map_seq'] += 1
            self.CURRENT_FRAME.update(image=image.copy(), depth=np.asarray(depth, dtype=np.float32).copy() if depth is not None else None, scene=self.STATE['scene'], episode_id=self.STATE['episode_id'], seq=seq, episode_generation=self.STATE['episode_generation'])
            if self.FOUR_VIEWS.enabled:
                self.FOUR_VIEWS.publish(four_views, four_view_target)
            self.FRAME_TS.append(time.time())
            self.FRAME_CV.notify_all()

    def frame_rate(self):
        with self.LOCK:
            ts = list(self.FRAME_TS)
        if len(ts) < 2 or time.time() - ts[-1] > 1.0:
            return 0.0
        span = ts[-1] - ts[0]
        return round((len(ts) - 1) / span, 1) if span > 1e-06 else 0.0

    def jpg_bytes(self, img, q=85):
        b = io.BytesIO()
        img.convert('RGB').save(b, 'JPEG', quality=q)
        return b.getvalue()

    def observation_image(self, obs):
        rgb = obs['rgb']
        if isinstance(rgb, Image.Image):
            return rgb.convert('RGB').copy()
        return Image.fromarray(rgb).convert('RGB')

    def visual_tool_preview(self, obs, name, arguments):
        image = self.observation_image(obs)
        w, h = image.size
        draw = ImageDraw.Draw(image)
        width = max(3, min(w, h) // 100)
        if name == 'move_to_point':
            x, y = VNT.parse_point_2d(arguments.get('point_2d'))
            u = round(x * (w - 1) / 1000.0)
            v = round(y * (h - 1) / 1000.0)
            radius = max(8, min(w, h) // 40)
            draw.ellipse((u - radius, v - radius, u + radius, v + radius), outline=(255, 32, 32), width=width)
            draw.line((u - radius, v, u + radius, v), fill=(255, 32, 32), width=width)
            draw.line((u, v - radius, u, v + radius), fill=(255, 32, 32), width=width)
        elif name == 'move_to_bbox':
            box = VNT.parse_bbox_2d(arguments.get('bbox_2d'))
            xy = [round(box[0] * (w - 1) / 1000.0), round(box[1] * (h - 1) / 1000.0), round(box[2] * (w - 1) / 1000.0), round(box[3] * (h - 1) / 1000.0)]
            draw.rectangle(xy, outline=(255, 32, 32), width=width)
            u, v = (round((xy[0] + xy[2]) / 2.0), xy[3])
            radius = max(8, min(w, h) // 40)
            draw.ellipse((u - radius, v - radius, u + radius, v + radius), outline=(255, 210, 0), width=width)
            draw.line((u - radius, v, u + radius, v), fill=(255, 210, 0), width=width)
            draw.line((u, v - radius, u, v + radius), fill=(255, 210, 0), width=width)
        else:
            raise ValueError(f'{name} is not a visual localization tool')
        return self._debug_image(image)

    def set_active_visual_target(self, marker):
        with self.LOCK:
            self.ACTIVE_VISUAL_TARGET['marker'] = dict(marker) if marker else None

    def _marker_occluded(self, obs, projected_depth, u, v):
        depth = obs.get('depth') if isinstance(obs, dict) else None
        if depth is None:
            return False
        values = np.asarray(depth, dtype=np.float32).squeeze()
        if values.ndim != 2:
            return False
        row = int(np.clip(round(v), 0, values.shape[0] - 1))
        col = int(np.clip(round(u), 0, values.shape[1] - 1))
        radius = 2
        patch = values[max(0, row - radius):row + radius + 1, max(0, col - radius):col + radius + 1]
        valid = patch[np.isfinite(patch) & (patch > 0.0001)]
        return bool(valid.size and float(np.median(valid)) < projected_depth - 0.15)

    @staticmethod
    def visual_target_projection(project, marker, size):
        centre = project(marker['world_xyz'], size)
        if centre is None:
            return None
        u, v, _ = centre
        w, h = size
        margin = max(size) * 0.15
        if -margin <= u < w + margin and -margin <= v < h + margin:
            return centre
        return None

    def visual_target_frame(self, env, obs, image, marker=None, *, project=None):
        if marker is None:
            with self.LOCK:
                current = self.ACTIVE_VISUAL_TARGET['marker']
                marker = dict(current) if current else None
        if not marker or not marker.get('world_xyz'):
            return image
        if project is None:
            project = partial(VNT.project_world_point, env)
        target = tuple((float(x) for x in marker['world_xyz']))
        centre = self.visual_target_projection(project, marker, image.size)
        if centre is None:
            return image
        u, v, forward = centre
        w, h = image.size
        occluded = self._marker_occluded(obs, forward, u, v)
        colour = (255, 195, 0) if marker.get('kind') == 'bbox' else (0, 235, 255)
        if occluded:
            colour = tuple((int(c * 0.48) for c in colour))
        outline = (18, 18, 18)
        draw = ImageDraw.Draw(image)
        line_width = max(2, min(w, h) // 180)
        radius_m = max(0.08, float(marker.get('goal_radius_m', 0.2)))
        ring = []
        for angle in np.linspace(0.0, 2.0 * math.pi, 33):
            point = (target[0] + radius_m * math.cos(float(angle)), target[1], target[2] + radius_m * math.sin(float(angle)))
            projected = project(point, image.size)
            ring.append(None if projected is None else projected[:2])
        segments, segment = ([], [])
        for point in ring + [None]:
            if point is not None:
                segment.append(point)
            elif len(segment) >= 2:
                segments.append(segment)
                segment = []
            else:
                segment = []
        for index, points in enumerate(segments):
            if occluded:
                for i in range(0, len(points) - 1, 2):
                    draw.line((points[i], points[i + 1]), fill=outline, width=line_width + 2)
                    draw.line((points[i], points[i + 1]), fill=colour, width=line_width)
            else:
                draw.line(points, fill=outline, width=line_width + 2, joint='curve')
                draw.line(points, fill=colour, width=line_width, joint='curve')
        top = project((target[0], target[1] + 0.38, target[2]), image.size)
        if top is not None:
            stalk = ((u, v), (top[0], top[1]))
            draw.line(stalk, fill=outline, width=line_width + 3)
            draw.line(stalk, fill=colour, width=line_width + 1)
            head_r = max(4, min(13, int(90.0 / max(forward, 0.2))))
            draw.ellipse((top[0] - head_r, top[1] - head_r, top[0] + head_r, top[1] + head_r), fill=colour, outline=outline, width=line_width)
        label = 'BBOX 3D' if marker.get('kind') == 'bbox' else 'POINT 3D'
        if occluded:
            label += ' · OCCLUDED'
        label += f' · {forward:.2f}m'
        tx = int(np.clip(u + 10, 3, max(3, w - 150)))
        ty = int(np.clip((top[1] if top else v) - 18, 3, max(3, h - 18)))
        draw.rectangle((tx - 3, ty - 2, min(w - 1, tx + 8 * len(label) + 3), ty + 14), fill=(12, 12, 12))
        draw.text((tx, ty), label, fill=colour)
        return image

    def _refresh(self, env, obs, step_id, force_map=False):
        if isinstance(obs, dict) and obs.get('_render_deferred'):
            return
        info = env.get_metrics()
        cur = self.observation_image(obs)
        frame = self.jpg_bytes(cur)
        with self.LOCK:
            active_marker = self.ACTIVE_VISUAL_TARGET['marker']
            active_marker = dict(active_marker) if active_marker else None
        display_image = cur.copy()
        if active_marker:
            display_image = self.visual_target_frame(env, obs, display_image, active_marker)
        display_frame = self.jpg_bytes(display_image) if active_marker else frame
        now = time.time()
        mjpg = None
        tool_mjpg = None
        map_heading = None
        if force_map or self.STATE['map_jpg'] is None or now - self.MAP_LAST[0] >= self.MAP_MIN_DT:
            self.MAP_LAST[0] = now
            mrgb = self.top_down_view(env, info, show_goal=True)
            if mrgb is not None:
                mp = Image.fromarray(mrgb).convert('RGB')
                h = 420
                w = max(1, int(mp.width * h / max(1, mp.height)))
                mjpg = self.jpg_bytes(mp.resize((w, h)))
                tool_mrgb = self.top_down_view(env, info, show_goal=False)
                if tool_mrgb is not None:
                    tool_mp = Image.fromarray(tool_mrgb).convert('RGB')
                    tool_mjpg = self.jpg_bytes(tool_mp.resize((w, h)))
                map_heading = self.map_heading_degrees(env, info)
        capture = None
        four_view_target = None
        if self.FOUR_VIEWS.enabled:
            capture_at_pose = getattr(getattr(env, 'sim', None), 'capture_four_views', None)
            if capture_at_pose is not None:
                capture = capture_at_pose()
                if active_marker:
                    four_view_target = (active_marker, camera_pose(env))
        self.publish_frame(cur, frame, step_id, float(info.get('distance_to_goal', float('nan'))), mjpg, tool_mjpg, map_heading, display_frame_jpg=display_frame, depth=obs.get('depth') if isinstance(obs, dict) else None, four_views=capture, four_view_target=four_view_target)

    def refresh(self, env, obs, step_id, force_map=False):
        result = self._refresh(env, obs, step_id, force_map)
        if self.on_observation is not None:
            self.on_observation(env, obs, step_id)
        return result
