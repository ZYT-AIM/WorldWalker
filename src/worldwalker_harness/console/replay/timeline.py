import bisect
from datetime import datetime
import math

FPS = 24


def unit(q):
    if len(q) != 4 or not all(math.isfinite(float(v)) for v in q):
        raise ValueError('Invalid trajectory heading')
    length = math.sqrt(sum(float(v) ** 2 for v in q))
    if length < .01 or abs(length - 1) > .05:
        raise ValueError('Trajectory quaternion does not represent a unit rotation')
    return [float(v) / length for v in q]


def angle(a, b):
    return math.degrees(2 * math.acos(min(1., abs(sum(x*y for x, y in zip(a, b))))))


def interpolate(a, b, t):
    if t <= 0:
        return a
    if t >= 1:
        return b
    qa, qb = a['rotation_wxyz'], b['rotation_wxyz']
    dot = sum(x*y for x, y in zip(qa, qb))
    if dot < 0:
        qb, dot = [-x for x in qb], -dot
    if dot > .9995:
        q = unit([x + t*(y-x) for x, y in zip(qa, qb)])
    else:
        theta = math.acos(min(1., dot))
        u, v = math.sin((1-t)*theta)/math.sin(theta), math.sin(t*theta)/math.sin(theta)
        q = [u*x+v*y for x, y in zip(qa, qb)]
    return dict(position=[x+t*(y-x) for x, y in zip(a['position'], b['position'])],
                rotation_wxyz=q)


def message_time(row):
    value = row.get('timestamp')
    if isinstance(value, str):
        return datetime.fromisoformat(value.replace('Z', '+00:00')).timestamp()
    value = row.get('message', {}).get('timestamp', 0)
    return float(value) / 1000


def make_timeline(raw_poses, messages):
    if not raw_poses:
        raise ValueError('No movement trajectory in the archive')
    anchors, warnings = [], []
    last_time = -math.inf
    for raw in raw_poses:
        p = [float(x) for x in raw['position']]
        timestamp = float(raw['time'])
        if len(p) != 3 or not all(math.isfinite(v) for v in p + [timestamp]):
            raise ValueError('Trajectory contains an invalid position or timestamp')
        if timestamp < last_time:
            warnings.append('Some timestamps decrease. Using the order recorded in the file.')
        last_time = max(last_time, timestamp)
        anchors.append(dict(position=p, rotation_wxyz=unit(raw['rotation_wxyz']),
                            time=last_time, seq=raw.get('seq'), step=raw.get('step')))

    events = [(p['time'], 1, i, p) for i, p in enumerate(anchors)]
    for i, message in enumerate(messages):
        t = float(message['source_time'])
        if not math.isfinite(t):
            raise ValueError('Invalid message timestamp')
        events.append((t, 0, i, message))
    events.sort(key=lambda item: item[:3])
    poses, pose_ids, frames, output, anchor_frames = [], {}, [], [], []

    def pose_id(p):
        q = p['rotation_wxyz']
        if next((x for x in q if abs(x) > 1e-9), 1) < 0:
            q = [-x for x in q]
        key = tuple(round(x, 8) for x in p['position'] + q)
        if key not in pose_ids:
            pose_ids[key] = len(poses)
            poses.append(dict(position=p['position'], rotation_wxyz=q))
        return pose_ids[key]

    current = anchors[0]
    frames.append(pose_id(current))
    for _, kind, index, event in events:
        if kind == 1:
            distance = math.dist(current['position'], event['position'])
            degrees = angle(current['rotation_wxyz'], event['rotation_wxyz'])
            if distance > 1.0 or degrees > 120:
                warnings.append('Gap in trajectory. Resumed at the next recorded pose without interpolation.')
                count = 1
            else:
                count = math.ceil(max(distance / 1.2, degrees / 100.) * FPS)
            for n in range(1, count + 1):
                frames.append(pose_id(interpolate(current, event, n/count)))
            current = event
            anchor_frames.append(dict(frame=len(frames)-1, seq=event['seq'],
                                      source_time=event['time'], position=event['position']))
        else:
            start = len(frames)-1
            chars = sum(len(b.get('text', '')) for b in event['blocks'])
            duration = min(5., max(.5, chars/320.)) if event['role'] == 'assistant' else .2
            count = max(1, math.ceil(duration*FPS))
            frames.extend([pose_id(current)] * count)
            output.append(dict(event, frame=start, end_frame=len(frames)-1, index=index))
        if len(frames) > 120_000:
            raise ValueError('Episode exceeds the preview length limit. Select a shorter episode.')
    frames.extend([pose_id(current)] * FPS)
    return dict(fps=FPS, poses=poses, frames=frames, messages=output,
                anchors=anchor_frames, duration=len(frames)/FPS,
                recorded_poses=len(anchors), warnings=list(dict.fromkeys(warnings)),
                path_length_m=sum(math.dist(a['position'], b['position'])
                                  for a, b in zip(anchors, anchors[1:])))
