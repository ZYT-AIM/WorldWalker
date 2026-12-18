import math
import numpy as np
from PIL import Image, ImageDraw


def goal_overlay(base, to_px, from_px, height, points, radius, pathfinder, query_type,
                 *, inclusive=False, candidate=False, fill_color=None,
                 show_points=True, show_legend=True):
    width, size = base.size
    x0, z0 = from_px(0, 0)
    x1, z1 = from_px(1, 1)
    mpp = max(abs(x1-x0), abs(z1-z0))
    visible = points[np.abs(points[:, 1]-height) < .5]
    candidates = Image.new('1', base.size)
    draw = ImageDraw.Draw(candidates)
    margin = math.ceil(radius/mpp) + 2
    for point in visible:
        x, y = to_px(point)
        draw.ellipse((x-margin, y-margin, x+margin, y+margin), fill=1)
    walkable = np.all(np.asarray(base) == (86, 96, 112), axis=2)
    candidates = np.asarray(candidates) & walkable
    rgba = np.zeros((size, width, 4), dtype=np.uint8)
    query = query_type()
    within = np.less_equal if inclusive else np.less
    for py, px in np.argwhere(candidates):
        x, z = from_px(float(px), float(py))
        sample = np.asarray(pathfinder.snap_point(np.array([x, height, z], dtype=np.float32)))
        if not np.isfinite(sample).all() or abs(sample[1]-height) >= .5:
            continue
        if np.linalg.norm(sample[[0, 2]]-[x, z]) > mpp:
            continue
        near = within(np.linalg.norm(points-sample, axis=1), radius)
        if not near.any():
            continue
        query.requested_ends = points[near]
        query.requested_start = sample
        if pathfinder.find_path(query) and within(query.geodesic_distance, radius):
            rgba[py, px] = (fill_color if fill_color is not None else
                            (255, 165, 45, 175) if candidate else (45, 220, 110, 155))
    layer = Image.fromarray(rgba, 'RGBA')
    draw = ImageDraw.Draw(layer)
    if show_points:
        for point in visible:
            x, y = to_px(point)
            draw.point((round(x), round(y)), fill=(100, 210, 255, 255))
    if not show_legend:
        return layer
    top = size - (58 if candidate else 43)
    draw.rectangle((8, top, width-8, size-8), fill=(18, 20, 24, 235))
    draw.text((14, top+4), f'Viewer only | {len(visible)}/{len(points)} goal points on this floor', fill='white')
    color, comparison = ('Orange' if candidate else 'Green'), ('<=' if inclusive else '<')
    draw.text((14, top+19), f'Blue: goal points | {color}: NavMesh {comparison} {radius:g} m', fill='white')
    if candidate:
        draw.text((14, top+34), 'Candidate only: visibility unverified; unscored', fill=(255, 190, 90))
    return layer
