import math

def draw_agent_arrow(draw, center, heading_tip, radius: float=8.0) -> None:
    cx, cy = center
    dx, dy = (heading_tip[0] - cx, heading_tip[1] - cy)
    length = math.hypot(dx, dy)
    if length <= 1e-06:
        return
    ux, uy = (dx / length, dy / length)
    px, py = (-uy, ux)
    ring = radius + 1.0
    draw.ellipse([cx - ring, cy - ring, cx + ring, cy + ring], fill=(238, 240, 242), outline=(80, 86, 94), width=1)
    front = (cx + ux * radius, cy + uy * radius)
    left = (cx - ux * radius * 0.68 + px * radius * 0.62, cy - uy * radius * 0.68 + py * radius * 0.62)
    notch = (cx - ux * radius * 0.2, cy - uy * radius * 0.2)
    right = (cx - ux * radius * 0.68 - px * radius * 0.62, cy - uy * radius * 0.68 - py * radius * 0.62)
    draw.polygon([front, left, notch, right], fill=(55, 105, 200))
