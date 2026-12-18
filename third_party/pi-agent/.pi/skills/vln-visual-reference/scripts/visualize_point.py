#!/usr/bin/env python3
"""Draw the VLN console's red point using 0-to-1000 normalized coordinates."""

import argparse
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


def parse_point(values: list[float]) -> tuple[int, int]:
    if not all(math.isfinite(value) and 0 <= value <= 1000 for value in values):
        raise argparse.ArgumentTypeError("point coordinates must be finite and in 0..1000")
    if not all(value.is_integer() for value in values):
        raise argparse.ArgumentTypeError("point coordinates must be integers")
    return int(values[0]), int(values[1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--point", type=float, nargs=2, required=True, metavar=("X", "Y"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        point = parse_point(args.point)
    except argparse.ArgumentTypeError as error:
        parser.error(str(error))

    with Image.open(args.image) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    width, height = image.size
    pixel = [
        round(point[0] * (width - 1) / 1000),
        round(point[1] * (height - 1) / 1000),
    ]
    line_width = max(3, min(width, height) // 100)
    radius = max(8, min(width, height) // 40)
    x, y = pixel
    draw = ImageDraw.Draw(image)
    draw.ellipse((x-radius, y-radius, x+radius, y+radius),
                 outline=(255, 32, 32), width=line_width)
    draw.line((x-radius, y, x+radius, y), fill=(255, 32, 32), width=line_width)
    draw.line((x, y-radius, x, y+radius), fill=(255, 32, 32), width=line_width)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output)
    print(json.dumps({
        "output": str(args.output.resolve()),
        "image_size": [width, height],
        "point": list(point),
        "pixel_point": pixel,
        "radius": radius,
        "line_width": line_width,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
