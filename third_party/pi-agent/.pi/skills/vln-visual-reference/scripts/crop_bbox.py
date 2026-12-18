#!/usr/bin/env python3
"""Crop an image using VLN 0-to-1000 normalized bbox semantics."""

import argparse
import json
import math
from pathlib import Path

from PIL import Image, ImageOps


def parse_bbox(values: list[float]) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = values
    if not all(math.isfinite(value) and 0 <= value <= 1000 for value in values):
        raise argparse.ArgumentTypeError("bbox coordinates must be finite and in 0..1000")
    if not all(value.is_integer() for value in values):
        raise argparse.ArgumentTypeError("bbox coordinates must be integers")
    if x1 >= x2 or y1 >= y2:
        raise argparse.ArgumentTypeError("bbox must satisfy x1 < x2 and y1 < y2")
    return tuple(int(value) for value in values)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--bbox", type=float, nargs=4, required=True, metavar=("X1", "Y1", "X2", "Y2"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        bbox = parse_bbox(args.bbox)
    except argparse.ArgumentTypeError as error:
        parser.error(str(error))

    with Image.open(args.image) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    width, height = image.size
    pixels = [
        round(bbox[0] * (width - 1) / 1000),
        round(bbox[1] * (height - 1) / 1000),
        round(bbox[2] * (width - 1) / 1000),
        round(bbox[3] * (height - 1) / 1000),
    ]
    crop = image.crop((pixels[0], pixels[1], pixels[2] + 1, pixels[3] + 1))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    crop.save(args.output)
    print(json.dumps({
        "output": str(args.output.resolve()),
        "source_size": [width, height],
        "bbox": list(bbox),
        "pixel_bbox": pixels,
        "crop_size": list(crop.size),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
