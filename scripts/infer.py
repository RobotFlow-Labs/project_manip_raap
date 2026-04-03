from __future__ import annotations

import argparse

import torch
from PIL import Image

from anima_manip_raap.pipelines import RAAPInferencePipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--task", type=str, required=True)
    parser.add_argument("--segment-object", type=str, required=True)
    parser.add_argument("--output", type=str, default="artifacts/inference/overlay.png")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    pipeline = RAAPInferencePipeline()
    image = Image.open(args.image).convert("RGB")
    depth = torch.ones(image.height, image.width)
    result = pipeline.run(image, depth, args.task, args.segment_object)
    overlay_path = pipeline.render_overlay(image, result, args.output)
    print(
        {
            "contact_uv": result["contact_uv"],
            "direction_xy": result["direction_xy"].tolist(),
            "overlay_path": str(overlay_path),
        }
    )


if __name__ == "__main__":
    main()
