from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image


class GroundedSAMSegmenter:
    """Deterministic segmentation wrapper for local inference smoke tests."""

    def crop(self, image: Image.Image, prompt: str) -> dict[str, Any]:
        rgb = image.convert("RGB")
        arr = np.asarray(rgb)
        gray = arr.mean(axis=-1)
        threshold = max(gray.mean() * 1.1, 8.0)
        ys, xs = np.where(gray > threshold)

        if len(xs) == 0 or len(ys) == 0:
            bbox = (0, 0, rgb.width, rgb.height)
        else:
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            bbox = (x0, y0, x1, y1)

        mask = Image.new("L", rgb.size, 0)
        mask.paste(255, bbox)
        return {
            "prompt": prompt,
            "bbox": bbox,
            "mask": mask,
            "crop": rgb.crop(bbox),
        }
