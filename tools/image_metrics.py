from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from PIL import Image

from tools.tumor_detector import DetectionResult


def compute_image_metrics(result: DetectionResult) -> Dict[str, Any]:
    image = Image.open(result.image_path)
    width, height = image.size
    image_area = width * height
    items: List[Dict[str, Any]] = []

    for item in result.detections:
        x1, y1, x2, y2 = item.box_xyxy
        box_area = max(0, x2 - x1) * max(0, y2 - y1)
        mask_ratio = None
        if item.mask_area is not None and image_area:
            mask_ratio = item.mask_area / image_area
        items.append(
            {
                "label": item.label,
                "confidence": item.confidence,
                "box": [x1, y1, x2, y2],
                "box_area": box_area,
                "box_ratio": box_area / image_area if image_area else 0,
                "mask_area": item.mask_area,
                "mask_ratio": mask_ratio,
            }
        )

    return {
        "image_path": str(Path(result.image_path)),
        "image_width": width,
        "image_height": height,
        "image_area": image_area,
        "count": result.count,
        "detections": items,
    }
