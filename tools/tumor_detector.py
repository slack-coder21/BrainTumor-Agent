from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw

from config import DEFAULT_CONF, DEFAULT_DEVICE, DEFAULT_IOU, DEFAULT_TASK, MODEL_PATH

NEAREST_RESAMPLE = getattr(getattr(Image, "Resampling", Image), "NEAREST")


@dataclass
class DetectionItem:
    label: str
    confidence: float
    box_xyxy: Tuple[int, int, int, int]
    mask_area: Optional[int] = None


@dataclass
class DetectionResult:
    image_path: Path
    count: int
    detections: List[DetectionItem]
    raw_result: Any


class TumorDetector:
    def __init__(self, model_path: Union[str, Path] = MODEL_PATH):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        from ultralytics import YOLO

        self.model = YOLO(str(self.model_path))

    def predict(
        self,
        image_path: Union[str, Path],
        conf: float = DEFAULT_CONF,
        iou: float = DEFAULT_IOU,
        device: str = DEFAULT_DEVICE,
        task: str = DEFAULT_TASK,
        save: bool = False,
        project: Optional[Union[str, Path]] = None,
        name: str = "predict",
    ) -> DetectionResult:
        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"Image file not found: {image_path}")

        kwargs: Dict[str, Any] = {
            "source": str(image_path),
            "conf": conf,
            "iou": iou,
            "device": device,
            "task": task,
            "save": save,
        }
        if project is not None:
            kwargs["project"] = str(project)
            kwargs["name"] = name
            kwargs["exist_ok"] = True

        result = self.model.predict(**kwargs)[0]
        detections = self._parse_result(result)
        return DetectionResult(
            image_path=image_path,
            count=len(detections),
            detections=detections,
            raw_result=result,
        )

    def names(self) -> Dict[int, str]:
        names = getattr(self.model.model, "names", {})
        return dict(names) if isinstance(names, dict) else {i: n for i, n in enumerate(names)}

    def _parse_result(self, result: Any) -> List[DetectionItem]:
        if result.boxes is None or len(result.boxes) == 0:
            return []

        names = self.names()
        boxes = result.boxes.xyxy.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy()
        confidences = result.boxes.conf.cpu().numpy()
        masks = getattr(getattr(result, "masks", None), "data", None)
        masks_np = masks.cpu().numpy() if masks is not None else None

        detections: List[DetectionItem] = []
        for i, box in enumerate(boxes):
            cls = int(classes[i])
            mask_area = None
            if masks_np is not None and i < len(masks_np):
                mask_area = int(np.count_nonzero(masks_np[i] > 0.5))
            detections.append(
                DetectionItem(
                    label=names.get(cls, f"class_{cls}"),
                    confidence=float(confidences[i]),
                    box_xyxy=tuple(map(int, box)),
                    mask_area=mask_area,
                )
            )
        return detections


def visualize_result(image_path: Union[str, Path], result: Any) -> Image.Image:
    image = Image.open(image_path).convert("RGB")
    boxes = result.boxes.xyxy.cpu().numpy() if result.boxes is not None else []
    result_masks = getattr(result, "masks", None)
    mask_polygons = getattr(result_masks, "xy", None)
    masks = getattr(result_masks, "data", None)
    masks_np = masks.cpu().numpy() if masks is not None else None

    if mask_polygons is not None:
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        overlay_draw = ImageDraw.Draw(overlay, "RGBA")
        for polygon in mask_polygons:
            points = [(float(x), float(y)) for x, y in polygon]
            if len(points) >= 3:
                overlay_draw.polygon(points, fill=(255, 0, 0, 110))
        image = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
    elif masks_np is not None:
        for i in range(len(boxes)):
            if i >= len(masks_np):
                continue
            mask = Image.fromarray((masks_np[i] * 255).astype(np.uint8))
            if mask.size != image.size:
                mask = mask.resize(image.size, NEAREST_RESAMPLE)
            overlay = Image.new("RGBA", image.size, (255, 0, 0, 110))
            image.paste(overlay, (0, 0), mask)

    draw = ImageDraw.Draw(image, "RGBA")
    for box in boxes:
        x1, y1, x2, y2 = map(int, box)
        draw.rectangle([x1, y1, x2, y2], outline="red", width=2)
    return image


def summarize_detection(result: DetectionResult, lang: str = "en") -> str:
    if result.count == 0:
        if lang == "zh":
            return "未检测到明显肿瘤目标。"
        return "No obvious tumor target was detected."
    lines = [f"检测数量：{result.count}" if lang == "zh" else f"Detection count: {result.count}"]
    for idx, item in enumerate(result.detections, start=1):
        x1, y1, x2, y2 = item.box_xyxy
        if lang == "zh":
            area_text = f"，分割面积：{item.mask_area}px" if item.mask_area is not None else ""
            lines.append(
                f"{idx}. 类别：{item.label}，置信度：{item.confidence:.2%}，"
                f"坐标框：({x1}, {y1})-({x2}, {y2}){area_text}"
            )
        else:
            area_text = f", mask area: {item.mask_area}px" if item.mask_area is not None else ""
            lines.append(
                f"{idx}. label: {item.label}, confidence: {item.confidence:.2%}, "
                f"box: ({x1}, {y1})-({x2}, {y2}){area_text}"
            )
    return "\n".join(lines)
