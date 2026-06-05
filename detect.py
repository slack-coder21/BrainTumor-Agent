from __future__ import annotations

import argparse
from pathlib import Path

from config import DEFAULT_CONF, DEFAULT_DEVICE, DEFAULT_IOU, DEFAULT_TASK, MODEL_PATH, OUTPUT_DIR
from tools.tumor_detector import TumorDetector, summarize_detection


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="脑肿瘤图像检测/分割命令行工具")
    parser.add_argument("--source", required=True, help="待检测图像或图像目录")
    parser.add_argument("--model", default=str(MODEL_PATH), help="模型权重路径")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF, help="置信度阈值")
    parser.add_argument("--iou", type=float, default=DEFAULT_IOU, help="NMS IoU 阈值")
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="推理设备，例如 cpu 或 cuda:0")
    parser.add_argument("--task", default=DEFAULT_TASK, choices=["detect", "segment"], help="YOLO 任务类型")
    parser.add_argument("--output", default=str(OUTPUT_DIR), help="预测结果输出目录")
    parser.add_argument("--save", action="store_true", help="保存可视化预测结果")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = Path(args.source)
    detector = TumorDetector(args.model)

    if source.is_dir():
        image_paths = [
            path
            for path in source.iterdir()
            if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        ]
    else:
        image_paths = [source]

    if not image_paths:
        raise FileNotFoundError(f"未找到可检测图像: {source}")

    for image_path in image_paths:
        result = detector.predict(
            image_path=image_path,
            conf=args.conf,
            iou=args.iou,
            device=args.device,
            task=args.task,
            save=args.save,
            project=args.output,
            name="predict",
        )
        print(f"\n图像: {image_path}")
        print(summarize_detection(result))
        if args.save:
            print(f"可视化结果已保存到: {Path(args.output) / 'predict'}")

    print("\n提示：本工具仅用于医学影像辅助分析，不能替代专业医生诊断。")


if __name__ == "__main__":
    main()
