from __future__ import annotations

import argparse
import glob
import os
import shutil
import warnings
from multiprocessing import freeze_support
from pathlib import Path
from typing import Tuple, Union

import torch
import yaml
from ultralytics import YOLO

from config import BASE_DIR, DATASET_ROOT, DATA_YAML_PATH

warnings.filterwarnings("ignore", category=FutureWarning)


def is_valid_segmentation_line(line: str) -> bool:
    parts = line.strip().split()
    # Segmentation label: class_id + at least three polygon points.
    if len(parts) < 7 or len(parts) % 2 == 0:
        return False
    try:
        list(map(float, parts))
        return True
    except ValueError:
        return False


def clean_invalid_seg_labels(label_dir: Path, image_dir: Path) -> int:
    removed = 0
    for path in label_dir.glob("*.txt"):
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        valid = [line for line in lines if is_valid_segmentation_line(line)]
        if valid:
            path.write_text("".join(valid), encoding="utf-8")
            continue

        path.unlink()
        for ext in (".jpg", ".png", ".jpeg"):
            image_path = image_dir / f"{path.stem}{ext}"
            if image_path.exists():
                image_path.unlink()
        removed += 1
    return removed


def check_dataset(label_dir: Path, image_dir: Path) -> None:
    if not label_dir.is_dir():
        raise RuntimeError(f"标签目录不存在: {label_dir}")
    if not image_dir.is_dir():
        raise RuntimeError(f"图像目录不存在: {image_dir}")
    labels = list(label_dir.glob("*.txt"))
    images = [
        path
        for path in image_dir.iterdir()
        if path.suffix.lower() in {".jpg", ".png", ".jpeg"}
    ]
    if not labels or not images:
        raise RuntimeError(f"数据集为空或路径错误: {label_dir} / {image_dir}")


def resolve_project_path(path_value: Union[str, Path]) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else BASE_DIR / path


def select_validation_split(dataset_root: Path) -> Tuple[Path, Path, str]:
    for split in ("valid", "val", "test"):
        image_dir = dataset_root / split / "images"
        label_dir = dataset_root / split / "labels"
        if image_dir.is_dir() and label_dir.is_dir():
            return image_dir, label_dir, split
    raise RuntimeError(f"未找到验证集目录，请检查 valid/、val/ 或 test/: {dataset_root}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练脑肿瘤 YOLOv8 分割模型")
    parser.add_argument("--dataset-root", default=str(DATASET_ROOT), help="数据集根目录")
    parser.add_argument("--data-yaml", default=str(DATA_YAML_PATH), help="生成或使用的数据配置文件")
    parser.add_argument("--base-model", default="yolov8m-seg.pt", help="预训练模型路径")
    parser.add_argument("--model-name", default="yolov8m_brain_seg_manual", help="训练任务名称")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--lr0", type=float, default=2e-4)
    parser.add_argument("--model-dir", default="saved_models", help="最佳模型复制目录")
    parser.add_argument("--plots-dir", default="plots", help="训练曲线复制目录")
    parser.add_argument("--skip-clean", action="store_true", help="跳过非法标签清理")
    parser.add_argument("--prepare-only", action="store_true", help="只检查数据集并生成 YAML，不启动训练")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = resolve_project_path(args.dataset_root)
    train_images = dataset_root / "train/images"
    train_labels = dataset_root / "train/labels"
    val_images, val_labels, val_split = select_validation_split(dataset_root)

    print(f"数据集根目录: {dataset_root.resolve()}")
    print(f"Train images: {train_images.exists()}")
    print(f"Train labels: {train_labels.exists()}")
    print(f"Val split: {val_split}")
    print(f"Val images: {val_images.exists()}")
    print(f"Val labels: {val_labels.exists()}\n")

    if not args.skip_clean:
        removed_train = clean_invalid_seg_labels(train_labels, train_images)
        removed_val = clean_invalid_seg_labels(val_labels, val_images)
        print(f"已清理非法或空标签文件: train={removed_train}, val={removed_val}\n")

    data_yaml = resolve_project_path(args.data_yaml)
    data_cfg = {
        "path": str(dataset_root.resolve()),
        "train": "train/images",
        "val": f"{val_split}/images",
        "test": f"{val_split}/images",
        "nc": 4,
        "names": ["glioma", "meningioma", "pituitary", "no_tumor"],
        "task": "segment",
    }
    data_yaml.write_text(yaml.dump(data_cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"已生成数据配置: {data_yaml}\n")

    check_dataset(train_labels, train_images)
    check_dataset(val_labels, val_images)

    if args.prepare_only:
        print("数据集检查完成，已跳过训练。")
        return

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model_dir = resolve_project_path(args.model_dir)
    plots_dir = resolve_project_path(args.plots_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    print(f"开始训练，设备: {device}")
    model = YOLO(args.base_model)
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        name=args.model_name,
        device=device,
        optimizer="AdamW",
        lr0=args.lr0,
        weight_decay=0.01,
        mosaic=0.3,
        mixup=0.1,
        copy_paste=0.2,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.5,
        fliplr=0.5,
        rect=True,
        patience=30,
        cos_lr=True,
        warmup_epochs=3,
        save=True,
        plots=False,
        verbose=True,
    )

    runs = sorted(glob.glob(f"runs/segment/{args.model_name}*"), key=os.path.getmtime)
    if not runs:
        print("未找到训练输出目录")
        return

    latest = Path(runs[-1])
    print(f"\n训练完成，输出目录: {latest}")

    best_pt = latest / "weights/best.pt"
    if best_pt.exists():
        target = model_dir / "best_model.pt"
        shutil.copy(best_pt, target)
        print(f"最佳模型已保存: {target}")
    else:
        print("未找到 best.pt")

    for source_name, target_name in (
        ("results.png", "loss_curve.png"),
        ("results.csv", "training_metrics.csv"),
    ):
        source = latest / source_name
        if source.exists():
            target = plots_dir / target_name
            shutil.copy(source, target)
            print(f"训练结果已保存: {target}")


if __name__ == "__main__":
    freeze_support()
    main()
