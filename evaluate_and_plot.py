from __future__ import annotations

import argparse
import os
from glob import glob
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_curve
from ultralytics import YOLO

from config import MODEL_PATH, PLOTS_DIR


def box_iou(box1: list[float], box2: list[float]) -> float:
    x_a = max(box1[0], box2[0])
    y_a = max(box1[1], box2[1])
    x_b = min(box1[2], box2[2])
    y_b = min(box1[3], box2[3])
    inter_area = max(0, x_b - x_a) * max(0, y_b - y_a)
    if inter_area == 0:
        return 0.0
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    return inter_area / float(box1_area + box2_area - inter_area)


def load_ground_truth(label_path: Path, target_class: int) -> list[list[float]]:
    boxes: list[list[float]] = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls, cx, cy, w, h = map(float, parts)
        if int(cls) != target_class:
            continue
        boxes.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
    return boxes


def evaluate_and_plot(
    model_path: str | Path,
    test_images_path: str | Path,
    test_labels_path: str | Path,
    plots_path: str | Path,
    iou_thresh: float = 0.5,
    target_class: int = 1,
) -> dict[str, float]:
    model = YOLO(str(model_path))
    print("\n开始评估模型...\n")

    metrics = model.val()
    map50 = metrics.box.map50 if hasattr(metrics, "box") else None
    if map50 is not None:
        print(f"mAP@0.5: {map50:.4f}")

    image_paths = sorted(glob(os.path.join(str(test_images_path), "*.*")))
    y_true: list[int] = []
    y_scores: list[float] = []
    tp = fp = fn = 0

    for image_path in image_paths:
        result = model.predict(
            source=image_path,
            conf=0.001,
            iou=iou_thresh,
            save=False,
            device="cpu",
            task="detect",
        )[0]

        stem = Path(image_path).stem
        label_file = Path(test_labels_path) / f"{stem}.txt"
        gt_boxes = load_ground_truth(label_file, target_class)

        pred_boxes = result.boxes.xyxy.cpu().numpy() if result.boxes else []
        pred_scores = result.boxes.conf.cpu().numpy() if result.boxes else []
        pred_classes = result.boxes.cls.cpu().numpy() if result.boxes else []
        matched: set[int] = set()

        for i in range(len(pred_boxes)):
            if int(pred_classes[i]) != target_class:
                continue
            best_iou, best_idx = 0, -1
            for j, gt in enumerate(gt_boxes):
                if j in matched:
                    continue
                current_iou = box_iou(pred_boxes[i], gt)
                if current_iou > best_iou:
                    best_iou = current_iou
                    best_idx = j
            y_scores.append(float(pred_scores[i]))
            if best_iou >= iou_thresh:
                y_true.append(1)
                tp += 1
                matched.add(best_idx)
            else:
                y_true.append(0)
                fp += 1

        missed = set(range(len(gt_boxes))) - matched
        fn += len(missed)
        for _ in missed:
            y_true.append(1)
            y_scores.append(0.0)

    precision_score = tp / (tp + fp + 1e-6)
    recall_score = tp / (tp + fn + 1e-6)
    f1_score = 2 * precision_score * recall_score / (precision_score + recall_score + 1e-6)

    print(f"\n检测评估指标(class={target_class})")
    print(f"TP: {tp}")
    print(f"FP: {fp}")
    print(f"FN: {fn}")
    print(f"Precision: {precision_score:.4f}")
    print(f"Recall: {recall_score:.4f}")
    print(f"F1-Score: {f1_score:.4f}")

    if len(set(y_true)) < 2:
        print("正负样本不足，跳过 PR/ROC 曲线生成")
        return {
            "precision": precision_score,
            "recall": recall_score,
            "f1": f1_score,
            "map50": float(map50 or 0.0),
        }

    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    pr_auc = auc(recall, precision)
    roc_auc = auc(fpr, tpr)
    print(f"PR AUC: {pr_auc:.4f}")
    print(f"ROC AUC: {roc_auc:.4f}")

    plots_dir = Path(plots_path)
    plots_dir.mkdir(parents=True, exist_ok=True)

    plt.figure()
    plt.plot(recall, precision, label=f"PR AUC = {pr_auc:.2f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend()
    plt.grid()
    pr_path = plots_dir / "pr_curve.png"
    plt.savefig(pr_path)
    plt.close()
    print(f"PR 曲线已保存: {pr_path}")

    plt.figure()
    plt.plot(fpr, tpr, label=f"ROC AUC = {roc_auc:.2f}")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.grid()
    roc_path = plots_dir / "roc_curve.png"
    plt.savefig(roc_path)
    plt.close()
    print(f"ROC 曲线已保存: {roc_path}")

    return {
        "precision": precision_score,
        "recall": recall_score,
        "f1": f1_score,
        "map50": float(map50 or 0.0),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="评估脑肿瘤检测模型并生成曲线")
    parser.add_argument("--model", default=str(MODEL_PATH), help="模型权重路径")
    parser.add_argument("--images", default="dataset/valid/images", help="测试图像目录")
    parser.add_argument("--labels", default="dataset/valid/labels", help="测试标签目录")
    parser.add_argument("--plots", default=str(PLOTS_DIR), help="曲线输出目录")
    parser.add_argument("--iou", type=float, default=0.5, help="IoU 匹配阈值")
    parser.add_argument("--target-class", type=int, default=1, help="评估类别 ID")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_and_plot(
        model_path=args.model,
        test_images_path=args.images,
        test_labels_path=args.labels,
        plots_path=args.plots,
        iou_thresh=args.iou,
        target_class=args.target_class,
    )
