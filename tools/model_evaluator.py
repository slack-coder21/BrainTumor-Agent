from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, Union

from config import PLOTS_DIR


def read_training_summary(plots_dir: Union[str, Path] = PLOTS_DIR) -> Dict[str, Any]:
    plots_dir = Path(plots_dir)
    csv_path = plots_dir / "training_metrics.csv"
    if not csv_path.exists():
        return {
            "available": False,
            "message": f"Training metrics file not found: {csv_path}",
        }

    with csv_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {"available": False, "message": "Training metrics file is empty."}

    last = rows[-1]
    summary = {"available": True, "epoch": last.get("epoch")}
    for key in (
        "metrics/precision(B)",
        "metrics/recall(B)",
        "metrics/mAP50(B)",
        "metrics/mAP50-95(B)",
        "metrics/precision(M)",
        "metrics/recall(M)",
        "metrics/mAP50(M)",
        "metrics/mAP50-95(M)",
    ):
        value = last.get(key)
        if value not in (None, ""):
            try:
                summary[key] = float(value)
            except ValueError:
                summary[key] = value
    return summary


def format_training_summary(summary: Dict[str, Any], lang: str = "en") -> str:
    if not summary.get("available"):
        if lang == "zh":
            message = summary.get("message", "No model metrics available.")
            return (
                message.replace("Training metrics file not found", "未找到训练指标文件")
                .replace("Training metrics file is empty.", "训练指标文件为空。")
                .replace("No model metrics available.", "暂无模型指标。")
            )
        return summary.get("message", "No model metrics available.")
    lines = [f"训练轮次：{summary.get('epoch', '-')}"] if lang == "zh" else [f"Training epoch: {summary.get('epoch', '-')}"]
    for key, value in summary.items():
        if key in {"available", "epoch"}:
            continue
        if isinstance(value, float):
            lines.append(f"{key}: {value:.4f}")
        else:
            lines.append(f"{key}: {value}")
    return "\n".join(lines)
