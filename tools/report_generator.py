from __future__ import annotations

from config import DISCLAIMER
from tools.tumor_detector import DetectionResult, summarize_detection


ZH_DISCLAIMER = (
    "医学免责声明：本系统仅用于影像辅助、科研演示和教学，不能替代专业医生、"
    "临床诊断、治疗建议、病理检查或医疗决策。"
)


def build_report(result: DetectionResult, lang: str = "en") -> str:
    if lang == "zh":
        return (
            "脑肿瘤影像智能体报告\n\n"
            f"图像：{result.image_path.name}\n\n"
            "检测结果：\n"
            f"{summarize_detection(result, lang=lang)}\n\n"
            "解读说明：\n"
            "本报告由 YOLOv8 分割模型自动生成，展示疑似病灶类别、置信度、"
            "坐标框和分割面积，仅用于科研和演示。\n\n"
            f"{ZH_DISCLAIMER}"
        )
    return (
        "Brain Tumor Imaging Assistant Report\n\n"
        f"Image: {result.image_path.name}\n\n"
        "Detection Result:\n"
        f"{summarize_detection(result, lang=lang)}\n\n"
        "Interpretation Notes:\n"
        "This report is generated automatically from a YOLOv8 segmentation model. "
        "It highlights suspected lesion type, confidence, bounding box, and mask area "
        "for research and demonstration use.\n\n"
        f"{DISCLAIMER}"
    )
