from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union

from agent.prompts import MEDICAL_ASSISTANT_SYSTEM_PROMPT
from agent.state import AgentState
from config import DISCLAIMER, OPENAI_API_KEY, OPENAI_BASE_URL, OPENAI_MODEL
from tools.case_memory import CaseMemory, format_cases
from tools.image_metrics import compute_image_metrics
from tools.model_evaluator import format_training_summary, read_training_summary
from tools.report_generator import build_report
from tools.tumor_detector import TumorDetector, visualize_result


ZH_DISCLAIMER = (
    "医学免责声明：本系统仅用于影像辅助、科研演示和教学，不能替代专业医生、"
    "临床诊断、治疗建议、病理检查或医疗决策。"
)

TUMOR_TYPE_ALIASES = {
    "glioma": ("glioma", "胶质瘤"),
    "meningioma": ("meningioma", "脑膜瘤"),
    "pituitary": ("pituitary", "垂体瘤"),
    "no_tumor": ("no_tumor", "normal", "none", "无肿瘤", "未见肿瘤"),
}


def normalize_lang(lang: str = "en") -> str:
    return "zh" if str(lang).lower().startswith("zh") else "en"


class BrainTumorAgent:
    def __init__(self):
        self.state = AgentState()
        self.detector = TumorDetector()
        self.memory = CaseMemory()
        self.client = self._build_llm_client()
        self.messages = [{"role": "system", "content": MEDICAL_ASSISTANT_SYSTEM_PROMPT}]

    def analyze_image(self, image_path: Union[str, Path], lang: str = "en") -> Dict[str, Any]:
        lang = normalize_lang(lang)
        detection = self.detector.predict(image_path, save=False)
        metrics = compute_image_metrics(detection)
        report = build_report(detection, lang=lang)
        visualized = visualize_result(image_path, detection.raw_result)

        self.state.image_path = Path(image_path)
        self.state.last_detection = metrics
        self.state.last_report = report

        return {
            "intent": "analyze_image",
            "metrics": metrics,
            "report": report,
            "visualized_image": visualized,
            "message": self._explain_or_fallback(report, lang=lang),
        }

    def generate_report(self, lang: str = "en") -> str:
        if not self.state.last_report:
            if normalize_lang(lang) == "zh":
                return "尚未分析图像。"
            return "No image has been analyzed yet."
        return self.state.last_report

    def save_case(self, lang: str = "en") -> str:
        lang = normalize_lang(lang)
        if not self.state.last_detection or not self.state.last_report:
            if lang == "zh":
                return "当前没有可保存的已分析病例。"
            return "No analyzed case is available to save."
        case_id = self.memory.save_case(self.state.last_detection, self.state.last_report)
        self.state.last_case_id = case_id
        if lang == "zh":
            return f"病例已保存，编号 #{case_id}。"
        return f"Case saved with id #{case_id}."

    def query_history(self, query: str = "", lang: str = "en") -> str:
        normalized = query.lower().strip()
        if any(term in normalized for term in ("low", "low confidence", "低置信", "低置信度")):
            return format_cases(self.memory.low_confidence_cases(), lang=normalize_lang(lang))
        for tumor_type, aliases in TUMOR_TYPE_ALIASES.items():
            if any(alias in normalized for alias in aliases):
                return format_cases(self.memory.search_by_type(tumor_type), lang=normalize_lang(lang))
        return format_cases(self.memory.recent_cases(), lang=normalize_lang(lang))

    def evaluate_model(self, lang: str = "en") -> str:
        return format_training_summary(read_training_summary(), lang=normalize_lang(lang))

    def chat(self, user_input: str, image_path: Optional[Union[str, Path]] = None, lang: str = "en") -> Dict[str, Any]:
        lang = normalize_lang(lang)
        intent = self.route_intent(user_input, image_path)
        if intent == "analyze_image":
            if image_path is None:
                if lang == "zh":
                    return {"intent": intent, "message": "请先提供一张图像。"}
                return {"intent": intent, "message": "Please provide an image first."}
            return self.analyze_image(image_path, lang=lang)
        if intent == "generate_report":
            return {"intent": intent, "message": self.generate_report(lang=lang)}
        if intent == "save_case":
            return {"intent": intent, "message": self.save_case(lang=lang)}
        if intent == "query_history":
            return {"intent": intent, "message": self.query_history(user_input, lang=lang)}
        if intent == "evaluate_model":
            return {"intent": intent, "message": self.evaluate_model(lang=lang)}
        return {"intent": intent, "message": self._explain_or_fallback(user_input, lang=lang)}

    def route_intent(self, user_input: str, image_path: Optional[Union[str, Path]] = None) -> str:
        text = user_input.lower()
        if image_path is not None and any(word in text for word in ("analyze", "detect", "segment", "scan", "分析", "检测", "分割", "扫描")):
            return "analyze_image"
        if any(word in text for word in ("report", "summary", "报告", "总结")):
            return "generate_report"
        if any(word in text for word in ("save", "record", "store", "保存", "记录")):
            return "save_case"
        if any(word in text for word in ("history", "case", "recent", "query", "search", "历史", "病例", "最近", "查询", "搜索")):
            return "query_history"
        if any(word in text for word in ("evaluate", "metric", "map", "performance", "评估", "指标", "性能")):
            return "evaluate_model"
        if image_path is not None:
            return "analyze_image"
        return "explain_result"

    def _explain_or_fallback(self, content: str, lang: str = "en") -> str:
        lang = normalize_lang(lang)
        if not self.client:
            if lang == "zh":
                return (
                    f"{content}\n\n"
                    "由于未配置 OPENAI_API_KEY，LLM 解读已禁用。\n"
                    f"{ZH_DISCLAIMER}"
                )
            return (
                f"{content}\n\n"
                "LLM explanation is disabled because OPENAI_API_KEY is not configured.\n"
                f"{DISCLAIMER}"
            )

        instruction = "Please answer in Chinese." if lang == "zh" else "Please answer in English."
        self.messages.append({"role": "user", "content": f"{instruction}\n\n{content}"})
        try:
            response = self.client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=self.messages,
                stream=False,
            )
            answer = response.choices[0].message.content
        except Exception as exc:
            if lang == "zh":
                return (
                    f"{content}\n\n"
                    f"LLM 解读暂时不可用：{exc}\n"
                    f"{ZH_DISCLAIMER}"
                )
            return (
                f"{content}\n\n"
                f"LLM explanation is temporarily unavailable: {exc}\n"
                f"{DISCLAIMER}"
            )
        self.messages.append({"role": "assistant", "content": answer})
        return answer

    def _build_llm_client(self):
        if not OPENAI_API_KEY:
            return None
        try:
            from openai import OpenAI
        except ImportError:
            return None
        try:
            return OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
        except Exception:
            return None
