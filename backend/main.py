from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend.schemas import (
    AnalyzeResponse,
    CasesResponse,
    ChatRequest,
    ChatResponse,
    HealthResponse,
    MetricsResponse,
    SaveCaseResponse,
)
from backend.services import get_agent, image_to_base64, save_upload


app = FastAPI(
    title="BrainTumor-Agent API",
    description="FastAPI backend for YOLOv8 brain tumor imaging Agent.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", service="BrainTumor-Agent API")


def normalize_lang(lang: str = "en") -> str:
    return "zh" if str(lang).lower().startswith("zh") else "en"


@app.post("/api/analyze", response_model=AnalyzeResponse)
def analyze(file: UploadFile = File(...), lang: str = "en") -> AnalyzeResponse:
    try:
        image_path = save_upload(file)
        output = get_agent().analyze_image(image_path, lang=normalize_lang(lang))
        return AnalyzeResponse(
            intent=output["intent"],
            message=output["message"],
            metrics=output["metrics"],
            report=output["report"],
            image_base64=image_to_base64(output["visualized_image"]),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    try:
        output = get_agent().chat(request.message, lang=normalize_lang(request.lang))
        return ChatResponse(intent=output.get("intent", "unknown"), message=output.get("message", ""))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/cases/save", response_model=SaveCaseResponse)
def save_case(lang: str = "en") -> SaveCaseResponse:
    try:
        return SaveCaseResponse(message=get_agent().save_case(lang=normalize_lang(lang)))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/cases", response_model=CasesResponse)
def cases() -> CasesResponse:
    try:
        rows = get_agent().memory.recent_cases(limit=30)
        return CasesResponse(cases=rows)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/model/metrics", response_model=MetricsResponse)
def model_metrics(lang: str = "en") -> MetricsResponse:
    try:
        return MetricsResponse(message=get_agent().evaluate_model(lang=normalize_lang(lang)))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
