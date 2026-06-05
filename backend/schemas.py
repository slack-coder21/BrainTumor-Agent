from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    service: str


class ChatRequest(BaseModel):
    message: str
    lang: str = "en"


class ChatResponse(BaseModel):
    intent: str
    message: str


class AnalyzeResponse(BaseModel):
    intent: str
    message: str
    metrics: Dict[str, Any]
    report: str
    image_base64: str


class SaveCaseResponse(BaseModel):
    message: str


class CaseItem(BaseModel):
    id: int
    image_path: str
    tumor_type: Optional[str] = None
    confidence: Optional[float] = None
    bbox: Optional[str] = None
    mask_area: Optional[int] = None
    report: Optional[str] = None
    created_at: str


class CasesResponse(BaseModel):
    cases: List[CaseItem]


class MetricsResponse(BaseModel):
    message: str
