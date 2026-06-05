from __future__ import annotations

import base64
import io
import shutil
from pathlib import Path
from uuid import uuid4
from typing import Optional

from fastapi import UploadFile
from PIL import Image

from agent.brain_tumor_agent import BrainTumorAgent
from config import BASE_DIR


UPLOAD_DIR = BASE_DIR / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

_agent: Optional[BrainTumorAgent] = None


def get_agent() -> BrainTumorAgent:
    global _agent
    if _agent is None:
        _agent = BrainTumorAgent()
    return _agent


def image_to_base64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def save_upload(file: UploadFile) -> Path:
    suffix = Path(file.filename or "upload.png").suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".bmp"}:
        suffix = ".png"
    target = UPLOAD_DIR / f"{uuid4().hex}{suffix}"
    with target.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    try:
        with Image.open(target) as image:
            image.verify()
    except Exception as exc:
        target.unlink(missing_ok=True)
        raise ValueError("Uploaded file is not a valid image.") from exc
    return target
