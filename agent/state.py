from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class AgentState:
    image_path: Optional[Path] = None
    last_detection: Optional[dict] = None
    last_report: Optional[str] = None
    last_case_id: Optional[int] = None
    messages: List[Dict[str, str]] = field(default_factory=list)
