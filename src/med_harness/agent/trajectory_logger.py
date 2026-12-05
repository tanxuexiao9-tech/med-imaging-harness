from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict


class JSONLTrajectoryLogger:
    """不可变追加式（Append-Only）JSONL 会话轨迹记录器，用于病例诊断全过程审计、回放与指标复盘。"""

    def __init__(self, log_dir: Path, case_id: str):
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        self.file_path = self.log_dir / f"{case_id}_{ts}.jsonl"

    def log_event(self, event_type: str, payload: Dict[str, Any]) -> None:
        record = {
            "ts": round(time.time(), 3),
            "event": event_type,
            **payload,
        }
        with open(self.file_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
