import json
import sys
from pathlib import Path


def _get_schema_path() -> Path:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS) / "med_harness" / "tools" / "tool_schemas.json"  # type: ignore[attr-defined]
    return Path(__file__).resolve().parent / "tool_schemas.json"


def load_tool_schemas() -> list[dict]:
    with open(_get_schema_path(), "r", encoding="utf-8") as f:
        return json.load(f)["tools"]
