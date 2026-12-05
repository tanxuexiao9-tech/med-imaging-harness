from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict

RUNTIME_MODES = ("mock", "online", "hybrid", "local")


@dataclass
class AdapterStatus:
    name: str
    backend: str
    available_libs: Dict[str, bool] = field(default_factory=dict)
    notes: str = ""


class BaseModalityAdapter(ABC):
    """所有医学影像底层库与专用模型的统一独立 Adapter 抽象接口（任务 9）。"""

    @abstractmethod
    def status(self) -> AdapterStatus: ...

    @abstractmethod
    def load(self, path: Path) -> Dict[str, Any]: ...

    def predict(self, request: Dict[str, Any]) -> Dict[str, Any]:
        return {"adapter": self.status().name, "backend": self.status().backend, "status": "ready", "request": request}

    def health_check(self) -> Dict[str, Any]:
        st = self.status()
        return {"ok": True, "name": st.name, "backend": st.backend, "available_libs": st.available_libs}

    def get_metrics(self) -> Dict[str, Any]:
        st = self.status()
        return {"name": st.name, "backend": st.backend}
