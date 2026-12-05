from __future__ import annotations

from typing import Any, Dict

from .base import AdapterStatus, BaseModalityAdapter


class VLMAdapter(BaseModalityAdapter):
    """
    独立多模态大模型（VLM）能力适配层：
    - 统一识别端点是否原生支持视觉多图输入或需要自动切入定量纯文本模式（如 DeepSeek 文本推理模型）
    - 提供标准化状态报告，避免主调度器耦合特定厂商接口细节
    """

    def __init__(self, base_url: str = "", model_name: str = "") -> None:
        self.base_url = base_url
        self.model_name = model_name

    def requires_text_only_quant(self) -> bool:
        low_url = self.base_url.lower()
        low_model = self.model_name.lower()
        if "deepseek" in low_url or "deepseek" in low_model:
            return True
        return False

    def capabilities(self) -> Dict[str, Any]:
        text_only = self.requires_text_only_quant()
        return {
            "base_url": self.base_url or "mock://local",
            "model_name": self.model_name or "mock-vlm",
            "supports_vision": not text_only,
            "recommended_mode": "text_only_quant" if text_only else "multimodal_vision",
            "streaming_sse": True,
        }

    def status(self) -> AdapterStatus:
        return AdapterStatus(
            name="VLMAdapter",
            backend="OpenAI-Compatible-SSE",
            available_libs=["urllib", "json", "sse-stream"],
            notes="支持 Qwen-VL / Gemini / GPT-4o / DeepSeek / 本地 vLLM，自动路由视觉多图与定量纯文本模式。",
        )

    def load(self, path=None) -> Dict[str, Any]:
        return self.capabilities()
