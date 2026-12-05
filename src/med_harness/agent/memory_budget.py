from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


def estimate_image_tokens(width: int, height: int, patch_size: int = 28) -> int:
    """按主流动态分辨率 VLM（28x28 像素块）估算单张图像的视觉 Token 数。"""
    return max(1, (width // patch_size) * (height // patch_size))


@dataclass
class VisualMemoryBudget:
    max_images_in_context: int = 3
    total_visual_tokens_used: int = 0
    history_image_records: List[Dict[str, Any]] = field(default_factory=list)

    def record_image(self, width: int, height: int, msg_index: int, is_overview: bool) -> int:
        tokens = estimate_image_tokens(width, height)
        self.total_visual_tokens_used += tokens
        self.history_image_records.append(
            {
                "msg_index": msg_index,
                "is_overview": is_overview,
                "tokens": tokens,
                "pruned": False,
            }
        )
        return tokens

    def prune_messages_in_place(self, messages: List[Dict[str, Any]]) -> int:
        """保留最新的 max_images_in_context 张图像，将更早期的低倍/历史图像替换为文本占位符以节省 Token。"""
        active = [r for r in self.history_image_records if not r["pruned"]]
        pruned_count = 0
        while len(active) > self.max_images_in_context:
            # 优先淘汰早期概览图
            target = next((r for r in active if r["is_overview"]), active[0])
            idx = target["msg_index"]
            msg = messages[idx]
            if isinstance(msg.get("content"), list):
                new_content = []
                for part in msg["content"]:
                    if part.get("type") == "image_url":
                        new_content.append(
                            {"type": "text", "text": "[已折叠历史图像以节省视觉 Token，关键证据已写入文字摘要]"}
                        )
                    else:
                        new_content.append(part)
                msg["content"] = new_content
            target["pruned"] = True
            active.remove(target)
            pruned_count += 1
        return pruned_count
