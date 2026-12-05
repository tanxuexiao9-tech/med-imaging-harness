from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

DEFAULT_KEEP = 6

SUMMARIZE_SYSTEM_PROMPT = (
    "你是一位严谨的医疗影像上下文压缩助手。请把下面的早期对话历史压缩成简明摘要，"
    "必须保留：病例 ID、影像模态、已核验的 evidence_id 与归一化坐标、核心临床结论、"
    "用户明确提出的关注点与尚未完成的核验事项；不要复述冗余工具调用过程，不要编造未出现的数据。"
)


@dataclass(frozen=True)
class CompressionResult:
    messages: List[Dict[str, Any]]
    summarized: bool
    cut_index: int = 0
    summary: str = ""


def find_safe_cut_index(messages: List[Dict[str, Any]], keep: int = DEFAULT_KEEP) -> int:
    """
    计算安全切分点（遵循工程规则 10）：
    1. 最近 keep 条完整保留。
    2. 切分点绝不能落在 tool 消息上（往前回溯，直到 tail[0] 不是 tool），
       避免拆散 assistant(tool_calls) 与 tool(tool_call_id) 产生「孤儿工具结果」。
    """
    if len(messages) <= keep:
        return 0
    cut = len(messages) - keep
    while cut > 0 and messages[cut].get("role") == "tool":
        cut -= 1
    return cut


def _strip_heavy_images_for_summary(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    cleaned: List[Dict[str, Any]] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            parts = []
            for p in content:
                if isinstance(p, dict) and p.get("type") == "image_url":
                    parts.append({"type": "text", "text": "[历史影像图已省略]"})
                else:
                    parts.append(p)
            cleaned.append({**msg, "content": parts})
        else:
            cleaned.append(msg)
    return cleaned


def _fallback_deterministic_summary(head: List[Dict[str, Any]]) -> str:
    """当离线 Mock 或摘要调用失败时的确定性兜底摘要，保证主链路不中断。"""
    bullets: List[str] = []
    for m in head:
        role = m.get("role", "unknown")
        content = m.get("content")
        if isinstance(content, list):
            text = " ".join(str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text")
        else:
            text = str(content or "")
        text = " ".join(text.split())
        if text:
            bullets.append(f"- [{role}] {text[:160]}")
    return "\n".join(bullets[-8:]) if bullets else "已压缩早期对话记录。"


def compress_history(
    messages: List[Dict[str, Any]],
    summarizer_fn: Optional[Callable[[List[Dict[str, Any]]], str]] = None,
    *,
    keep: int = DEFAULT_KEEP,
    trigger_threshold: Optional[int] = None,
) -> CompressionResult:
    """
    上下文压缩（对齐 compress.ts）：
    - 不做硬字符串截断，而是把安全切分点之前的早期历史交给模型生成摘要。
    - 压缩后返回 [system(更早对话摘要), ...tail]，由调用方整体替换库内历史并通知客户端。
    """
    threshold = trigger_threshold if trigger_threshold is not None else keep
    if len(messages) <= max(keep, threshold):
        return CompressionResult(messages=list(messages), summarized=False)

    cut = find_safe_cut_index(messages, keep=keep)
    if cut <= 0:
        return CompressionResult(messages=list(messages), summarized=False)

    head = messages[:cut]
    tail = messages[cut:]
    compact_head = _strip_heavy_images_for_summary(head)

    summary_text = ""
    if summarizer_fn is not None:
        try:
            summary_prompt = [
                {"role": "system", "content": SUMMARIZE_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(compact_head, ensure_ascii=False)},
            ]
            summary_text = (summarizer_fn(summary_prompt) or "").strip()
        except Exception:
            summary_text = ""

    if not summary_text:
        summary_text = _fallback_deterministic_summary(compact_head)

    compacted = [{"role": "system", "content": f"更早对话的摘要：\n{summary_text}"}, *tail]
    return CompressionResult(
        messages=compacted,
        summarized=True,
        cut_index=cut,
        summary=summary_text,
    )
