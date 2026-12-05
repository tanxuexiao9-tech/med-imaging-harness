from __future__ import annotations

import json
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from med_harness.agent.compress import DEFAULT_KEEP, compress_history
from med_harness.chats.store import ChatStore


class SerialSSEEmitter:
    """
    串行化 SSE 发射器（遵循工程规则 9）：
    - 使用线程锁保证所有 SSE 帧严格串行写入，杜绝并发交错损坏
    - 维护单调递增 sec（从 1 开始），done 帧 sec 固定为 None
    - 同时兼容 event: <type> + data: {"type": <type>, ...}，新老客户端均可解析
    """

    def __init__(self, writer: Callable[[bytes], None], flusher: Optional[Callable[[], None]] = None):
        self._writer = writer
        self._flusher = flusher
        self._lock = threading.Lock()
        self._sec = 0

    def next_sec(self) -> int:
        with self._lock:
            self._sec += 1
            return self._sec

    def emit(self, ev_type: str, payload: Optional[Dict[str, Any]] = None) -> None:
        body: Dict[str, Any] = {"type": ev_type}
        if payload:
            body.update(payload)
        raw = f"event: {ev_type}\ndata: {json.dumps(body, ensure_ascii=False)}\n\n".encode("utf-8")
        with self._lock:
            self._writer(raw)
            if self._flusher:
                self._flusher()

    def emit_token(self, text: str) -> int:
        sec = self.next_sec()
        self.emit("token", {"sec": sec, "data": text})
        return sec

    def emit_done(self, content: str, extra: Optional[Dict[str, Any]] = None) -> None:
        payload: Dict[str, Any] = {"sec": None, "content": content}
        if extra:
            payload.update(extra)
        self.emit("done", payload)


def message_turn(
    *,
    chat_store: ChatStore,
    user_id: str,
    text: str,
    emit: Callable[[str, Dict[str, Any]], None],
    run_agent_fn: Callable[[List[Dict[str, Any]], Callable[[str], None]], Dict[str, Any]],
    chat_id: Optional[str] = None,
    case_id: Optional[str] = None,
    modality: Optional[str] = None,
    summarizer_fn: Optional[Callable[[List[Dict[str, Any]]], str]] = None,
    keep: int = DEFAULT_KEEP,
    compress_threshold: Optional[int] = None,
) -> str:
    """
    一轮对话全链路编排（严格对齐 turn.ts）：
    1. 校验用户与输入合法性、会话归属（越权 403）
    2. 无 chatId 自动开新会话，首帧立刻回 {type: "chat", chatId}
    3. 原子上 running 锁（冲突 409），finally 必解锁
    4. 写 user 消息 -> 读全量历史 -> 超阈值走安全切分模型摘要 -> replaceHistory + emit("summarize")
    5. 跑 Agent Loop，逐块输出 {type: "token", sec: 1,2,...}
    6. 写 assistant 消息 -> 落 turn_traces tracing 日志 -> 发射结束帧 {type: "done", sec: null, content}
    """
    clean_text = (text or "").strip()
    if not clean_text:
        raise ValueError("消息内容不能为空")

    chat_store.ensure_user(user_id)

    if chat_id:
        chat_store.get_chat(user_id, chat_id)
        active_chat_id = chat_id
    else:
        active_chat_id = chat_store.open_chat(
            user_id=user_id,
            title=clean_text[:30],
            case_id=case_id,
            modality=modality,
        )

    # 先上锁再发射首帧或写入，防止两个端并发写乱同一会话历史
    chat_store.lock_chat(active_chat_id)
    t0 = time.perf_counter()
    summarized = False

    try:
        emit("chat", {"chatId": active_chat_id})
        chat_store.append_message(active_chat_id, {"role": "user", "content": clean_text})

        stored = chat_store.get_history(active_chat_id)
        comp = compress_history(
            stored,
            summarizer_fn=summarizer_fn,
            keep=keep,
            trigger_threshold=compress_threshold,
        )
        if comp.summarized:
            summarized = True
            chat_store.replace_history(active_chat_id, comp.messages)
            emit("summarize", {"chatId": active_chat_id, "summary": comp.summary})
            context_history = comp.messages
        else:
            context_history = stored

        sec_counter = 0

        def _on_data(chunk: str) -> None:
            nonlocal sec_counter
            if not chunk:
                return
            sec_counter += 1
            emit("token", {"sec": sec_counter, "data": chunk})

        agent_out = run_agent_fn(context_history, _on_data)
        answer = str(agent_out.get("content", "") or "")
        finish_reason = agent_out.get("finish_reason") or "stop"
        prompt_tokens = int(agent_out.get("prompt_tokens", 0))
        completion_tokens = int(agent_out.get("completion_tokens", 0))
        visual_tokens = int(agent_out.get("visual_tokens", 0))
        steps = int(agent_out.get("steps", 1))
        tool_chain = list(agent_out.get("tool_chain") or [])

        chat_store.append_message(active_chat_id, {"role": "assistant", "content": answer})
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        chat_store.record_turn_trace(
            chat_id=active_chat_id,
            user_id=user_id,
            case_id=case_id,
            modality=modality,
            steps=steps,
            tool_chain=tool_chain,
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            visual_tokens=visual_tokens,
            latency_ms=latency_ms,
            summarized=summarized,
        )
        emit(
            "done",
            {
                "sec": None,
                "chatId": active_chat_id,
                "content": answer,
                "finish_reason": finish_reason,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            },
        )
        return active_chat_id
    except Exception as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        try:
            chat_store.record_turn_trace(
                chat_id=active_chat_id,
                user_id=user_id,
                case_id=case_id,
                modality=modality,
                latency_ms=latency_ms,
                summarized=summarized,
                error_message=str(exc),
            )
        except Exception:
            pass
        emit("error", {"chatId": active_chat_id, "message": str(exc), "error": str(exc)})
        raise
    finally:
        chat_store.unlock_chat(active_chat_id)
