from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from med_harness.db.database import Database


class ChatStoreError(Exception):
    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status


class ChatUnauthorizedError(ChatStoreError):
    def __init__(self, message: str = "用户未认证或不存在"):
        super().__init__("UNAUTHORIZED", message, status=401)


class ChatNotFoundError(ChatStoreError):
    def __init__(self, message: str = "会话不存在"):
        super().__init__("NOT_FOUND", message, status=404)


class ChatForbiddenError(ChatStoreError):
    def __init__(self, message: str = "无权访问他人会话"):
        super().__init__("FORBIDDEN", message, status=403)


class ChatBusyError(ChatStoreError):
    def __init__(self, message: str = "当前会话正在处理中，请等待本轮完成后再发送"):
        super().__init__("CHAT_BUSY", message, status=409)


@dataclass(frozen=True)
class ChatRecord:
    id: str
    user_id: str
    title: Optional[str]
    case_id: Optional[str]
    modality: Optional[str]
    running: bool
    created_at: str
    updated_at: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "chatId": self.id,
            "userId": self.user_id,
            "title": self.title,
            "case_id": self.case_id,
            "modality": self.modality,
            "running": self.running,
            "createdAt": self.created_at,
            "updatedAt": self.updated_at,
        }


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _serialize_content(content: Any) -> Optional[str]:
    if content is None:
        return None
    if isinstance(content, str):
        return content
    return json.dumps(content, ensure_ascii=False)


def _deserialize_content(raw: Optional[str]) -> Any:
    if raw is None:
        return ""
    if raw.startswith("[") or raw.startswith("{"):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return parsed
        except Exception:
            pass
    return raw


class ChatStore:
    """
    AI 对话窗口与消息持久化仓储（严格遵循工程规则 1/5/8）：
    - 历史不存全局变量，按 chatId 落 SQLite
    - get_chat 严格做 userId 归属校验（越权返回 403）
    - lock_chat 使用条件更新原子抢锁，同一会话串行执行
    """

    def __init__(self, db: Database):
        self.db = db

    def ensure_user(self, user_id: str) -> None:
        with self.db.connection() as conn:
            row = conn.execute("SELECT id FROM users WHERE id = ? LIMIT 1", (user_id,)).fetchone()
        if row is None:
            raise ChatUnauthorizedError()

    def open_chat(
        self,
        user_id: str,
        title: Optional[str] = None,
        case_id: Optional[str] = None,
        modality: Optional[str] = None,
    ) -> str:
        self.ensure_user(user_id)
        now = _utc_now()
        chat_id = f"chat_{uuid.uuid4().hex}"
        clean_title = (title or "").strip()[:60] or None
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO chats (id, user_id, title, case_id, modality, running, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (chat_id, user_id, clean_title, case_id, modality, now, now),
            )
        return chat_id

    def get_chat(self, user_id: str, chat_id: str) -> ChatRecord:
        with self.db.connection() as conn:
            row = conn.execute("SELECT * FROM chats WHERE id = ? LIMIT 1", (chat_id,)).fetchone()
        if row is None:
            raise ChatNotFoundError(f"会话不存在: {chat_id}")
        if str(row["user_id"]) != user_id:
            raise ChatForbiddenError()
        return self._row_to_record(row)

    def list_chats(self, user_id: str, limit: int = 50) -> List[ChatRecord]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM chats WHERE user_id = ? ORDER BY updated_at DESC LIMIT ?",
                (user_id, max(1, min(limit, 200))),
            ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def lock_chat(self, chat_id: str) -> None:
        """原子条件更新上锁：running=0 -> running=1，抢锁失败抛出 409 CHAT_BUSY。"""
        now = _utc_now()
        with self.db.transaction() as conn:
            cur = conn.execute(
                "UPDATE chats SET running = 1, updated_at = ? WHERE id = ? AND running = 0",
                (now, chat_id),
            )
            if cur.rowcount == 0:
                exists = conn.execute("SELECT id FROM chats WHERE id = ? LIMIT 1", (chat_id,)).fetchone()
                if exists is None:
                    raise ChatNotFoundError(f"会话不存在: {chat_id}")
                raise ChatBusyError()

    def unlock_chat(self, chat_id: str) -> None:
        now = _utc_now()
        with self.db.transaction() as conn:
            conn.execute("UPDATE chats SET running = 0, updated_at = ? WHERE id = ?", (now, chat_id))

    def append_message(self, chat_id: str, message: Dict[str, Any]) -> int:
        now = _utc_now()
        tool_calls_json = (
            json.dumps(message["tool_calls"], ensure_ascii=False) if message.get("tool_calls") else None
        )
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(seq), 0) AS max_seq FROM chat_messages WHERE chat_id = ?",
                (chat_id,),
            ).fetchone()
            seq = int(row["max_seq"]) + 1
            conn.execute(
                """
                INSERT INTO chat_messages (chat_id, seq, role, content, tool_calls, tool_call_id, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    chat_id,
                    seq,
                    str(message.get("role", "user")),
                    _serialize_content(message.get("content")),
                    tool_calls_json,
                    message.get("tool_call_id"),
                    now,
                ),
            )
            conn.execute("UPDATE chats SET updated_at = ? WHERE id = ?", (now, chat_id))
        return seq

    def get_history(self, chat_id: str) -> List[Dict[str, Any]]:
        """按 seq 升序全量读取历史，不做隐式截断。"""
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT role, content, tool_calls, tool_call_id FROM chat_messages WHERE chat_id = ? ORDER BY seq ASC",
                (chat_id,),
            ).fetchall()
        messages: List[Dict[str, Any]] = []
        for row in rows:
            msg: Dict[str, Any] = {
                "role": str(row["role"]),
                "content": _deserialize_content(row["content"]),
            }
            if row["tool_calls"]:
                try:
                    msg["tool_calls"] = json.loads(str(row["tool_calls"]))
                except Exception:
                    pass
            if row["tool_call_id"]:
                msg["tool_call_id"] = str(row["tool_call_id"])
            messages.append(msg)
        return messages

    def replace_history(self, chat_id: str, messages: List[Dict[str, Any]]) -> None:
        """上下文压缩后在单个事务内整体替换历史，保证 seq 连续。"""
        now = _utc_now()
        with self.db.transaction() as conn:
            conn.execute("DELETE FROM chat_messages WHERE chat_id = ?", (chat_id,))
            for seq, message in enumerate(messages, start=1):
                tool_calls_json = (
                    json.dumps(message["tool_calls"], ensure_ascii=False) if message.get("tool_calls") else None
                )
                conn.execute(
                    """
                    INSERT INTO chat_messages (chat_id, seq, role, content, tool_calls, tool_call_id, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chat_id,
                        seq,
                        str(message.get("role", "user")),
                        _serialize_content(message.get("content")),
                        tool_calls_json,
                        message.get("tool_call_id"),
                        now,
                    ),
                )
            conn.execute("UPDATE chats SET updated_at = ? WHERE id = ?", (now, chat_id))

    def record_turn_trace(
        self,
        *,
        chat_id: str,
        user_id: str,
        case_id: Optional[str] = None,
        modality: Optional[str] = None,
        steps: int = 0,
        tool_chain: Optional[List[Dict[str, Any]]] = None,
        finish_reason: Optional[str] = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        visual_tokens: int = 0,
        latency_ms: float = 0.0,
        summarized: bool = False,
        error_message: Optional[str] = None,
    ) -> int:
        now = _utc_now()
        with self.db.transaction() as conn:
            cur = conn.execute(
                """
                INSERT INTO turn_traces (
                    chat_id, user_id, case_id, modality, steps, tool_chain_json,
                    finish_reason, prompt_tokens, completion_tokens, visual_tokens,
                    latency_ms, summarized, error_message, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    chat_id,
                    user_id,
                    case_id,
                    modality,
                    int(steps),
                    json.dumps(tool_chain or [], ensure_ascii=False),
                    finish_reason,
                    int(prompt_tokens),
                    int(completion_tokens),
                    int(visual_tokens),
                    round(float(latency_ms), 2),
                    1 if summarized else 0,
                    error_message,
                    now,
                ),
            )
            return int(cur.lastrowid or 0)

    def list_turn_traces(self, user_id: str, chat_id: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        with self.db.connection() as conn:
            if chat_id:
                rows = conn.execute(
                    """
                    SELECT * FROM turn_traces
                    WHERE user_id = ? AND chat_id = ?
                    ORDER BY id DESC LIMIT ?
                    """,
                    (user_id, chat_id, max(1, min(limit, 200))),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM turn_traces WHERE user_id = ? ORDER BY id DESC LIMIT ?",
                    (user_id, max(1, min(limit, 200))),
                ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            out.append(
                {
                    "id": int(r["id"]),
                    "chatId": str(r["chat_id"]),
                    "userId": str(r["user_id"]),
                    "case_id": r["case_id"],
                    "modality": r["modality"],
                    "steps": int(r["steps"]),
                    "tool_chain": json.loads(str(r["tool_chain_json"] or "[]")),
                    "finish_reason": r["finish_reason"],
                    "prompt_tokens": int(r["prompt_tokens"]),
                    "completion_tokens": int(r["completion_tokens"]),
                    "visual_tokens": int(r["visual_tokens"]),
                    "latency_ms": float(r["latency_ms"]),
                    "summarized": bool(r["summarized"]),
                    "error_message": r["error_message"],
                    "createdAt": str(r["created_at"]),
                }
            )
        return out

    @staticmethod
    def _row_to_record(row: Any) -> ChatRecord:
        return ChatRecord(
            id=str(row["id"]),
            user_id=str(row["user_id"]),
            title=row["title"],
            case_id=row["case_id"],
            modality=row["modality"],
            running=bool(row["running"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )
