from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from .cache import LocalResultCache
from .task_queue import AsyncTaskQueue, TaskRecord

ALLOWED_UPLOAD_EXTENSIONS = {
    ".dcm", ".nii", ".gz", ".npz", ".mp4", ".avi", ".mov", ".mkv",
    ".tif", ".tiff", ".svs", ".ndpi", ".mrxs", ".png", ".jpg", ".jpeg", ".bmp",
}
DEFAULT_MAX_UPLOAD_BYTES = 512 * 1024 * 1024  # 512 MB


def mask_sensitive_text(text: str) -> str:
    """脱敏日志中的 API Key / Bearer Token，严禁明文落盘。"""
    masked = re.sub(r"(sk-[A-Za-z0-9_\-]{6,})", "sk-***REDACTED***", str(text))
    masked = re.sub(r"(Bearer\s+)[A-Za-z0-9_\-\.]{6,}", r"\1***REDACTED***", masked, flags=re.IGNORECASE)
    return masked


def validate_upload_file(filename: str, byte_size: int, max_bytes: int = DEFAULT_MAX_UPLOAD_BYTES) -> None:
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise ValueError(f"不支持的文件类型 `{ext}`，允许类型：{sorted(ALLOWED_UPLOAD_EXTENSIONS)}")
    if byte_size <= 0:
        raise ValueError(f"上传文件 `{filename}` 为空")
    if byte_size > max_bytes:
        raise ValueError(f"上传文件 `{filename}` 超过大小上限 ({max_bytes // (1024 * 1024)} MB)")


def cleanup_temp_uploads(uploads_dir: Path, keep_recent: int = 5) -> Dict[str, Any]:
    """清理临时上传病例目录，保留最近 N 次，返回释放的目录与字节数。"""
    if not uploads_dir.exists():
        return {"removed_dirs": 0, "freed_bytes": 0}
    import shutil

    dirs = sorted([p for p in uploads_dir.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime, reverse=True)
    to_remove = dirs[max(0, int(keep_recent)):]
    removed = 0
    freed = 0
    for d in to_remove:
        for f in d.rglob("*"):
            if f.is_file():
                freed += f.stat().st_size
        shutil.rmtree(d, ignore_errors=True)
        removed += 1
    return {"removed_dirs": removed, "freed_bytes": freed}


class InferenceService:
    """统一推理调度服务：组合 AsyncTaskQueue 与 LocalResultCache。"""

    def __init__(self, max_workers: int = 2) -> None:
        self.queue = AsyncTaskQueue(max_workers=max_workers)
        self.cache = LocalResultCache(max_items=256, ttl_seconds=1800.0)

    def submit_case_task(
        self,
        fn: Any,
        *args: Any,
        timeout_seconds: float = 180.0,
        max_retries: int = 1,
        **kwargs: Any,
    ) -> TaskRecord:
        return self.queue.submit(
            "case_diagnosis",
            fn,
            *args,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            **kwargs,
        )

    def get_task(self, task_id: str) -> Optional[Dict[str, Any]]:
        return self.queue.get_status(task_id)

    def cancel_task(self, task_id: str) -> Dict[str, Any]:
        return self.queue.cancel(task_id)

    def list_tasks(self, limit: int = 20) -> Iterable[Dict[str, Any]]:
        return self.queue.list_tasks(limit=limit)
