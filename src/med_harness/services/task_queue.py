from __future__ import annotations

import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional

TaskStatus = Literal["pending", "running", "completed", "failed", "cancelled", "timeout"]


@dataclass
class TaskRecord:
    task_id: str
    task_type: str
    status: TaskStatus = "pending"
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    retries_used: int = 0
    max_retries: int = 1
    timeout_seconds: float = 180.0
    progress_stage: str = "queued"
    result: Optional[Any] = None
    error: Optional[str] = None
    cancelled: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task_type": self.task_type,
            "status": self.status,
            "progress_stage": self.progress_stage,
            "retries_used": self.retries_used,
            "max_retries": self.max_retries,
            "timeout_seconds": self.timeout_seconds,
            "created_at": round(self.created_at, 3),
            "started_at": round(self.started_at, 3) if self.started_at else None,
            "finished_at": round(self.finished_at, 3) if self.finished_at else None,
            "error": self.error,
            "has_result": self.result is not None,
        }


class AsyncTaskQueue:
    """
    异步推理任务队列（任务 13）：
    - 不阻塞 Web 主线程
    - 支持 pending / running / completed / failed / cancelled / timeout 六种状态
    - 支持任务状态查询、取消、单次超时与有限重试
    """

    def __init__(self, max_workers: int = 2) -> None:
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="med-task")
        self._lock = threading.Lock()
        self._tasks: Dict[str, TaskRecord] = {}
        self._futures: Dict[str, Future[Any]] = {}

    def submit(
        self,
        task_type: str,
        fn: Callable[..., Any],
        *args: Any,
        timeout_seconds: float = 180.0,
        max_retries: int = 1,
        **kwargs: Any,
    ) -> TaskRecord:
        tid = f"TASK-{uuid.uuid4().hex[:10].upper()}"
        rec = TaskRecord(
            task_id=tid,
            task_type=task_type,
            timeout_seconds=float(timeout_seconds),
            max_retries=max(0, int(max_retries)),
        )
        with self._lock:
            self._tasks[tid] = rec

        def _runner() -> None:
            with self._lock:
                if rec.cancelled:
                    rec.status = "cancelled"
                    rec.finished_at = time.time()
                    return
                rec.status = "running"
                rec.started_at = time.time()
                rec.progress_stage = "running"

            attempts = 0
            while True:
                if rec.cancelled:
                    with self._lock:
                        rec.status = "cancelled"
                        rec.finished_at = time.time()
                    return
                inner_pool = ThreadPoolExecutor(max_workers=1)
                fut = inner_pool.submit(fn, *args, **kwargs)
                try:
                    out = fut.result(timeout=rec.timeout_seconds)
                    with self._lock:
                        if rec.cancelled:
                            rec.status = "cancelled"
                        else:
                            rec.status = "completed"
                            rec.result = out
                            rec.progress_stage = "completed"
                        rec.finished_at = time.time()
                    return
                except FuturesTimeoutError:
                    fut.cancel()
                    if attempts < rec.max_retries and not rec.cancelled:
                        attempts += 1
                        with self._lock:
                            rec.retries_used = attempts
                        continue
                    with self._lock:
                        rec.status = "timeout"
                        rec.error = f"任务执行超时（>{rec.timeout_seconds}s）"
                        rec.finished_at = time.time()
                    return
                except Exception as exc:
                    if attempts < rec.max_retries and not rec.cancelled:
                        attempts += 1
                        with self._lock:
                            rec.retries_used = attempts
                        continue
                    with self._lock:
                        rec.status = "cancelled" if rec.cancelled else "failed"
                        rec.error = str(exc)
                        rec.finished_at = time.time()
                    return
                finally:
                    inner_pool.shutdown(wait=False)

        fut = self._executor.submit(_runner)
        with self._lock:
            self._futures[tid] = fut
        return rec

    def get_status(self, task_id: str, include_result: bool = True) -> Optional[Dict[str, Any]]:
        with self._lock:
            rec = self._tasks.get(task_id)
            if rec is None:
                return None
            data = rec.to_dict()
            if include_result and rec.result is not None:
                data["result"] = rec.result
            return data

    def cancel(self, task_id: str) -> Dict[str, Any]:
        with self._lock:
            rec = self._tasks.get(task_id)
            if rec is None:
                return {"found": False, "error": f"未找到任务 {task_id}"}
            if rec.status in ("completed", "failed", "timeout", "cancelled"):
                return {"found": True, "cancelled": False, "status": rec.status}
            rec.cancelled = True
            fut = self._futures.get(task_id)
            if fut and fut.cancel():
                rec.status = "cancelled"
                rec.finished_at = time.time()
            else:
                rec.status = "cancelled"
                rec.finished_at = time.time()
            return {"found": True, "cancelled": True, "status": rec.status}

    def list_tasks(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            recs = sorted(self._tasks.values(), key=lambda r: r.created_at, reverse=True)[:limit]
            return [r.to_dict() for r in recs]

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False)
