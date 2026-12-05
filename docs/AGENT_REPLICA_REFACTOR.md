# Med-Imaging-Harness 商业化 Agent 架构重构说明

本次重构对照 `agent-dev-replica` 技能中的十步路线、CS 分层架构与 12 条工程铁律，对原 `med-imaging-harness` 进行了系统性升级。

## 技术栈偏离说明
- `agent-dev-replica` 规范默认栈为 Node + TypeScript + Hono + Drizzle + better-auth + SQLite。
- `med-imaging-harness` 核心医疗影像处理依赖 Python 生态（NumPy、Pillow、OpenCV、Pydantic、pydicom、nibabel 及 52 个既有 Python 测试）。
- 因此遵循铁律 #1「既有项目若是其他栈，先说明偏离点再动手」，**保留 Python 3.11 + 标准库 `sqlite3` (WAL)** 零外部新增依赖，完整复刻其分层架构、表结构与全部 12 条工程铁律。

## 新增与重构模块映射

| 原技能规范模块 | 重构后 Python 模块 | 核心职责 |
|---|---|---|
| `db/schema.ts`, `db/index.ts`, `db/seed.ts` | `src/med_harness/db/database.py`, `seed.py` | SQLite WAL 持久化；`users`/`sessions`/`accounts`/`verifications` 与 `chats`/`chat_messages`/`specialty_profiles`/`turn_traces` 拆表；幂等 seed |
| `auth.ts` | `src/med_harness/auth/service.py` | `scrypt` 密码哈希 + Cookie/Bearer 登录凭证（`session`），与 AI 对话窗口（`chat`）严格隔离 |
| `chats/store.ts` | `src/med_harness/chats/store.py` | `chat_` 前缀会话、`get_chat` 跨账号 403 校验、`lock_chat` 原子 `running` 忙锁（409）、全量 `seq` 历史读写与整体替换、Turn Tracing 落库 |
| `compress.ts` | `src/med_harness/agent/compress.py` | `keep=6` 保留最近历史 + 安全切分点回溯（绝不落在 `tool` 消息上）+ 模型摘要压缩 |
| `core-model/` | `src/med_harness/agent/llm_client.py` | 补齐 `stream_options.include_usage=True`、`finish_reason` 规范化、直接注入 `api_key` 消除 `os.environ` 并发覆盖、`call_once` 摘要接口 |
| `two-agent.ts` | `src/med_harness/core/harness.py`, `agent/prompts.py` | 显式处理 `finish_reason=="length"`、无待执行工具即收敛、非法 JSON 工具参数返回 `INVALID_TOOL_ARGS` 契约、`on_content` 输出解耦、修复 `visual_tokens` 清零 Bug、提示词写死三要素 |
| `turn.ts` | `src/med_harness/agent/turn.py` | `SerialSSEEmitter` 线程安全串行推流（首帧 `chatId`、自增 `sec`、结束帧 `sec: null`）+ `message_turn` 全链路编排 |
| `server.ts` | `src/med_harness/web_server.py` | 接入 `/api/auth/*`、`/api/chats`、`/api/chats/<chatId>`、`/api/messages`、`/api/traces`，升级 `/api/run-case-stream` 串行 SSE 与会话持久化，100% 兼容既有桌面端路由 |

## 验收测试
```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
共 57 项单元测试（原有 52 项 + 新增 5 项架构与验收测试）全部通过。
