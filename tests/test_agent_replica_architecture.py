import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from med_harness.agent.compress import compress_history, find_safe_cut_index
from med_harness.agent.llm_client import LLMResponse, OpenAICompatibleVLMClient
from med_harness.chats import ChatBusyError, ChatForbiddenError, ChatStore
from med_harness.core.harness import MedHarness
from med_harness.db import Database, get_default_db_path, seed_database
from med_harness.eval.generate_synthetic import generate_all_cases
from med_harness.tools.sandbox import CaseSandbox
from med_harness.web_server import create_studio_server


class _LengthTruncatedModel:
    def __init__(self) -> None:
        self.calls = 0

    def chat(self, messages, tools=None, on_reasoning=None, on_content=None):
        self.calls += 1
        partial = "右侧肺结节初步观察结果（已截断）"
        if on_content:
            on_content(partial)
        return LLMResponse(
            content=partial,
            tool_calls=[{"id": "c_trunc", "type": "function", "function": {"name": "navigate_3d_volume", "arguments": "{}"}}],
            prompt_tokens=120,
            completion_tokens=40,
            finish_reason="length",
        )


class _MalformedArgsThenRecoverModel:
    def __init__(self, case_id: str) -> None:
        self.case_id = case_id
        self.calls = 0
        self.seen_tool_error = False

    def chat(self, messages, tools=None, on_reasoning=None, on_content=None):
        self.calls += 1
        if self.calls == 1:
            return LLMResponse(
                content=None,
                tool_calls=[
                    {
                        "id": "bad_1",
                        "type": "function",
                        "function": {"name": "navigate_3d_volume", "arguments": "{not-valid-json"},
                    }
                ],
                finish_reason="tool_calls",
            )
        for m in messages:
            if m.get("role") == "tool" and "INVALID_TOOL_ARGS" in str(m.get("content", "")):
                self.seen_tool_error = True
        final_json = json.dumps(
            {
                "case_id": self.case_id,
                "modality": "ct_3d",
                "primary_diagnosis": "已从非法参数错误恢复并完成评估",
                "differential_diagnoses": [],
                "confidence": 0.72,
                "evidences": [],
                "reasoning_summary": "收到参数错误契约后已停止错误调用。",
            },
            ensure_ascii=False,
        )
        return LLMResponse(content=final_json, tool_calls=[], finish_reason="stop")


class TestAgentReplicaArchitecture(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.work_dir = Path(self._tmp.name)
        self.server = create_studio_server(host="127.0.0.1", port=0, work_dir=self.work_dir)
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._tmp.cleanup()

    def _request_json(self, method: str, path: str, payload=None, token: str | None = None):
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(f"{self.base_url}{path}", data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return r.status, json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode("utf-8"))

    def _post_sse(self, path: str, payload: dict, token: str | None = None):
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                ct = r.headers.get("Content-Type", "")
                raw = r.read().decode("utf-8")
                events = []
                for block in raw.split("\n\n"):
                    for line in block.splitlines():
                        if line.startswith("data:"):
                            events.append(json.loads(line[5:].strip()))
                return r.status, ct, events
        except urllib.error.HTTPError as e:
            return e.code, e.headers.get("Content-Type", ""), json.loads(e.read().decode("utf-8"))

    def test_auth_multi_account_isolation_and_cross_device_restore(self) -> None:
        # 未登录访问 /api/chats -> 401
        st0, _ = self._request_json("GET", "/api/chats")
        self.assertEqual(st0, 401)

        # 注册用户 A 和用户 B
        st_a, res_a = self._request_json("POST", "/api/auth/sign-up", {"email": "alice@hospital.org", "password": "password123", "name": "Alice"})
        self.assertEqual(st_a, 201)
        tok_a = res_a["token"]

        st_b, res_b = self._request_json("POST", "/api/auth/sign-up", {"email": "bob@hospital.org", "password": "password123", "name": "Bob"})
        self.assertEqual(st_b, 201)
        tok_b = res_b["token"]

        # A 发送消息，验证 SSE 首帧 chatId、自增 sec、结束帧 sec=null
        st_sse, ct, events = self._post_sse("/api/messages", {"text": "请帮我追踪右肺上叶结节"}, token=tok_a)
        self.assertEqual(st_sse, 200)
        self.assertIn("text/event-stream", ct)
        self.assertEqual(events[0]["type"], "chat")
        chat_id = events[0]["chatId"]
        self.assertTrue(chat_id.startswith("chat_"))

        token_secs = [e["sec"] for e in events if e["type"] == "token"]
        self.assertGreaterEqual(len(token_secs), 1)
        self.assertEqual(token_secs, list(range(1, len(token_secs) + 1)))

        done_ev = next(e for e in events if e["type"] == "done")
        self.assertIsNone(done_ev["sec"])
        self.assertTrue(len(done_ev["content"]) > 0)

        # B 看不到 A 的会话，且拿 A 的 chatId 直接 403
        st_blist, blist = self._request_json("GET", "/api/chats", token=tok_b)
        self.assertEqual(st_blist, 200)
        self.assertEqual(blist["chats"], [])

        st_bget, _ = self._request_json("GET", f"/api/chats/{chat_id}", token=tok_b)
        self.assertEqual(st_bget, 403)

        st_bmsg, _, bmsg_err = self._post_sse("/api/messages", {"chatId": chat_id, "text": "越权提问"}, token=tok_b)
        self.assertEqual(st_bmsg, 403)
        self.assertEqual(bmsg_err["code"], "FORBIDDEN")

        # 验收 3：同账号换设备重新登录，完整恢复历史 + Tracing 日志
        st_a2, res_a2 = self._request_json("POST", "/api/auth/sign-in", {"email": "alice@hospital.org", "password": "password123"})
        self.assertEqual(st_a2, 200)
        tok_a2 = res_a2["token"]

        st_hist, hist = self._request_json("GET", f"/api/chats/{chat_id}", token=tok_a2)
        self.assertEqual(st_hist, 200)
        self.assertEqual(len(hist["messages"]), 2)
        self.assertEqual(hist["messages"][0]["role"], "user")
        self.assertEqual(hist["messages"][1]["role"], "assistant")

        st_tr, tr = self._request_json("GET", f"/api/traces?chatId={chat_id}", token=tok_a2)
        self.assertEqual(st_tr, 200)
        self.assertEqual(len(tr["traces"]), 1)
        self.assertEqual(tr["traces"][0]["finish_reason"], "stop")

    def test_persistence_survives_restart_and_atomic_chat_lock(self) -> None:
        db1 = Database(get_default_db_path(self.work_dir))
        seed_database(db1)
        store1 = ChatStore(db1)
        cid = store1.open_chat("user_local_doctor", title="重启测试")
        store1.append_message(cid, {"role": "user", "content": "第一轮问题"})
        store1.append_message(cid, {"role": "assistant", "content": "第一轮回答"})

        # 模拟进程重启：重新实例化 Database 与 ChatStore
        db2 = Database(get_default_db_path(self.work_dir))
        store2 = ChatStore(db2)
        hist = store2.get_history(cid)
        self.assertEqual(len(hist), 2)
        self.assertEqual(hist[0]["content"], "第一轮问题")

        # 原子忙锁测试
        store2.lock_chat(cid)
        with self.assertRaises(ChatBusyError):
            store2.lock_chat(cid)
        store2.unlock_chat(cid)
        store2.lock_chat(cid)
        store2.unlock_chat(cid)

    def test_safe_context_compression_never_splits_tool_messages(self) -> None:
        # 构造 10 条消息，让 length - keep (= 4) 恰好落在 role='tool' 上
        msgs = [
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "navigate_3d_volume", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "t1", "content": '{"slice": 28}'},  # index 4!
            {"role": "assistant", "content": "a2"},
            {"role": "user", "content": "u3"},
            {"role": "assistant", "content": "a3"},
            {"role": "user", "content": "u4"},
            {"role": "assistant", "content": "a4"},
        ]
        cut = find_safe_cut_index(msgs, keep=6)
        self.assertNotEqual(msgs[cut]["role"], "tool")
        self.assertEqual(cut, 3)

        called = {"flag": False}

        def _fake_summarizer(prompt_msgs):
            called["flag"] = True
            return "病例 CT 早期摘要：已定位右肺上叶结节。"

        res = compress_history(msgs, summarizer_fn=_fake_summarizer, keep=6)
        self.assertTrue(res.summarized)
        self.assertTrue(called["flag"])
        self.assertEqual(res.messages[0]["role"], "system")
        self.assertIn("更早对话的摘要", res.messages[0]["content"])
        self.assertNotEqual(res.messages[1]["role"], "tool")

    def test_harness_finish_reason_length_and_invalid_json_contract(self) -> None:
        samples_dir = self.work_dir / "synth"
        manifest = generate_all_cases(samples_dir)
        ct_item = next(x for x in manifest if x["modality"] == "ct_3d")

        # 1. finish_reason == "length" 直接返回已生成内容，不续跑工具
        sb1 = CaseSandbox(ct_item["case_id"], ct_item["modality"], samples_dir / ct_item["file_path"])
        trunc_model = _LengthTruncatedModel()
        res1 = MedHarness(model_plugin=trunc_model, max_steps=5).run(sb1)
        self.assertEqual(trunc_model.calls, 1)
        self.assertEqual(res1.finish_reason, "length")
        self.assertIn("已截断", res1.report.primary_diagnosis)
        # 同时验证 visual_tokens 修复（不再被清零）
        self.assertGreater(res1.task_state["token_accounting"]["visual_tokens"], 0)

        # 2. 非法 JSON 工具参数返回结构化异常契约，模型可见并自纠
        sb2 = CaseSandbox(ct_item["case_id"], ct_item["modality"], samples_dir / ct_item["file_path"])
        recover_model = _MalformedArgsThenRecoverModel(ct_item["case_id"])
        res2 = MedHarness(model_plugin=recover_model, max_steps=5).run(sb2)
        self.assertTrue(recover_model.seen_tool_error)
        self.assertEqual(res2.finish_reason, "stop")

    def test_invalid_json_body_returns_400(self) -> None:
        req = urllib.request.Request(
            f"{self.base_url}/api/auth/sign-in",
            data=b"{bad json",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req, timeout=10)
        self.assertEqual(ctx.exception.code, 400)


    def test_lesion_five_dim_profile_annotated_image_and_medical_report(self) -> None:
        st, ct, events = self._post_sse(
            "/api/run-case-stream",
            {
                "chat_mode": "agent_case",
                "profile_key": "ct_lung_nodule",
                "sample_id": "CT_LUNG_001",
                "custom_path": "",
                "user_query": "评估病灶性质、密度高低、大小、边缘是否光滑及生物活动度，并输出医学报告",
            },
        )
        self.assertEqual(st, 200)
        final_ev = next(e for e in events if e["type"] == "final")
        prof = final_ev["lesion_profile"]
        for key in ("lesion_nature", "density_level", "size_summary", "margin_smoothness", "biological_activity"):
            self.assertTrue(prof.get(key), f"Missing lesion_profile field: {key}")
        self.assertTrue(final_ev.get("annotated_image_b64") and len(final_ev["annotated_image_b64"]) > 1000)
        self.assertIn("病灶性质", final_ev["medical_report_markdown"])
        self.assertIn("生物活动度", final_ev["medical_report_html"])
        self.assertIn("data:image/png;base64,", final_ev["medical_report_html"])

    def test_real_model_nudge_and_committed_evidence_binding_prevents_false_insufficient_evidence(self) -> None:
        samples_dir = self.work_dir / "synth_nudge"
        manifest = generate_all_cases(samples_dir)
        ct_item = next(x for x in manifest if x["modality"] == "ct_3d")

        class _ForgetCommitFirstModel:
            def __init__(self, case_id: str) -> None:
                self.case_id = case_id
                self.calls = 0

            def chat(self, messages, tools=None, on_reasoning=None, on_content=None):
                self.calls += 1
                if self.calls == 1:
                    # 第一轮直接想输出文字，忘了调 commit_evidence_and_measure
                    return LLMResponse(content="我看到右肺有一个结节。", tool_calls=[], finish_reason="stop")
                if self.calls == 2:
                    # 收到系统核验提醒后，乖乖调用 commit_evidence_and_measure
                    return LLMResponse(
                        content=None,
                        tool_calls=[
                            {
                                "id": "tc_nudge_1",
                                "type": "function",
                                "function": {
                                    "name": "commit_evidence_and_measure",
                                    "arguments": json.dumps(
                                        {
                                            "case_id": self.case_id,
                                            "modality_anchor": "axial_slice_28",
                                            "bbox_norm": [560, 340, 720, 500],
                                            "finding": "实性高密度结节，边界尚清",
                                        },
                                        ensure_ascii=False,
                                    ),
                                },
                            }
                        ],
                        finish_reason="tool_calls",
                    )
                # 最后一轮输出 Markdown 包裹 JSON 且故意漏写 evidences 数组，验证已提交真实证据自动绑定
                return LLMResponse(
                    content='```json\n{"case_id": "' + self.case_id + '", "modality": "ct_3d", "primary_diagnosis": "肺实性结节", "confidence": 0.88, "reasoning_summary": "已核验"}\n```',
                    tool_calls=[],
                    finish_reason="stop",
                )

        sb = CaseSandbox(ct_item["case_id"], ct_item["modality"], samples_dir / ct_item["file_path"])
        model = _ForgetCommitFirstModel(ct_item["case_id"])
        res = MedHarness(model_plugin=model, max_steps=5).run(sb)
        self.assertEqual(model.calls, 3)
        self.assertEqual(res.report.verification_status, "verified")
        self.assertGreaterEqual(len(res.report.evidences), 1)
        self.assertTrue(res.report.evidences[0].verified)

if __name__ == "__main__":
    unittest.main()
