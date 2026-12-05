from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

from med_harness.tools import load_tool_schemas
from med_harness.tools.sandbox import CaseSandbox

_ACTIVE_SANDBOXES: Dict[str, CaseSandbox] = {}


def _get_or_open_sandbox(args: Dict[str, Any]) -> CaseSandbox:
    case_id = str(args.get("case_id", "default"))
    if case_id in _ACTIVE_SANDBOXES:
        return _ACTIVE_SANDBOXES[case_id]
    file_path = args.get("file_path")
    modality = args.get("modality", "ct_3d")
    if not file_path:
        raise ValueError(f"病例 `{case_id}` 尚未打开，请先调用 inspect_case_overview 或传入 file_path 与 modality。")
    sb = CaseSandbox(case_id=case_id, modality=modality, file_path=Path(file_path))
    _ACTIVE_SANDBOXES[case_id] = sb
    return sb


def _mcp_tools_list() -> list[dict]:
    overview_tool = {
        "name": "inspect_case_overview",
        "description": "打开医疗影像或病理切片病例，提取模态元信息、全局概览与定量特征（候选病灶坐标、峰值切片/帧、HU/回声/核密度指标）。开始诊断任何病例前请先调用此工具。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "case_id": {"type": "string", "description": "病例唯一标识"},
                "modality": {
                    "type": "string",
                    "enum": ["ct_3d", "mri_3d", "ultrasound", "dynamic_video", "wsi_pathology"],
                    "description": "影像模态",
                },
                "file_path": {"type": "string", "description": "本地病例文件或 DICOM 序列文件夹路径"},
            },
            "required": ["case_id", "modality", "file_path"],
        },
    }
    out = [overview_tool]
    for t in load_tool_schemas():
        fn = t["function"]
        params = dict(fn["parameters"])
        props = dict(params.get("properties", {}))
        props.setdefault("file_path", {"type": "string", "description": "可选：若尚未打开病例则传入本地路径"})
        props.setdefault(
            "modality",
            {"type": "string", "enum": ["ct_3d", "mri_3d", "ultrasound", "dynamic_video", "wsi_pathology"]},
        )
        params["properties"] = props
        out.append({"name": fn["name"], "description": fn["description"], "inputSchema": params})
    return out


def handle_jsonrpc_request(req: Dict[str, Any], text_only: bool = False) -> Dict[str, Any]:
    req_id = req.get("id")
    method = req.get("method", "")
    params = req.get("params") or {}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "med-imaging-harness", "version": "0.2.0"},
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": _mcp_tools_list()}}
    if method == "tools/call":
        name = params.get("name", "")
        args = params.get("arguments") or {}
        try:
            sb = _get_or_open_sandbox(args)
            res = sb.build_initial_overview() if name == "inspect_case_overview" else sb.execute(name, args)
            content: list[dict] = [{"type": "text", "text": json.dumps(res.text_payload, ensure_ascii=False)}]
            if (not text_only) and res.image_b64:
                content.append({"type": "image", "data": res.image_b64, "mimeType": "image/png"})
            return {"jsonrpc": "2.0", "id": req_id, "result": {"content": content, "isError": False}}
        except Exception as e:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": f"Error: {e}"}], "isError": True},
            }
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}


def serve_mcp_stdio(text_only: bool = False) -> int:
    """标准 MCP (JSON-RPC 2.0 over stdio) 服务入口；加 --text-only 可完美适配 DeepSeek 纯文本模型。"""
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception:
            continue
        if "id" not in req:
            continue
        resp = handle_jsonrpc_request(req, text_only=text_only)
        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    return 0
