from __future__ import annotations

import time
from typing import Any, Callable, Dict

import numpy as np

from med_harness.adapters import get_all_adapter_statuses
from med_harness.evidence import EvidenceGuard, EvidenceManager, ViewRegistry
from med_harness.spatial import CoordinateTransformer, SpatialValidator, VolumeGeometry


def _run_check(group: str, name: str, fn: Callable[[], str]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    try:
        detail = fn()
        return {
            "group": group,
            "name": name,
            "passed": True,
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "detail": detail,
        }
    except Exception as e:
        return {
            "group": group,
            "name": name,
            "passed": False,
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "detail": str(e),
        }


def run_builtin_self_test() -> Dict[str, Any]:
    """
    内置核心能力自检套件（源码运行与单文件 .exe 环境均可直接手动触发，无需命令行）。
    覆盖：空间坐标精度、越界拦截、真实视图溯源、反幻觉 Guard、独立多模态 Adapter 状态。
    """
    geom = VolumeGeometry(
        shape=(48, 256, 256),
        spacing=(1.25, 0.75, 0.75),
        origin=(-120.5, -95.25, 42.0),
        direction=(0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0),
        coordinate_system="LPS",
    )

    def check_voxel_physical_precision() -> str:
        tf = CoordinateTransformer()
        vox_in = (123.4, 88.2, 27.6)
        phys = tf.voxel_to_physical(vox_in, geom)
        vox_out = tf.physical_to_voxel(phys, geom)
        phys_back = tf.voxel_to_physical(vox_out, geom)
        err = float(np.linalg.norm(np.array(phys) - np.array(phys_back)))
        assert err < 1e-4, f"往返误差超限: {err}"
        return f"Voxel↔Physical 往返误差 {err:.2e} mm (< 1e-4 mm)"

    def check_lps_ras_roundtrip() -> str:
        tf = CoordinateTransformer()
        lps = (-32.5, 48.125, 110.0)
        ras = tf.lps_to_ras(lps)
        back = tf.ras_to_lps(ras)
        assert back == lps, "LPS↔RAS 往返不一致"
        return "LPS↔RAS 双向转换完全一致"

    def check_oob_rejection() -> str:
        val = SpatialValidator()
        res = val.validate_and_map([-10, 200, 400, 500], (256, 256))
        assert not res.valid, "越界坐标未被拦截"
        return f"成功拦截越界坐标 ({res.reason})"

    def check_provenance_source_required() -> str:
        reg = ViewRegistry()
        mgr = EvidenceManager(reg)
        ev = mgr.commit(
            case_id="SELF_TEST",
            modality="ct_3d",
            modality_anchor="axial_slice_28",
            bbox_norm=[200, 200, 400, 400],
            finding="无视图伪造测试",
            source_view_id="NON_EXISTENT_VIEW",
        )
        assert (not ev["verified"]) and ev["verification_status"] == "source_missing", "无真实视图来源却被标记为已验证"
        return "无真实视图来源的证据已正确标记为 source_missing (verified=False)"

    def check_anti_hallucination_guard() -> str:
        reg = ViewRegistry()
        v = reg.register("SELF_TEST", "ct_3d", "ct.nii.gz", "navigate_3d_volume", "axial_slice_28", (448, 448), (256, 256))
        mgr = EvidenceManager(reg)
        mgr.commit("SELF_TEST", "ct_3d", "axial_slice_28", [560, 340, 720, 500], "实性结节", source_view_id=v.view_id)
        tampered = {"evidences": [{"evidence_id": "EV-01", "bbox_norm": [100, 100, 200, 200], "finding": "篡改坐标"}]}
        res = EvidenceGuard().validate_report_evidences(tampered, mgr)
        assert (not res.valid) and res.status == "coordinate_mismatch" and tampered["evidences"][0]["bbox_norm"] == [560, 340, 720, 500]
        return "坐标篡改已被 EvidenceGuard 拦截并自动回滚至真实提交坐标"

    def check_adapters_ready() -> str:
        statuses = get_all_adapter_statuses()
        assert len(statuses) >= 3, "独立 Adapter 数量不足"
        summary = ", ".join(f"{s['name']}({s['backend']})" for s in statuses)
        return f"全部 {len(statuses)} 个独立 Adapter 正常就绪：{summary}"

    checks = [
        _run_check("空间坐标", "Voxel ↔ Physical 精度校验", check_voxel_physical_precision),
        _run_check("空间坐标", "LPS ↔ RAS 双向转换校验", check_lps_ras_roundtrip),
        _run_check("空间校验", "越界 BBox 拒绝拦截校验", check_oob_rejection),
        _run_check("证据溯源", "无真实视图来源禁止标记已验证", check_provenance_source_required),
        _run_check("反幻觉护栏", "报告坐标篡改拦截与回滚校验", check_anti_hallucination_guard),
        _run_check("底层适配层", "独立多模态 Adapter 健康检查", check_adapters_ready),
    ]

    passed_count = sum(1 for c in checks if c["passed"])
    return {
        "status": "passed" if passed_count == len(checks) else "failed",
        "passed": passed_count,
        "total": len(checks),
        "total_duration_ms": round(sum(c["duration_ms"] for c in checks), 2),
        "checks": checks,
    }
