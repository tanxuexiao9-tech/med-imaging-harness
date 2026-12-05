import base64
import io
import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from med_harness.web_server import create_studio_server


class TestWebWorkstationWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.work_dir = Path(cls._tmp.name)
        cls.server = create_studio_server(host="127.0.0.1", port=0, work_dir=cls.work_dir)
        cls.port = cls.server.server_address[1]
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls._tmp.cleanup()

    def _get(self, path: str):
        with urllib.request.urlopen(f"{self.base_url}{path}", timeout=15) as r:
            return r.status, r.headers.get("Content-Type", ""), r.read()

    def _post_json(self, path: str, payload: dict):
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode("utf-8"))

    def test_static_frontend_assets(self) -> None:
        st_html, ct_html, raw_html = self._get("/")
        self.assertEqual(st_html, 200)
        self.assertIn("text/html", ct_html)
        html_text = raw_html.decode("utf-8")
        self.assertIn("/static/styles.css?v=", html_text)
        self.assertIn("/static/app.js?v=", html_text)
        self.assertIn("分析工作台", html_text)
        self.assertIn("btnExportMd", html_text)
        self.assertIn("btnExportHtml", html_text)
        self.assertIn("btnQuickDemo5Mod", html_text)

        st_css, ct_css, raw_css = self._get("/static/styles.css")
        self.assertEqual(st_css, 200)
        self.assertIn("text/css", ct_css)
        self.assertIn("#0B0F14", raw_css.decode("utf-8"))

        st_js, ct_js, raw_js = self._get("/static/app.js")
        self.assertEqual(st_js, 200)
        self.assertIn("javascript", ct_js)
        self.assertIn("/api/run-case-stream", raw_js.decode("utf-8"))

    def test_state_and_upload_case(self) -> None:
        st, _, raw = self._get("/api/state")
        self.assertEqual(st, 200)
        data = json.loads(raw.decode("utf-8"))
        self.assertIn("settings", data)
        self.assertIn("samples", data)
        self.assertIn("adapters", data)
        self.assertGreaterEqual(len(data["samples"]), 5)

        buf = io.BytesIO()
        Image.new("RGB", (128, 128), color=(30, 40, 50)).save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        st_up, up_data = self._post_json("/api/upload-case", {"files": [{"name": "test_us.png", "data_b64": b64}]})
        self.assertEqual(st_up, 200)
        self.assertEqual(up_data["status"], "ok")
        self.assertTrue(Path(up_data["saved_path"]).exists())

    def test_sse_stream_with_verified_evidence(self) -> None:
        req = urllib.request.Request(
            f"{self.base_url}/api/run-case-stream",
            data=json.dumps({
                "chat_mode": "agent_case",
                "profile_key": "ct_lung_nodule",
                "sample_id": "CT_LUNG_001",
                "custom_path": "",
                "user_query": "定位肺结节并核验空间坐标",
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        events = []
        with urllib.request.urlopen(req, timeout=30) as r:
            self.assertEqual(r.status, 200)
            self.assertIn("text/event-stream", r.headers.get("Content-Type", ""))
            raw_stream = r.read().decode("utf-8")
        for block in raw_stream.split("\n\n"):
            for line in block.splitlines():
                if line.startswith("data:"):
                    events.append(json.loads(line[5:].strip()))

        ev_types = [e["type"] for e in events]
        self.assertIn("overview", ev_types)
        self.assertIn("tool_done", ev_types)
        self.assertIn("final", ev_types)

        final_ev = next(e for e in events if e["type"] == "final")
        evidences = final_ev["report"]["evidences"]
        self.assertGreaterEqual(len(evidences), 1)
        self.assertTrue(all(ev["verified"] and ev["source_view_id"] for ev in evidences))

    def test_eval_suite_separation(self) -> None:
        st_mock, mock_res = self._post_json("/api/eval-suite", {"eval_mode": "mock_demo"})
        self.assertEqual(st_mock, 200)
        self.assertTrue(mock_res["is_mock_demo"])
        self.assertIn("diagnostic_metrics", mock_res)
        self.assertIn("localization_metrics", mock_res)
        self.assertIn("evidence_grounding_metrics", mock_res)
        self.assertIn("efficiency_metrics", mock_res)
        self.assertIn("error_review_queue", mock_res)

        st_real, real_res = self._post_json("/api/eval-suite", {"eval_mode": "real_eval"})
        self.assertEqual(st_real, 400)
        self.assertIn("error", real_res)


    def test_self_test_endpoint(self) -> None:
        st, res = self._post_json("/api/run-self-test", {})
        self.assertEqual(st, 200)
        self.assertEqual(res["status"], "passed")
        self.assertEqual(res["passed"], res["total"])
        self.assertGreaterEqual(res["total"], 6)

    def test_ct_volume_cine_endpoints(self) -> None:
        st_m, meta = self._post_json("/api/volume-meta", {"sample_id": "CT_LUNG_001"})
        self.assertEqual(st_m, 200)
        self.assertTrue(meta["is_volume"])
        self.assertGreater(meta["planes"]["axial"], 1)
        st_s, sl = self._post_json("/api/volume-slice", {"sample_id": "CT_LUNG_001", "plane": "axial", "index": 10, "window_preset": "lung"})
        self.assertEqual(st_s, 200)
        self.assertEqual(sl["plane"], "axial")
        self.assertEqual(sl["index"], 10)
        self.assertTrue(len(sl["image_b64"]) > 100)

    def test_video_timeline_and_wsi_multiscale_endpoints(self) -> None:
        _, _, raw_st = self._get("/api/state")
        samples = json.loads(raw_st.decode("utf-8"))["samples"]
        vid_id = next(s["case_id"] for s in samples if s["modality"] == "dynamic_video")
        wsi_id = next(s["case_id"] for s in samples if s["modality"] == "wsi_pathology")

        st_vm, vmeta = self._post_json("/api/video-meta", {"sample_id": vid_id})
        self.assertEqual(st_vm, 200)
        self.assertTrue(vmeta["is_video"])
        self.assertGreater(vmeta["num_frames"], 1)
        st_vf, vfr = self._post_json("/api/video-frame", {"sample_id": vid_id, "index": 3})
        self.assertEqual(st_vf, 200)
        self.assertEqual(vfr["index"], 3)
        self.assertTrue(len(vfr["image_b64"]) > 100)

        st_wm, wmeta = self._post_json("/api/wsi-meta", {"sample_id": wsi_id})
        self.assertEqual(st_wm, 200)
        self.assertTrue(wmeta["is_wsi"])
        self.assertTrue(len(wmeta["overview_b64"]) > 100)
        st_wt, wtile = self._post_json("/api/wsi-tile", {"sample_id": wsi_id, "level": 0, "center_x_norm": 500, "center_y_norm": 500})
        self.assertEqual(st_wt, 200)
        self.assertTrue(len(wtile["image_b64"]) > 100)
        self.assertIn("tissue_ratio", wtile["meta"])

    def test_frontend_js_runtime_and_run_analysis_click(self) -> None:
        import shutil, subprocess
        if not shutil.which("node"):
            return
        js_file = Path(__file__).resolve().parents[1] / "src" / "med_harness" / "frontend" / "app.js"
        probe = r"""
const fs = require("fs"); const vm = require("vm");
const code = fs.readFileSync(process.argv[1], "utf8");
const elems = new Map();
function makeEl(id){ if(!elems.has(id)){ elems.set(id,{id,value:"",textContent:"",innerHTML:"",checked:false,style:{},dataset:{},classList:{toggle(){},add(){},remove(){}},addEventListener(){},appendChild(){},querySelector(){return makeEl(id+"_c");},add(){},click(){},getBoundingClientRect(){return {left:0,top:0,width:100,height:100};}}); } return elems.get(id); }
let calls=[];
const sb={console,setTimeout,clearTimeout,setInterval,clearInterval,JSON,Math,Number,String,Array,Object,Map,Date,Blob,URL:{createObjectURL:()=>"blob:ok"},Option:function(t,v){return {text:t,value:v};},TextDecoder:class{decode(){return "";}},navigator:{clipboard:{writeText:async()=>{}}},window:{addEventListener(){}},document:{getElementById:makeEl,querySelectorAll:()=>[],createElement:(t)=>makeEl("c_"+t+Math.random()),createElementNS:()=>({setAttribute(){},appendChild(){}})},fetch:async(u)=>{calls.push(u); if(u==="/api/state") return {json:async()=>({settings:{active_provider_id:"mock",providers:[{id:"mock",model_name:"mock-vlm",name:"Mock"}],plugins:{},runtime:{}},samples:[{case_id:"CASE_CT_001",modality:"ct_3d",file_path:"ct.npz",gt_diagnosis:"肺结节"}],adapters:[]})}; if(u==="/api/volume-meta") return {json:async()=>({is_volume:false})}; if(u==="/api/run-case-stream") return {body:{getReader:()=>({read:async()=>({done:true})})}}; return {json:async()=>({})};}};
vm.runInNewContext(code, sb);
(async()=>{ await new Promise(r=>setTimeout(r,20)); await elems.get("btnRunAnalysis").onclick(); if(!calls.includes("/api/run-case-stream")) process.exit(2); console.log("OK"); })().catch(()=>process.exit(3));
"""
        proc = subprocess.run(["node", "-e", probe, str(js_file)], capture_output=True, text=True, timeout=15)
        self.assertEqual(proc.returncode, 0, f"Frontend JS runtime test failed: {proc.stderr}")

    def test_history_7days_filter(self) -> None:
        import os, time
        traj_dir = self.work_dir / "logs" / "trajectories"
        traj_dir.mkdir(parents=True, exist_ok=True)
        recent_f = traj_dir / "RECENT_CASE_20261202.jsonl"
        old_f = traj_dir / "OLD_CASE_20261101.jsonl"
        recent_f.write_text(json.dumps({"event": "final_report", "report": {"case_id": "RECENT_CASE", "modality": "ct_3d", "primary_diagnosis": "肺结节"}}, ensure_ascii=False) + "\n", encoding="utf-8")
        old_f.write_text(json.dumps({"event": "final_report", "report": {"case_id": "OLD_CASE", "modality": "ct_3d", "primary_diagnosis": "旧记录"}}, ensure_ascii=False) + "\n", encoding="utf-8")
        old_ts = time.time() - 9 * 86400
        os.utime(old_f, (old_ts, old_ts))

        st7, _, raw7 = self._get("/api/trajectories?days=7")
        self.assertEqual(st7, 200)
        d7 = json.loads(raw7.decode("utf-8"))
        self.assertIn("RECENT_CASE_20261202.jsonl", d7["files"])
        self.assertNotIn("OLD_CASE_20261101.jsonl", d7["files"])
        self.assertEqual(d7["items"][0]["primary_diagnosis"], "肺结节")

        st_all, _, raw_all = self._get("/api/trajectories")
        self.assertEqual(st_all, 200)
        self.assertIn("OLD_CASE_20261101.jsonl", json.loads(raw_all.decode("utf-8"))["files"])

if __name__ == "__main__":
    unittest.main()
