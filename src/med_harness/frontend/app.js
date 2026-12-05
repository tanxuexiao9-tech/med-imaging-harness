/* Med-Imaging-Harness Workstation v4.1 Frontend Controller
 * 严格遵循技术约束：
 * - 所有诊断、坐标、耗时均来自真实后端 SSE 与 REST API
 * - 模拟演示清晰标注，绝不伪装真实模型
 * - 影像缩放/平移、ROI SVG 联动高亮、拖拽/Ctrl+V 上传、SSE 异常容错
 */
const App = {
  state: null,
  samples: [],
  adapters: [],
  selectedCase: { case_id: "", modality: "ct_3d", file_path: "", profile_key: "ct_lung_nodule", custom_path: "" },
  views: [],          // [{view_id, label, image_b64, meta}]
  activeViewIdx: -1,
  evidences: [],
  selectedEvIdx: -1,
  lastReport: null,
  overlayEnabled: true,
  gridEnabled: false,
  isRunning: false,
  toolRecords: [],
  historyFiles: [],
  zoom: 1.0,
  panX: 0,
  panY: 0,
  dragging: false,
  dragStartX: 0,
  dragStartY: 0,
  cine: { active: false, showing: false, playing: false, timer: null, plane: 'axial', windowPreset: 'default', customWW: null, customWL: null, index: 0, maxIndex: 0, planes: {}, cache: new Map(), image_b64: '', label: '', busy: false },
  video: { active: false, showing: false, playing: false, timer: null, index: 0, numFrames: 0, fps: 15, cache: new Map(), image_b64: '', label: '', busy: false },
  wsi: { active: false, showing: false, mode: 'overview', maxLevel: 0, dims: [], downsamples: [], overview_b64: '', image_b64: '', label: '', level: 0, cx: 500, cy: 500, busy: false },
};

function toast(msg) {
  const t = document.getElementById("toast");
  t.textContent = msg;
  t.style.display = "block";
  setTimeout(() => { t.style.display = "none"; }, 2200);
}

function esc(s) {
  return String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

async function api(url, body) {
  const opt = body !== undefined
    ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }
    : { method: "GET" };
  const r = await fetch(url, opt);
  return await r.json();
}

function switchPage(pageName) {
  document.querySelectorAll(".nav-tab").forEach(b => b.classList.toggle("active", b.dataset.page === pageName));
  document.querySelectorAll(".page").forEach(p => p.classList.toggle("active", p.id === "page-" + pageName));
  if (pageName === "history") loadHistoryList();
}

document.querySelectorAll(".nav-tab").forEach(b => {
  b.addEventListener("click", () => switchPage(b.dataset.page));
});

document.querySelectorAll(".subtab").forEach(b => {
  b.addEventListener("click", () => {
    document.querySelectorAll(".subtab").forEach(x => x.classList.remove("active"));
    document.querySelectorAll(".subpane").forEach(x => x.classList.remove("active"));
    b.classList.add("active");
    document.getElementById("sub-" + b.dataset.sub).classList.add("active");
  });
});

/* ==================== 影像查看器：缩放 / 平移 / SVG 定位框联动 ==================== */
function applyViewportTransform() {
  const stage = document.getElementById("vpStage");
  stage.style.transform = `translate(${App.panX}px, ${App.panY}px) scale(${App.zoom})`;
  document.getElementById("vpZoomLabel").textContent = `${Math.round(App.zoom * 100)}%`;
}

function renderViewport() {
  const empty = document.getElementById("vpEmpty");
  const stage = document.getElementById("vpStage");
  const img = document.getElementById("vpImage");
  const svg = document.getElementById("vpSvg");
  const hud = document.getElementById("vpHud");
  const v = App.cine.showing
    ? { view_id: `CINE_${App.cine.plane.toUpperCase()}_${App.cine.index}`, label: App.cine.label, image_b64: App.cine.image_b64, isCine: true, plane: App.cine.plane, slice_index: App.cine.index }
    : App.video.showing
      ? { view_id: `VIDEO_F${App.video.index}`, label: App.video.label, image_b64: App.video.image_b64, isVideo: true, frame_index: App.video.index }
      : App.wsi.showing
        ? { view_id: App.wsi.mode === 'overview' ? 'WSI_OVERVIEW' : `WSI_L${App.wsi.level}_${App.wsi.cx}_${App.wsi.cy}`, label: App.wsi.label, image_b64: App.wsi.image_b64, isWsi: true }
        : App.views[App.activeViewIdx];

  if (!v || !v.image_b64) {
    empty.style.display = "block";
    stage.style.display = "none";
    hud.textContent = "等待载入影像视图...";
    return;
  }

  empty.style.display = "none";
  stage.style.display = "inline-block";
  img.src = "data:image/png;base64," + v.image_b64;
  document.getElementById("vpViewId").textContent = v.view_id ? `[${v.view_id}] ${v.label}` : v.label;
  hud.textContent = `${App.selectedCase.case_id || "-"} | ${v.label} | Zoom ${Math.round(App.zoom * 100)}%`;

  svg.innerHTML = "";
  if (App.overlayEnabled && App.evidences.length) {
    const ns = "http://www.w3.org/2000/svg";
    App.evidences.forEach((ev, idx) => {
      const b = ev.bbox_norm;
      if (!b || b.length !== 4 || b[2] <= b[0] || b[3] <= b[1]) return;
      if (v.isCine && ev.slice_index !== null && ev.slice_index !== undefined && v.plane === 'axial' && Math.abs(Number(ev.slice_index) - Number(v.slice_index)) > 1) return;
      const isSel = idx === App.selectedEvIdx;
      const verified = ev.verification_status === "verified" || ev.verified;
      const stroke = verified ? (isSel ? "#2dd4bf" : "#14b8a6") : "#ef4444";

      const rect = document.createElementNS(ns, "rect");
      rect.setAttribute("x", b[0]); rect.setAttribute("y", b[1]);
      rect.setAttribute("width", b[2] - b[0]); rect.setAttribute("height", b[3] - b[1]);
      rect.setAttribute("fill", isSel ? "rgba(20,184,166,0.22)" : "rgba(20,184,166,0.10)");
      rect.setAttribute("stroke", stroke);
      rect.setAttribute("stroke-width", isSel ? "12" : "7");
      svg.appendChild(rect);

      const txt = document.createElementNS(ns, "text");
      txt.setAttribute("x", Math.min(820, b[0] + 8));
      txt.setAttribute("y", Math.max(36, b[1] - 8));
      txt.setAttribute("fill", verified ? "#5eead4" : "#fca5a5");
      txt.setAttribute("font-size", "30");
      txt.setAttribute("font-weight", "700");
      txt.textContent = `${ev.evidence_id} (${ev.source_view_id || "未溯源"})`;
      svg.appendChild(txt);
    });
  }
  renderViewStrip();
  applyViewportTransform();
}

function renderViewStrip() {
  const strip = document.getElementById("vpStrip");
  if (!App.views.length) {
    strip.innerHTML = `<span style="font-size:11px;color:#64748b;">运行分析后，此处自动归档概览图与每步精查 ROI 视图</span>`;
    return;
  }
  strip.innerHTML = "";
  App.views.forEach((v, idx) => {
    const div = document.createElement("div");
    div.className = "vp-thumb" + (idx === App.activeViewIdx ? " active" : "");
    div.innerHTML = `<img src="data:image/png;base64,${v.image_b64}" /><div><div>${esc(v.view_id || ("V" + (idx + 1)))}</div><div style="color:#94a3b8;font-size:10px;">${esc(v.label)}</div></div>`;
    div.onclick = () => { stopAllLivePlayback(); App.cine.showing = false; App.video.showing = false; App.wsi.showing = false; App.activeViewIdx = idx; renderViewport(); };
    strip.appendChild(div);
  });
}

document.getElementById("btnZoomIn").onclick = () => { App.zoom = Math.min(4.0, +(App.zoom + 0.25).toFixed(2)); applyViewportTransform(); };
document.getElementById("btnZoomOut").onclick = () => { App.zoom = Math.max(0.5, +(App.zoom - 0.25).toFixed(2)); applyViewportTransform(); };
document.getElementById("btnResetView").onclick = () => { App.zoom = 1.0; App.panX = 0; App.panY = 0; applyViewportTransform(); };
document.getElementById("btnToggleOverlay").onclick = () => {
  App.overlayEnabled = !App.overlayEnabled;
  const b = document.getElementById("btnToggleOverlay");
  b.classList.toggle("active", App.overlayEnabled);
  b.textContent = App.overlayEnabled ? "ROI 叠加: 开" : "ROI 叠加: 关";
  renderViewport();
};

const vpArea = document.getElementById("vpCanvasArea");
vpArea.addEventListener("wheel", (e) => {
  if (App.cine.active && !e.ctrlKey) {
    e.preventDefault();
    stopCinePlay();
    loadCineSlice(App.cine.index + (e.deltaY > 0 ? 1 : -1));
    return;
  }
  if (App.video.active && !e.ctrlKey) {
    e.preventDefault();
    stopVideoPlay();
    loadVideoFrame(App.video.index + (e.deltaY > 0 ? 1 : -1));
    return;
  }
  if (App.activeViewIdx < 0 && !App.cine.showing && !App.video.showing && !App.wsi.showing) return;
  e.preventDefault();
  App.zoom = Math.max(0.5, Math.min(4.0, +(App.zoom + (e.deltaY < 0 ? 0.15 : -0.15)).toFixed(2)));
  applyViewportTransform();
}, { passive: false });
vpArea.addEventListener("mousedown", (e) => {
  if (App.activeViewIdx < 0 && !App.cine.showing && !App.video.showing && !App.wsi.showing) return;
  App.dragging = true; App.dragStartX = e.clientX - App.panX; App.dragStartY = e.clientY - App.panY;
});
window.addEventListener("mousemove", (e) => {
  if (!App.dragging) return;
  App.panX = e.clientX - App.dragStartX; App.panY = e.clientY - App.dragStartY;
  applyViewportTransform();
});
window.addEventListener("mouseup", () => { App.dragging = false; });

/* ==================== 病例选择与上传（点击 / 拖拽 / Ctrl+V） ==================== */
function selectCase(c) {
  App.selectedCase = { ...c };
  document.getElementById("metaCaseId").textContent = c.case_id || "-";
  document.getElementById("metaModality").textContent = c.modality || "-";
  document.getElementById("metaFile").textContent = c.file_path || c.custom_path || "-";
  document.getElementById("metaStatus").textContent = c.custom_path ? "已就绪 (本地文件)" : "已就绪 (内置样例)";
  if (typeof MprState !== "undefined" && MprState.active) { refreshMprViews(); }
  const wsProfSel = document.getElementById("wsProfileSelect");
  if (wsProfSel && c.profile_key && App.state && App.state.profiles && App.state.profiles[c.profile_key]) wsProfSel.value = c.profile_key;
  document.querySelectorAll(".case-list-item").forEach(el => {
    el.classList.toggle("active", el.dataset.cid === c.case_id);
  });
  initInteractiveViewer();
}

function setUploadProgress(visible, pct, title, sub) {
  const box = document.getElementById("uploadProgressBox");
  const fill = document.getElementById("uploadProgFill");
  const pctEl = document.getElementById("uploadProgPct");
  const titleEl = document.getElementById("uploadProgTitle");
  const subEl = document.getElementById("uploadProgSub");
  if (!box) return;
  box.style.display = visible ? "block" : "none";
  if (fill) fill.style.width = `${Math.max(0, Math.min(100, Math.round(pct)))}%`;
  if (pctEl) pctEl.textContent = `${Math.max(0, Math.min(100, Math.round(pct)))}%`;
  if (titleEl && title) titleEl.textContent = title;
  if (subEl && sub !== undefined) subEl.textContent = sub;
}

function postJsonWithProgress(url, bodyObj, onProgress) {
  if (typeof XMLHttpRequest === "undefined") {
    return api(url, bodyObj);
  }
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", url, true);
    xhr.setRequestHeader("Content-Type", "application/json");
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable && onProgress) {
        onProgress(e.loaded, e.total);
      }
    };
    xhr.onload = () => {
      try {
        resolve(JSON.parse(xhr.responseText || "{}"));
      } catch (err) {
        reject(err);
      }
    };
    xhr.onerror = () => reject(new Error("网络传输中断"));
    xhr.send(JSON.stringify(bodyObj));
  });
}

async function uploadFiles(files) {
  if (!files || !files.length) return;
  const totalBytes = files.reduce((acc, f) => acc + (f.size || 0), 0);
  const totalMB = (totalBytes / (1024 * 1024)).toFixed(2);
  setUploadProgress(true, 2, `正在读取影像 (${files.length} 个文件)`, `总大小约 ${totalMB} MB`);
  try {
    const payload = [];
    for (let i = 0; i < files.length; i++) {
      const f = files[i];
      const fname = f.name && f.name.trim() ? f.name : `pasted_img_${Date.now()}_${i}.png`;
      const b64 = await new Promise((resolve, reject) => {
        const r = new FileReader();
        r.onload = () => { const s = String(r.result || ""); resolve(s.includes(",") ? s.split(",", 2)[1] : s); };
        r.onerror = reject;
        r.readAsDataURL(f);
      });
      payload.push({ name: fname, data_b64: b64 });
      const readPct = 5 + ((i + 1) / files.length) * 30;
      setUploadProgress(true, readPct, `正在读取本地文件 (${i + 1}/${files.length})`, fname);
    }

    setUploadProgress(true, 38, "正在上传至本地服务...", `准备传输 ${files.length} 个文件`);
    const d = await postJsonWithProgress("/api/upload-case", { files: payload }, (loaded, total) => {
      const ratio = total > 0 ? loaded / total : 1;
      const pct = 38 + ratio * 52;
      const lmb = (loaded / (1024 * 1024)).toFixed(2);
      const tmb = (total / (1024 * 1024)).toFixed(2);
      setUploadProgress(true, pct, "正在上传影像数据...", `${lmb} MB / ${tmb} MB`);
    });

    setUploadProgress(true, 95, "正在自动分诊与解析体数据...", d.display_name || "");
    if (d.error) {
      setUploadProgress(false, 0, "", "");
      toast("导入失败: " + d.error);
      return;
    }
    selectCase({
      case_id: d.display_name,
      modality: d.modality,
      file_path: d.display_name,
      profile_key: d.suggested_profile || "ct_lung_nodule",
      custom_path: d.saved_path,
    });
    document.getElementById("wsRunScope").value = "agent_case";
    switchPage("workstation");
    setUploadProgress(true, 100, "导入完成", `已识别模态：${d.modality}`);
    setTimeout(() => setUploadProgress(false, 0, "", ""), 1200);
    toast("病例导入成功，已自动识别模态：" + d.modality);
  } catch (err) {
    setUploadProgress(false, 0, "", "");
    toast("导入异常: " + String(err));
  }
}

function wireDropzone(el) {
  el.onclick = () => document.getElementById("globalFileInput").click();
  el.addEventListener("dragover", e => { e.preventDefault(); el.style.borderStyle = "solid"; });
  el.addEventListener("dragleave", () => { el.style.borderStyle = "dashed"; });
  el.addEventListener("drop", async e => {
    e.preventDefault(); el.style.borderStyle = "dashed";
    await uploadFiles(Array.from((e.dataTransfer && e.dataTransfer.files) || []));
  });
}
wireDropzone(document.getElementById("wsDropzone"));
wireDropzone(document.getElementById("homeDropzone"));
document.getElementById("globalFileInput").onchange = async (e) => {
  await uploadFiles(Array.from(e.target.files || []));
  e.target.value = "";
};
window.addEventListener("paste", async (e) => {
  const cd = e.clipboardData;
  if (!cd) return;
  const fs = cd.files && cd.files.length ? Array.from(cd.files) : [];
  if (fs.length) { e.preventDefault(); await uploadFiles(fs); }
});

/* ==================== 证据链渲染与点击联动定位 ==================== */
function renderEvidenceList() {
  const el = document.getElementById("evidenceList");
  document.getElementById("evCount").textContent = String(App.evidences.length);
  if (!App.evidences.length) {
    el.innerHTML = `<div style="color:var(--mute);">当前尚无通过核验的证据记录。</div>`;
    return;
  }
  el.innerHTML = "";
  App.evidences.forEach((ev, idx) => {
    const ok = ev.verification_status === "verified" || ev.verified;
    const badge = ok
      ? `<span class="badge badge-verified">已验证 · ${esc(ev.source_view_id || "-")}</span>`
      : `<span class="badge badge-unverified">${esc(ev.verification_status || "unverified")}</span>`;
    const div = document.createElement("div");
    div.className = "ev-item" + (idx === App.selectedEvIdx ? " active" : "");
    div.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
        <strong>${esc(ev.evidence_id)} · ${esc(ev.modality_anchor)}</strong>${badge}
      </div>
      <div style="margin-top:4px;color:var(--ink-2);">${esc(ev.finding)}</div>
      <div class="ev-mono">bbox_norm: ${JSON.stringify(ev.bbox_norm || [])}</div>
      ${ev.anatomical_location ? `<div style="font-size:12px;color:var(--color-primary);font-weight:600;margin-top:4px;">解剖部位：${esc(ev.anatomical_location)}</div>` : ""}
      ${(ev.max_diameter_mm !== null && ev.max_diameter_mm !== undefined) ? `<div class="ev-mono">最大径: ${ev.max_diameter_mm} mm | 体积: ${ev.volume_mm3} mm³ (${ev.volume_cm3} cm³)</div>` : ""}
      ${ev.density_uniformity ? `<div style="font-size:11px;color:var(--ink-2);margin-top:2px;">密度特征：${esc(ev.density_uniformity)}</div>` : ""}
      ${ev.physical_coordinate_mm ? `<div class="ev-mono">物理坐标(mm): ${JSON.stringify(ev.physical_coordinate_mm)} (${esc(ev.coordinate_system || "")})</div>` : ""}
      <div style="font-size:11px;color:var(--mute);margin-top:3px;">${esc(ev.validation_reason || "")}</div>
    `;
    div.onclick = () => {
      App.selectedEvIdx = idx;
      // 自动跳转到对应 source_view_id 的视图并居中放大
      const targetViewIdx = App.views.findIndex(v => v.view_id && v.view_id === ev.source_view_id);
      if (targetViewIdx >= 0) {
        stopCinePlay();
        App.cine.showing = false;
        App.activeViewIdx = targetViewIdx;
        App.overlayEnabled = true;
        renderEvidenceList();
        renderViewport();
      } else if (App.cine.active && ev.slice_index !== null && ev.slice_index !== undefined) {
        stopCinePlay();
        App.cine.plane = 'axial';
        document.getElementById('cinePlane').value = 'axial';
        App.overlayEnabled = true;
        renderEvidenceList();
        loadCineSlice(Number(ev.slice_index));
      } else {
        const hasBox = ev.bbox_norm && ev.bbox_norm.length === 4 && ev.bbox_norm[2] > ev.bbox_norm[0];
        if (!hasBox) { toast('该证据缺少有效定位坐标或视图来源，无法定位影像'); }
        App.overlayEnabled = true;
        renderEvidenceList();
        renderViewport();
      }
    };
    el.appendChild(div);
  });
}

/* ==================== SSE 实时分析执行与底部时间线 ==================== */
function appendTimeline(stepLabel, toolName, argsObj, ms, statusText) {
  const list = document.getElementById("timelineList");
  const row = document.createElement("div");
  row.className = "tl-row";
  row.innerHTML = `
    <span class="tl-step">${esc(stepLabel)}</span>
    <span class="tl-tool">${esc(toolName)}</span>
    <span class="tl-args">${esc(JSON.stringify(argsObj || {}))}</span>
    <span class="tl-ms">${ms !== undefined ? (ms + " ms") : "-"}</span>
    <span class="badge ${statusText === "ERROR" ? "badge-unverified" : "badge-verified"}">${esc(statusText)}</span>
  `;
  list.appendChild(row);
  list.scrollTop = list.scrollHeight;
}

function setRunningState(running) {
  App.isRunning = running;
  const btnRun = document.getElementById("btnRunAnalysis");
  const btnDemo = document.getElementById("btnQuickDemo5Mod");
  if (btnRun) {
    btnRun.disabled = running;
    btnRun.textContent = running ? "分析运行中..." : "开始分析";
  }
  if (btnDemo) btnDemo.disabled = running;
}

function renderToolCards() {
  const box = document.getElementById("toolCardList");
  const cnt = document.getElementById("toolCount");
  if (cnt) cnt.textContent = String(App.toolRecords.length);
  if (!box) return;
  if (!App.toolRecords.length) {
    box.innerHTML = `<div style="color:var(--mute);">暂无工具调用记录。</div>`;
    return;
  }
  box.innerHTML = App.toolRecords.map(r => `
    <div class="tool-item-card">
      <div class="tool-item-head"><span>Step ${esc(r.step)} · ${esc(r.tool)}</span><span>${esc(r.latency_ms)} ms</span></div>
      <div style="font-size:11px;color:var(--mute);margin-top:4px;font-family:var(--mono);word-break:break-all;">参数: ${esc(JSON.stringify(r.args || {}))}</div>
      <details style="margin-top:4px;"><summary style="cursor:pointer;font-size:11px;color:var(--color-info);">查看返回摘要</summary><pre class="code" style="max-height:140px;margin-top:4px;">${esc(JSON.stringify(r.result_meta || {}, null, 2))}</pre></details>
    </div>
  `).join("");
}

async function runAnalysis() {
  if (App.isRunning) {
    toast("当前已有分析任务正在运行，请等待完成");
    return;
  }
  const scope = document.getElementById("wsRunScope").value;
  if (!App.selectedCase.case_id && scope !== "unified_all") {
    toast("请先从左侧选择病例或导入影像文件");
    return;
  }

  setRunningState(true);
  const retryBtn = document.getElementById("btnRetryAnalysis");
  if (retryBtn) retryBtn.style.display = "none";
  let receivedFinal = false;

  stopAllLivePlayback(); App.cine.showing = false; App.video.showing = false; App.wsi.showing = false;
  App.views = []; App.activeViewIdx = -1; App.evidences = []; App.selectedEvIdx = -1; App.lastReport = null; App.toolRecords = [];
  document.getElementById("timelineList").innerHTML = "";
  document.getElementById("thinkLog").textContent = "";
  renderToolCards();
  document.getElementById("tlSummary").textContent = "运行中...";
  document.getElementById("repBadges").innerHTML = `<span class="badge badge-info">分析中...</span>`;
  document.getElementById("repPrimary").textContent = "正在执行主动探索...";
  renderViewport();
  renderEvidenceList();

  try {
    const resp = await fetch("/api/run-case-stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        chat_mode: scope,
        profile_key: (document.getElementById("wsProfileSelect") && document.getElementById("wsProfileSelect").value) || App.selectedCase.profile_key || "ct_lung_nodule",
        sample_id: App.selectedCase.case_id,
        custom_path: App.selectedCase.custom_path || "",
        user_query: document.getElementById("wsPromptInput").value.trim() || "请自主分诊、定位病灶、核验证据并输出结构化诊断报告",
      }),
    });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);

    const reader = resp.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buf = "";
    const thinkEl = document.getElementById("thinkLog");

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const blocks = buf.split("\n\n");
      buf = blocks.pop() || "";

      for (const blk of blocks) {
        const line = blk.split("\n").find(l => l.startsWith("data:"));
        if (!line) continue;
        const ev = JSON.parse(line.slice(5).trim());

        if (ev.type === "stage") {
          document.getElementById("tlSummary").textContent = ev.text;
          thinkEl.textContent += `\n[阶段] ${ev.text}\n`;
        } else if (ev.type === "overview") {
          if (ev.all_overviews && ev.all_overviews.length > 1) {
            ev.all_overviews.forEach(ov => {
              App.views.push({ view_id: ov.meta && ov.meta.view_id, label: `概览 · ${ov.modality}`, image_b64: ov.image_b64, meta: ov.meta });
            });
          } else if (ev.image_b64) {
            App.views.push({ view_id: ev.meta && ev.meta.view_id, label: "Step 0 · 全局概览", image_b64: ev.image_b64, meta: ev.meta });
          }
          App.activeViewIdx = 0;
          renderViewport();
          appendTimeline("Step 0", "build_initial_overview", (ev.meta && ev.meta.quantitative_findings) || {}, 0, "OK");
        } else if (ev.type === "thinking_delta") {
          thinkEl.textContent += ev.text;
          thinkEl.scrollTop = thinkEl.scrollHeight;
        } else if (ev.type === "tool_done") {
          appendTimeline(`Step ${ev.step}`, ev.tool, ev.args, ev.latency_ms, "OK");
          App.toolRecords.push({ step: ev.step, tool: ev.tool, args: ev.args, latency_ms: ev.latency_ms, result_meta: ev.result_meta });
          renderToolCards();
          if (ev.image_b64) {
            App.views.push({
              view_id: (ev.result_meta && ev.result_meta.view_id) || `Step${ev.step}`,
              label: `${ev.tool}`,
              image_b64: ev.image_b64,
              meta: ev.result_meta,
            });
            App.activeViewIdx = App.views.length - 1;
            renderViewport();
          }
        } else if (ev.type === "final") {
          receivedFinal = true;
          App.lastReport = ev.report;
          App.lastLesionProfile = ev.lesion_profile || ev.report.lesion_profile || null;
          App.lastAnnotatedImageB64 = ev.annotated_image_b64 || null;
          App.lastMedicalReportMd = ev.medical_report_markdown || "";
          App.lastMedicalReportHtml = ev.medical_report_html || "";
          App.evidences = ev.report.evidences || [];
          const isMock = App.state && App.state.active_provider_id === "mock";
          const vStatus = ev.report.verification_status || "unverified";
          const vBadge = vStatus === "verified"
            ? `<span class="badge badge-verified">证据链已验证</span>`
            : `<span class="badge badge-unverified">${esc(vStatus)}</span>`;
          const mBadge = isMock
            ? `<span class="badge badge-mock">模拟演示输出</span>`
            : `<span class="badge badge-info">真实模型推理</span>`;

          document.getElementById("repBadges").innerHTML = `${vBadge} ${mBadge}`;
          document.getElementById("repPrimary").textContent = ev.report.primary_diagnosis;
          document.getElementById("repDiff").textContent = (ev.report.differential_diagnoses || []).join(" / ") || "无";
          document.getElementById("repMetrics").textContent =
            `置信度=${ev.report.confidence} | 工具=${ev.tool_calls}次 | 耗时=${ev.latency_ms}ms | 视觉Token=${ev.visual_tokens} | API Token=${(ev.api_prompt_tokens || 0) + (ev.api_completion_tokens || 0)}`;
          document.getElementById("repSummary").textContent = ev.report.reasoning_summary;
          document.getElementById("tlSummary").textContent = `完成 · ${ev.tool_calls} 次调用 · ${ev.latency_ms} ms`;

          const el5 = document.getElementById("repLesion5Dim");
          if (el5 && App.lastLesionProfile) {
            const p = App.lastLesionProfile;
            el5.innerHTML = [
              `<div><strong>1. 性质：</strong>${esc(p.lesion_nature || "-")}</div>`,
              `<div><strong>2. 密度：</strong>${esc(p.density_level || "-")}</div>`,
              `<div><strong>3. 大小：</strong>${esc(p.size_summary || "-")}</div>`,
              `<div><strong>4. 边缘：</strong>${esc(p.margin_smoothness || "-")}</div>`,
              `<div><strong>5. 活动度：</strong>${esc(p.biological_activity || "-")}</div>`,
            ].join("");
          }
          renderEvidenceList();
          renderViewport();
          const autoSlicer = document.getElementById("chkAutoSlicer");
          if (autoSlicer && autoSlicer.checked && (ev.modality === "ct_3d" || ev.modality === "mri_3d")) {
            openCurrentCaseInSlicer();
          }
        } else if (ev.type === "error") {
          receivedFinal = true;
          appendTimeline("ERR", "runtime_error", { error: ev.error }, 0, "ERROR");
          document.getElementById("repBadges").innerHTML = `<span class="badge badge-unverified">执行失败</span>`;
          document.getElementById("repPrimary").textContent = ev.error;
          document.getElementById("tlSummary").textContent = "异常终止";
          if (retryBtn) retryBtn.style.display = "inline-block";
        }
      }
    }
    if (!receivedFinal) {
      appendTimeline("WARN", "stream_incomplete", { detail: "SSE 流提前结束，未收到 final 报告" }, 0, "ERROR");
      document.getElementById("repBadges").innerHTML = `<span class="badge badge-unverified">流提前结束</span>`;
      document.getElementById("tlSummary").textContent = "未收到完整报告";
      if (retryBtn) retryBtn.style.display = "inline-block";
    }
  } catch (err) {
    appendTimeline("ERR", "sse_disconnected", { error: String(err) }, 0, "ERROR");
    document.getElementById("repBadges").innerHTML = `<span class="badge badge-unverified">连接中断</span>`;
    document.getElementById("repPrimary").textContent = String(err);
    document.getElementById("tlSummary").textContent = "连接中断";
    if (retryBtn) retryBtn.style.display = "inline-block";
  } finally {
    setRunningState(false);
  }
}

document.getElementById("btnRunAnalysis").onclick = runAnalysis;
document.getElementById("wsPromptInput").addEventListener("keydown", e => { if (e.key === "Enter") runAnalysis(); });

/* ==================== 报告导出 / 历史 / 评测 / 设置 ==================== */
document.getElementById("btnExportJson").onclick = () => {
  if (!App.lastReport) { toast("暂无可导出的报告"); return; }
  const blob = new Blob([JSON.stringify(App.lastReport, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `${App.lastReport.case_id || "diagnosis"}_report.json`;
  a.click();
};
document.getElementById("btnCopyJson").onclick = () => {
  if (!App.lastReport) return;
  navigator.clipboard.writeText(JSON.stringify(App.lastReport, null, 2)).then(() => toast("已复制报告 JSON"));
};

function renderHistoryTable() {
  const tbody = document.getElementById("historyTableBody");
  const kw = ((document.getElementById("historyFilter") && document.getElementById("historyFilter").value) || "").trim().toLowerCase();
  const items = App.historyItems && App.historyItems.length
    ? App.historyItems
    : (App.historyFiles || []).map(f => ({ filename: f, formatted_time: "-", case_id: f, modality: "-", primary_diagnosis: "-" }));
  const list = items.filter(it => {
    if (!kw) return true;
    return `${it.filename} ${it.case_id} ${it.modality} ${it.primary_diagnosis}`.toLowerCase().includes(kw);
  });
  tbody.innerHTML = "";
  if (!list.length) {
    tbody.innerHTML = `<tr><td colspan="5" style="color:var(--mute);">所选时间范围内暂无历史分析记录</td></tr>`;
    return;
  }
  list.forEach(it => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td style="font-family:var(--mono);font-size:11px;white-space:nowrap;">${esc(it.formatted_time || "-")}</td>
      <td style="font-family:var(--mono);font-weight:600;">${esc(it.case_id || it.filename)}</td>
      <td>${esc(it.modality || "-")}</td>
      <td style="max-width:180px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="${esc(it.primary_diagnosis || "-")}">${esc(it.primary_diagnosis || "-")}</td>
      <td style="white-space:nowrap;"><button type="button" class="btn btn-hist-replay">查看回放</button></td>
    `;
    tr.querySelector(".btn-hist-replay").onclick = async () => {
      const det = await api("/api/trajectory-detail", { filename: it.filename });
      renderHistoryPatientRecord(det);
    };
    tbody.appendChild(tr);
  });
}

async function loadHistoryList() {
  const daysSel = document.getElementById("historyDays");
  const daysVal = daysSel ? daysSel.value : "7";
  const url = daysVal === "all" ? "/api/trajectories" : `/api/trajectories?days=${encodeURIComponent(daysVal)}`;
  const d = await api(url);
  App.historyFiles = d.files || [];
  App.historyItems = d.items || [];
  renderHistoryTable();
}
document.getElementById("btnRefreshHistory").onclick = loadHistoryList;

async function runEval(evalMode) {
  document.getElementById("evalReportRaw").textContent = `正在执行 ${evalMode} 评测...`;
  const d = await api("/api/eval-suite", { eval_mode: evalMode });
  if (d.error) { document.getElementById("evalReportRaw").textContent = "[错误] " + d.error; return; }
  document.getElementById("evAcc").textContent = `${Math.round((d.diagnostic_metrics.accuracy || 0) * 100)}%`;
  document.getElementById("evModeNote").textContent = d.is_mock_demo ? "模拟演示（非真实准确率）" : "真实模型评测";
  document.getElementById("evIou").textContent = String(d.localization_metrics.mean_iou);
  document.getElementById("evIou50").textContent = `IoU@0.5: ${Math.round((d.localization_metrics.iou_at_50_rate || 0) * 100)}%`;
  document.getElementById("evGround").textContent = `${Math.round((d.evidence_grounding_metrics.verified_evidence_rate || 0) * 100)}%`;
  document.getElementById("evGroundSub").textContent = `${d.evidence_grounding_metrics.verified_count}/${d.evidence_grounding_metrics.total_evidences} 已核验`;
  document.getElementById("evEff").textContent = `${d.efficiency_metrics.avg_tool_calls} 次 / ${Math.round(d.efficiency_metrics.failure_rate * 100)}%`;
  document.getElementById("evTok").textContent = `P50=${d.efficiency_metrics.latency_p50_ms}ms · API=${d.efficiency_metrics.total_api_prompt_tokens + d.efficiency_metrics.total_api_completion_tokens}`;
  renderEvalVisuals(d);
  document.getElementById("evalReportRaw").textContent = JSON.stringify(d, null, 2);
}
document.getElementById("btnRunSelfTest").onclick = async () => {
  const box = document.getElementById("selfTestBox");
  const sum = document.getElementById("selfTestSummary");
  const body = document.getElementById("selfTestBody");
  box.style.display = "block";
  sum.textContent = "正在运行自检...";
  body.innerHTML = "";
  const d = await api("/api/run-self-test", {});
  if (d.error) { sum.textContent = "自检出错: " + d.error; return; }
  sum.className = "tag " + (d.status === "passed" ? "ok" : "err");
  sum.textContent = `${d.passed}/${d.total} 通过 · ${d.total_duration_ms} ms`;
  (d.checks || []).forEach(c => {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${esc(c.group)}</td><td>${esc(c.name)}</td><td><span class="tag ${c.passed ? "ok" : "err"}">${c.passed ? "通过" : "失败"}</span></td><td style="font-family:var(--mono)">${c.duration_ms} ms</td><td style="font-size:12px;color:var(--mute)">${esc(c.detail)}</td>`;
    body.appendChild(tr);
  });
  toast(`系统自检完成：${d.passed}/${d.total} 通过`);
};
document.getElementById("btnRunMockEval").onclick = () => runEval("mock_demo");
document.getElementById("btnRunRealEval").onclick = () => runEval("real_eval");

/* ==================== 初始化与系统设置 ==================== */
async function refreshState() {
  const res = await api("/api/state");
  App.state = res.settings;
  App.samples = res.samples || [];
  App.adapters = res.adapters || [];

  const activeProv = App.state.providers.find(p => p.id === App.state.active_provider_id) || App.state.providers[0];
  const isMock = App.state.active_provider_id === "mock";
  document.getElementById("activeModelPill").textContent = activeProv.model_name;
  document.getElementById("btnModeMock").classList.toggle("on", isMock);
  document.getElementById("btnModeReal").classList.toggle("on", !isMock);
  document.getElementById("wsModeBadge").textContent = isMock ? "Mock 演示" : "真实模型";

  // 渲染首页 Adapter 状态
  document.getElementById("homeAdapters").innerHTML = App.adapters.map(a =>
    `<div style="padding:5px 0;border-bottom:1px solid var(--border);display:flex;justify-content:space-between;">
      <strong>${esc(a.name)}</strong><span style="font-family:var(--mono);color:var(--teal);">${esc(a.backend)}</span>
    </div>`
  ).join("");

  // 渲染首页演示病例表与工作台左侧列表
  const hBody = document.getElementById("homeSampleTable");
  const wsList = document.getElementById("wsCaseList");
  hBody.innerHTML = ""; wsList.innerHTML = "";
  const modToProf = { ct_3d: "ct_lung_nodule", mri_3d: "mri_brain_lesion", ultrasound: "ultrasound_mass", dynamic_video: "us_dynamic_lesion", wsi_pathology: "wsi_nuclear_atypia" };

  App.samples.forEach(s => {
    const cObj = { case_id: s.case_id, modality: s.modality, file_path: s.file_path, profile_key: modToProf[s.modality] || "ct_lung_nodule", custom_path: "" };
    const tr = document.createElement("tr");
    tr.innerHTML = `<td><strong>${esc(s.case_id)}</strong></td><td>${esc(s.modality)}</td><td style="font-family:var(--mono)">${esc(s.file_path)}</td><td>${esc(s.gt_diagnosis)}</td><td><button class="btn">载入工作台</button></td>`;
    tr.querySelector("button").onclick = () => { selectCase(cObj); document.getElementById("wsRunScope").value = "agent_case"; switchPage("workstation"); };
    hBody.appendChild(tr);

    const item = document.createElement("div");
    item.className = "case-list-item";
    item.dataset.cid = s.case_id;
    item.innerHTML = `<div class="cid"><span>${esc(s.case_id)}</span><span style="color:var(--teal);font-family:var(--mono)">${esc(s.modality)}</span></div><div class="csub">${esc(s.file_path)}</div>`;
    item.onclick = () => { selectCase(cObj); document.getElementById("wsRunScope").value = "agent_case"; };
    wsList.appendChild(item);
  });

  if (!App.selectedCase.case_id && App.samples.length) {
    const first = App.samples[0];
    selectCase({ case_id: first.case_id, modality: first.modality, file_path: first.file_path, profile_key: modToProf[first.modality] || "ct_lung_nodule", custom_path: "" });
  }

  // 填充系统设置
  const sel = document.getElementById("setProvider");
  sel.innerHTML = "";
  App.state.providers.forEach(p => sel.add(new Option(p.name, p.id)));
  sel.value = App.state.active_provider_id;
  loadProviderFields();

  document.getElementById("setGuard").checked = !!App.state.plugins.anti_hallucination_guard;
  document.getElementById("setPrune").checked = !!App.state.plugins.visual_token_pruning;
  document.getElementById("setTraj").checked = !!App.state.plugins.jsonl_trajectory_logger;
  document.getElementById("setMinimal").checked = !!App.state.plugins.minimal_tool_locking;
  document.getElementById("setTextOnly").checked = !!App.state.plugins.text_only_quant_mode;
  document.getElementById("setMaxSteps").value = App.state.runtime.max_steps;
  document.getElementById("setOvSize").value = App.state.runtime.overview_size;
  document.getElementById("setRoiSize").value = App.state.runtime.roi_size;
  if (document.getElementById("setTemp")) {
    document.getElementById("setTemp").value = App.state.runtime.temperature !== undefined ? App.state.runtime.temperature : 0.1;
  }

  // 填充工作台专病选择器与高级设置专病编辑器
  const wsProf = document.getElementById("wsProfileSelect");
  const edProf = document.getElementById("edProfileSelect");
  const prevEd = edProf ? edProf.value : "";
  if (wsProf) wsProf.innerHTML = "";
  if (edProf) edProf.innerHTML = "";
  Object.entries(App.state.profiles || {}).forEach(([k, v]) => {
    if (wsProf) wsProf.add(new Option(v.label || k, k));
    if (edProf) edProf.add(new Option(`${k} — ${v.label || k}`, k));
  });
  if (wsProf && App.selectedCase.profile_key && (App.state.profiles || {})[App.selectedCase.profile_key]) {
    wsProf.value = App.selectedCase.profile_key;
  }
  if (edProf && prevEd && (App.state.profiles || {})[prevEd]) edProf.value = prevEd;
  if (document.getElementById("edSystemPrompt")) {
    document.getElementById("edSystemPrompt").value = App.state.system_prompt || "";
  }
  loadProfileEditor();
  loadHomeRecentTraj();
}

function loadProviderFields() {
  const id = document.getElementById("setProvider").value;
  const p = App.state.providers.find(x => x.id === id);
  if (!p) return;
  document.getElementById("setBaseUrl").value = p.base_url || "";
  document.getElementById("setModelName").value = p.model_name || "";
  document.getElementById("setApiKey").value = p.api_key || "";
}
document.getElementById("setProvider").onchange = loadProviderFields;

document.getElementById("btnSaveModel").onclick = async () => {
  const id = document.getElementById("setProvider").value;
  const p = App.state.providers.find(x => x.id === id);
  if (p) {
    p.base_url = document.getElementById("setBaseUrl").value.trim();
    p.model_name = document.getElementById("setModelName").value.trim();
    p.api_key = document.getElementById("setApiKey").value.trim();
  }
  App.state.active_provider_id = id;
  if (document.getElementById("setTemp")) App.state.runtime.temperature = parseFloat(document.getElementById("setTemp").value || "0.1");
  await api("/api/save-settings", App.state);
  await refreshState();
  toast("已保存并激活模型：" + (p ? p.model_name : id));
};

document.getElementById("btnPingModel").onclick = async () => {
  document.getElementById("setPingOut").textContent = "测试中...";
  const id = document.getElementById("setProvider").value;
  const bu = document.getElementById("setBaseUrl").value.trim();
  const mn = document.getElementById("setModelName").value.trim();
  const ak = document.getElementById("setApiKey").value.trim();
  const d = await api("/api/ping-model", { provider_id: id, base_url: bu, model_name: mn, api_key: ak });
  document.getElementById("setPingOut").textContent = JSON.stringify(d, null, 2);
  if (d.status === "ok") {
    const p = App.state.providers.find(x => x.id === id);
    if (p) { p.base_url = bu; p.model_name = mn; p.api_key = ak; }
    App.state.active_provider_id = id;
    await api("/api/save-settings", App.state);
    await refreshState();
    toast("连通成功并已自动激活：" + mn);
  }
};

document.getElementById("btnSavePlugins").onclick = async () => {
  App.state.plugins.anti_hallucination_guard = document.getElementById("setGuard").checked;
  App.state.plugins.visual_token_pruning = document.getElementById("setPrune").checked;
  App.state.plugins.jsonl_trajectory_logger = document.getElementById("setTraj").checked;
  App.state.plugins.minimal_tool_locking = document.getElementById("setMinimal").checked;
  App.state.plugins.text_only_quant_mode = document.getElementById("setTextOnly").checked;
  App.state.runtime.max_steps = parseInt(document.getElementById("setMaxSteps").value || "6", 10);
  App.state.runtime.overview_size = parseInt(document.getElementById("setOvSize").value || "896", 10);
  App.state.runtime.roi_size = parseInt(document.getElementById("setRoiSize").value || "448", 10);
  await api("/api/save-settings", App.state);
  toast("插件与预算配置已保存，将作用于下一次分析");
};

document.getElementById("btnModeMock").onclick = async () => {
  App.state.active_provider_id = "mock";
  await api("/api/save-settings", App.state);
  await refreshState();
  toast("已切换为：离线 Mock 演示模式");
};

document.getElementById("btnModeReal").onclick = async () => {
  const realProv = App.state.providers.find(p => p.id !== "mock" && p.api_key)
    || App.state.providers.find(p => p.id === "deepseek")
    || App.state.providers[1];
  App.state.active_provider_id = realProv.id;
  await api("/api/save-settings", App.state);
  await refreshState();
  toast("已切换为：联网真实模型 (" + realProv.model_name + ")");
};

/* ==================== CT/MRI 3D 动态切片巡航（Cine Playback & MPR） ==================== */
function stopCinePlay() {
  if (App.cine.timer) {
    clearInterval(App.cine.timer);
    App.cine.timer = null;
  }
  App.cine.playing = false;
  const btn = document.getElementById("btnCinePlay");
  if (btn) {
    btn.textContent = "动态播放";
    btn.classList.remove("active");
  }
}

async function initVolumeCine() {
  stopCinePlay();
  App.cine.active = false;
  App.cine.showing = false;
  App.cine.cache.clear();
  const bar = document.getElementById("vpCineBar");
  if (!App.selectedCase || !App.selectedCase.case_id) {
    bar.style.display = "none";
    return;
  }
  try {
    const meta = await api("/api/volume-meta", {
      sample_id: App.selectedCase.case_id,
      custom_path: App.selectedCase.custom_path || "",
      modality: App.selectedCase.modality || "",
    });
    if (!meta || !meta.is_volume) {
      bar.style.display = "none";
      return;
    }
    App.cine.active = true;
    App.cine.planes = meta.planes || { axial: 1, coronal: 1, sagittal: 1 };
    App.cine.plane = "axial";
    App.cine.windowPreset = (meta.modality || "").includes("ct") ? "lung" : "default";
    document.getElementById("cinePlane").value = App.cine.plane;
    document.getElementById("cineWindow").value = App.cine.windowPreset;
    bar.style.display = "flex";
    const total = App.cine.planes[App.cine.plane] || 1;
    App.cine.maxIndex = Math.max(0, total - 1);
    const slider = document.getElementById("cineSlider");
    slider.min = "0";
    slider.max = String(App.cine.maxIndex);
    await loadCineSlice(Math.floor(total / 2));
  } catch (_e) {
    bar.style.display = "none";
  }
}

async function loadCineSlice(idx) {
  if (!App.cine.active || App.cine.busy) return;
  const total = App.cine.planes[App.cine.plane] || 1;
  const clamped = ((idx % total) + total) % total;
  App.cine.index = clamped;
  App.cine.maxIndex = Math.max(0, total - 1);
  const slider = document.getElementById("cineSlider");
  slider.max = String(App.cine.maxIndex);
  slider.value = String(clamped);
  document.getElementById("cineIndexLabel").textContent = `${clamped + 1} / ${total}`;

  const cacheKey = `${App.selectedCase.case_id}|${App.selectedCase.custom_path || ""}|${App.cine.plane}|${App.cine.windowPreset}|${App.cine.customWW || ''}|${App.cine.customWL || ''}|${clamped}`;
  if (App.cine.cache.has(cacheKey)) {
    const cached = App.cine.cache.get(cacheKey);
    App.cine.image_b64 = cached.image_b64;
    App.cine.label = `${App.cine.plane.toUpperCase()} #${clamped + 1}/${total} (${App.cine.windowPreset})`;
    App.cine.showing = true;
    renderViewport();
    return;
  }

  App.cine.busy = true;
  try {
    const d = await api("/api/volume-slice", {
      sample_id: App.selectedCase.case_id,
      custom_path: App.selectedCase.custom_path || "",
      plane: App.cine.plane,
      index: clamped,
      window_preset: App.cine.windowPreset,
      ww: App.cine.customWW,
      wl: App.cine.customWL,
      size: 512,
    });
    if (d && d.image_b64) {
      if (App.cine.cache.size > 160) {
        const firstKey = App.cine.cache.keys().next().value;
        App.cine.cache.delete(firstKey);
      }
      App.cine.cache.set(cacheKey, d);
      App.cine.image_b64 = d.image_b64;
      App.cine.label = `${App.cine.plane.toUpperCase()} #${clamped + 1}/${total} (${App.cine.windowPreset})`;
      App.cine.showing = true;
      renderViewport();
    }
  } finally {
    App.cine.busy = false;
  }
}

function startCinePlay() {
  if (!App.cine.active) return;
  stopCinePlay();
  App.cine.playing = true;
  const btn = document.getElementById("btnCinePlay");
  btn.textContent = "暂停播放";
  btn.classList.add("active");
  const intervalMs = parseInt(document.getElementById("cineFps").value || "125", 10);
  App.cine.timer = setInterval(() => {
    if (!App.cine.busy) loadCineSlice(App.cine.index + 1);
  }, intervalMs);
}

document.getElementById("btnCinePlay").onclick = () => {
  if (App.cine.playing) stopCinePlay();
  else startCinePlay();
};
document.getElementById("cineSlider").oninput = (e) => {
  stopCinePlay();
  loadCineSlice(parseInt(e.target.value || "0", 10));
};
document.getElementById("cinePlane").onchange = (e) => {
  const wasPlaying = App.cine.playing;
  stopCinePlay();
  App.cine.plane = e.target.value;
  const total = App.cine.planes[App.cine.plane] || 1;
  loadCineSlice(Math.floor(total / 2)).then(() => { if (wasPlaying) startCinePlay(); });
};
const _WIN_MAP = { default: [400, 40], lung: [1500, -600], mediastinum: [350, 40], bone: [1800, 400], brain: [80, 40] };
document.getElementById("cineWindow").onchange = (e) => {
  App.cine.windowPreset = e.target.value;
  App.cine.customWW = null; App.cine.customWL = null;
  const pair = _WIN_MAP[e.target.value] || [400, 40];
  if (document.getElementById("cineWW")) document.getElementById("cineWW").value = String(pair[0]);
  if (document.getElementById("cineWL")) document.getElementById("cineWL").value = String(pair[1]);
  loadCineSlice(App.cine.index);
};
function applyCustomWWWL() {
  const ww = parseFloat(document.getElementById("cineWW").value);
  const wl = parseFloat(document.getElementById("cineWL").value);
  if (!Number.isNaN(ww) && ww > 1 && !Number.isNaN(wl)) {
    App.cine.customWW = ww; App.cine.customWL = wl;
    loadCineSlice(App.cine.index);
  }
}
document.getElementById("cineWW").onchange = applyCustomWWWL;
document.getElementById("cineWL").onchange = applyCustomWWWL;
document.getElementById("cineFps").onchange = () => {
  if (App.cine.playing) startCinePlay();
};

/* ==================== 动态影像时间轴 & WSI 多倍率病理浏览 ==================== */
function stopVideoPlay() {
  if (App.video.timer) { clearInterval(App.video.timer); App.video.timer = null; }
  App.video.playing = false;
  const b = document.getElementById("btnVideoPlay");
  if (b) { b.textContent = "播放视频"; b.classList.remove("active"); }
}

function stopAllLivePlayback() {
  stopCinePlay();
  stopVideoPlay();
}

async function initInteractiveViewer() {
  stopAllLivePlayback();
  App.cine.active = false; App.cine.showing = false; App.cine.cache.clear();
  App.video.active = false; App.video.showing = false; App.video.cache.clear();
  App.wsi.active = false; App.wsi.showing = false;
  document.getElementById("vpCineBar").style.display = "none";
  document.getElementById("vpVideoBar").style.display = "none";
  document.getElementById("vpWsiBar").style.display = "none";

  if (!App.selectedCase || !App.selectedCase.case_id) return;
  const mod = (App.selectedCase.modality || "").toLowerCase();
  if (mod === "dynamic_video") {
    await initVideoTimeline();
  } else if (mod === "wsi_pathology") {
    await initWsiViewer();
  } else {
    await initVolumeCine();
  }
}

async function initVideoTimeline() {
  try {
    const meta = await api("/api/video-meta", {
      sample_id: App.selectedCase.case_id,
      custom_path: App.selectedCase.custom_path || "",
      modality: App.selectedCase.modality || "",
    });
    if (!meta || !meta.is_video) return;
    App.video.active = true;
    App.video.numFrames = meta.num_frames || 1;
    App.video.fps = meta.fps || 15;
    const slider = document.getElementById("videoSlider");
    slider.min = "0";
    slider.max = String(Math.max(0, App.video.numFrames - 1));
    document.getElementById("vpVideoBar").style.display = "flex";
    await loadVideoFrame(0);
  } catch (_e) {}
}

async function loadVideoFrame(idx) {
  if (!App.video.active || App.video.busy) return;
  const n = Math.max(1, App.video.numFrames);
  const clamped = ((idx % n) + n) % n;
  App.video.index = clamped;
  document.getElementById("videoSlider").value = String(clamped);

  const key = `${App.selectedCase.case_id}|${App.selectedCase.custom_path || ""}|${clamped}`;
  if (App.video.cache.has(key)) {
    const c = App.video.cache.get(key);
    App.video.image_b64 = c.image_b64;
    App.video.label = `动态影像 F${clamped + 1}/${n} (${c.timestamp_sec}s)`;
    document.getElementById("videoIndexLabel").textContent = `F${clamped + 1}/${n} (${c.timestamp_sec}s)`;
    App.video.showing = true;
    renderViewport();
    return;
  }

  App.video.busy = true;
  try {
    const d = await api("/api/video-frame", {
      sample_id: App.selectedCase.case_id,
      custom_path: App.selectedCase.custom_path || "",
      index: clamped,
      size: 512,
    });
    if (d && d.image_b64) {
      if (App.video.cache.size > 120) App.video.cache.delete(App.video.cache.keys().next().value);
      App.video.cache.set(key, d);
      App.video.image_b64 = d.image_b64;
      App.video.label = `动态影像 F${clamped + 1}/${n} (${d.timestamp_sec}s)`;
      document.getElementById("videoIndexLabel").textContent = `F${clamped + 1}/${n} (${d.timestamp_sec}s)`;
      App.video.showing = true;
      renderViewport();
    }
  } finally {
    App.video.busy = false;
  }
}

function startVideoPlay() {
  if (!App.video.active) return;
  stopVideoPlay();
  App.video.playing = true;
  const b = document.getElementById("btnVideoPlay");
  b.textContent = "暂停视频";
  b.classList.add("active");
  const ms = parseInt(document.getElementById("videoFps").value || "100", 10);
  App.video.timer = setInterval(() => {
    if (!App.video.busy) loadVideoFrame(App.video.index + 1);
  }, ms);
}

document.getElementById("btnVideoPlay").onclick = () => {
  if (App.video.playing) stopVideoPlay();
  else startVideoPlay();
};
document.getElementById("videoSlider").oninput = (e) => {
  stopVideoPlay();
  loadVideoFrame(parseInt(e.target.value || "0", 10));
};
document.getElementById("videoFps").onchange = () => { if (App.video.playing) startVideoPlay(); };

async function initWsiViewer() {
  try {
    const meta = await api("/api/wsi-meta", {
      sample_id: App.selectedCase.case_id,
      custom_path: App.selectedCase.custom_path || "",
      modality: App.selectedCase.modality || "",
    });
    if (!meta || !meta.is_wsi) return;
    App.wsi.active = true;
    App.wsi.mode = "overview";
    App.wsi.maxLevel = meta.max_level || 0;
    App.wsi.dims = meta.level_dimensions || [];
    App.wsi.downsamples = meta.level_downsamples || [];
    App.wsi.overview_b64 = meta.overview_b64 || "";
    App.wsi.image_b64 = App.wsi.overview_b64;
    App.wsi.label = `WSI 全览概览 (${(App.wsi.dims[0] || [0,0]).join("×")})`;

    const sel = document.getElementById("wsiLevel");
    sel.innerHTML = "";
    App.wsi.downsamples.forEach((ds, lvl) => {
      sel.add(new Option(`Level ${lvl} (下采样 ${ds}x)`, String(lvl)));
    });
    sel.value = "0";
    document.getElementById("vpWsiBar").style.display = "flex";
    document.getElementById("btnWsiOverview").classList.add("active");
    document.getElementById("wsiMetaLabel").textContent = "点击全览图即可高倍放大";
    App.wsi.showing = true;
    renderViewport();
  } catch (_e) {}
}

async function loadWsiTile(level, cx, cy) {
  if (!App.wsi.active || App.wsi.busy) return;
  App.wsi.busy = true;
  try {
    const d = await api("/api/wsi-tile", {
      sample_id: App.selectedCase.case_id,
      custom_path: App.selectedCase.custom_path || "",
      level,
      center_x_norm: cx,
      center_y_norm: cy,
      tile_size: 448,
    });
    if (d && d.image_b64) {
      App.wsi.mode = "tile";
      App.wsi.level = level;
      App.wsi.cx = cx;
      App.wsi.cy = cy;
      App.wsi.image_b64 = d.image_b64;
      const tr = d.meta && d.meta.tissue_ratio !== undefined ? Math.round(d.meta.tissue_ratio * 100) + "%" : "-";
      App.wsi.label = `WSI 高倍 L${level} (${cx},${cy}) · 组织占比 ${tr}`;
      document.getElementById("wsiX").value = String(cx);
      document.getElementById("wsiY").value = String(cy);
      document.getElementById("wsiLevel").value = String(level);
      document.getElementById("btnWsiOverview").classList.remove("active");
      document.getElementById("wsiMetaLabel").textContent = `组织占比 ${tr} · Box ${JSON.stringify((d.meta && d.meta.level0_bbox) || [])}`;
      App.wsi.showing = true;
      renderViewport();
    }
  } finally {
    App.wsi.busy = false;
  }
}

document.getElementById("btnWsiOverview").onclick = () => {
  if (!App.wsi.active) return;
  App.wsi.mode = "overview";
  App.wsi.image_b64 = App.wsi.overview_b64;
  App.wsi.label = `WSI 全览概览 (${(App.wsi.dims[0] || [0,0]).join("×")})`;
  App.wsi.showing = true;
  document.getElementById("btnWsiOverview").classList.add("active");
  document.getElementById("wsiMetaLabel").textContent = "点击全览图即可高倍放大";
  renderViewport();
};
document.getElementById("btnWsiLoadTile").onclick = () => {
  const lvl = parseInt(document.getElementById("wsiLevel").value || "0", 10);
  const cx = parseInt(document.getElementById("wsiX").value || "500", 10);
  const cy = parseInt(document.getElementById("wsiY").value || "500", 10);
  loadWsiTile(lvl, cx, cy);
};
document.getElementById("vpImage").addEventListener("click", (e) => {
  if (!App.wsi.active || !App.wsi.showing || App.wsi.mode !== "overview") return;
  const rect = e.target.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  const cx = Math.max(0, Math.min(1000, Math.round(((e.clientX - rect.left) / rect.width) * 1000)));
  const cy = Math.max(0, Math.min(1000, Math.round(((e.clientY - rect.top) / rect.height) * 1000)));
  const lvl = parseInt(document.getElementById("wsiLevel").value || "0", 10);
  loadWsiTile(lvl, cx, cy);
});

/* ==================== P2: 评测可视化柱状图 / 复核联动 / Markdown & HTML 临床报告导出 ==================== */
function renderEvalVisuals(d) {
  const banner = document.getElementById("evalModeBanner");
  const vizBox = document.getElementById("evalVizBox");
  const casesBox = document.getElementById("evalCasesBox");
  const chartWrap = document.getElementById("evalChartWrap");
  const tbody = document.getElementById("evalCasesBody");
  const qBadge = document.getElementById("evalQueueCount");

  banner.style.display = "flex";
  banner.className = "eval-banner " + (d.is_mock_demo ? "mock" : "real");
  document.getElementById("evalBannerText").textContent = d.is_mock_demo
    ? "当前展示为【离线 Mock 演示评测】数据，仅用于流程冒烟与现场展示，不代表真实模型临床准确率。"
    : "当前展示为【真实大模型评测】结果，所有指标均来自真实推理返回。";
  document.getElementById("evalBannerSub").textContent = `总病例 ${d.total_cases} · 复核队列 ${d.expert_review_queue_count || 0}`;

  const cases = d.cases || [];
  if (!cases.length) {
    vizBox.style.display = "none";
    casesBox.style.display = "none";
    return;
  }

  const barW = 76;
  const gap = 36;
  const padL = 48;
  const padT = 22;
  const chartH = 140;
  const svgW = Math.max(520, padL + cases.length * (barW + gap) + 30);
  const svgH = padT + chartH + 46;
  const refY = padT + chartH * 0.5;

  let svgParts = [
    `<svg width="${svgW}" height="${svgH}" viewBox="0 0 ${svgW} ${svgH}" xmlns="http://www.w3.org/2000/svg" style="display:block;font-family:var(--mono);">`,
    `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + chartH}" stroke="#cbd5e1" stroke-width="1"/>`,
    `<line x1="${padL}" y1="${padT + chartH}" x2="${svgW - 16}" y2="${padT + chartH}" stroke="#cbd5e1" stroke-width="1"/>`,
    `<line x1="${padL}" y1="${refY}" x2="${svgW - 16}" y2="${refY}" stroke="#94a3b8" stroke-dasharray="4,4" stroke-width="1"/>`,
    `<text x="6" y="${refY + 4}" font-size="10" fill="#64748b">0.50</text>`,
    `<text x="6" y="${padT + 8}" font-size="10" fill="#64748b">1.00</text>`,
    `<text x="6" y="${padT + chartH}" font-size="10" fill="#64748b">0.00</text>`,
  ];

  cases.forEach((c, i) => {
    const iou = Math.max(0, Math.min(1, Number(c.best_iou || 0)));
    const h = Math.round(iou * chartH);
    const x = padL + 16 + i * (barW + gap);
    const y = padT + chartH - h;
    const ok = c.status === "success" && c.diag_hit && iou >= 0.5;
    const fill = c.status !== "success" ? "#dc2626" : (ok ? "#0f766e" : "#d97706");
    svgParts.push(
      `<rect x="${x}" y="${y}" width="${barW}" height="${Math.max(2, h)}" rx="4" fill="${fill}" opacity="0.9"/>`,
      `<text x="${x + barW / 2}" y="${Math.max(12, y - 5)}" text-anchor="middle" font-size="11" font-weight="700" fill="${fill}">${iou.toFixed(2)}</text>`,
      `<text x="${x + barW / 2}" y="${padT + chartH + 15}" text-anchor="middle" font-size="10" fill="#1e293b">${esc(c.case_id)}</text>`,
      `<text x="${x + barW / 2}" y="${padT + chartH + 29}" text-anchor="middle" font-size="9" fill="#64748b">${esc(c.modality)} · ${Math.round(c.latency_ms || 0)}ms</text>`
    );
  });
  svgParts.push(`</svg>`);
  chartWrap.innerHTML = svgParts.join("");
  vizBox.style.display = "block";

  qBadge.textContent = `待专家复核: ${d.expert_review_queue_count || 0}`;
  qBadge.className = "tag " + ((d.expert_review_queue_count || 0) > 0 ? "err" : "ok");
  tbody.innerHTML = "";
  cases.forEach(c => {
    const tr = document.createElement("tr");
    const ok = c.status === "success" && c.diag_hit && Number(c.best_iou || 0) >= 0.5;
    const trajName = c.trajectory_path ? String(c.trajectory_path).split(/[\\/]/).pop() : "";
    tr.innerHTML = `
      <td style="font-family:var(--mono);font-weight:600;">${esc(c.case_id)}</td>
      <td>${esc(c.modality)}</td>
      <td>${esc(c.primary_diagnosis || c.error || "-")}</td>
      <td style="font-family:var(--mono);color:${ok ? '#0f766e' : '#b45309'};font-weight:600;">${Number(c.best_iou || 0).toFixed(3)}</td>
      <td style="font-family:var(--mono);">${esc(c.verified_evidences || "-")}</td>
      <td style="font-family:var(--mono);">${Math.round(c.latency_ms || 0)} ms</td>
      <td style="display:flex;gap:6px;">
        <button type="button" class="btn btn-review-ws">去工作台复核</button>
        ${trajName ? `<button type="button" class="btn btn-replay-traj">回放轨迹</button>` : ""}
      </td>
    `;
    tr.querySelector(".btn-review-ws").onclick = () => {
      const sample = (App.samples || []).find(s => s.case_id === c.case_id);
      if (sample) {
        const modToProf = { ct_3d: "ct_lung_nodule", mri_3d: "mri_brain_lesion", ultrasound: "ultrasound_mass", dynamic_video: "us_dynamic_lesion", wsi_pathology: "wsi_nuclear_atypia" };
        selectCase({ case_id: sample.case_id, modality: sample.modality, file_path: sample.file_path, profile_key: modToProf[sample.modality] || "ct_lung_nodule", custom_path: "" });
      }
      switchPage("workstation");
      toast(`已载入病例 ${c.case_id} 进行人工复核`);
    };
    const replayBtn = tr.querySelector(".btn-replay-traj");
    if (replayBtn) {
      replayBtn.onclick = async () => {
        switchPage("history");
        const det = await api("/api/trajectory-detail", { filename: trajName });
        document.getElementById("historyDetail").textContent = JSON.stringify(det.events || det, null, 2);
        toast(`已加载轨迹回放：${trajName}`);
      };
    }
    tbody.appendChild(tr);
  });
  casesBox.style.display = "block";
}

function downloadTextFile(filename, content, mime) {
  const blob = new Blob([content], { type: mime });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
}

function buildMarkdownReport(rep) {
  const isMock = App.state && App.state.active_provider_id === "mock";
  const evs = rep.evidences || [];
  const lines = [
    `# Med-Harness 结构化医学影像辅助分析报告`,
    ``,
    `- **病例编号**: ${rep.case_id || App.selectedCase.case_id || "-"}`,
    `- **影像模态**: ${rep.modality || App.selectedCase.modality || "-"}`,
    `- **数据来源模式**: ${isMock ? "离线 Mock 演示模式（仅供演示，非真实临床推理）" : "联网真实模型推理"}`,
    `- **验证状态**: ${rep.verification_status || "-"}`,
    `- **置信度**: ${rep.confidence !== undefined ? rep.confidence : "-"}`,
    ``,
    `## 一、主要诊断结论`,
    `${rep.primary_diagnosis || "-"}`,
    ``,
    `## 二、鉴别诊断`,
    `${(rep.differential_diagnoses || []).map(x => `- ${x}`).join("\n") || "- 无"}`,
    ``,
    `## 三、综合影像推理摘要`,
    `${rep.reasoning_summary || "-"}`,
    ``,
    `## 四、空间定位与可溯源证据链 (${evs.length} 项)`,
    `| 证据 ID | 视图来源 | 解剖部位 | 最大径(mm) | 体积(mm³) | 密度特征 | 物理坐标(mm) | 核验状态 | 影像所见 |`,
    `| --- | --- | --- | --- | --- | --- | --- | --- | --- |`,
  ];
  evs.forEach(e => {
    const st = (e.verified || e.verification_status === "verified") ? "已验证" : (e.verification_status || "未验证");
    lines.push(`| ${e.evidence_id || "-"} | ${e.source_view_id || "-"} | ${e.anatomical_location || e.modality_anchor || "-"} | ${e.max_diameter_mm ?? "-"} | ${e.volume_mm3 ?? "-"} | ${e.density_uniformity || "-"} | ${JSON.stringify(e.physical_coordinate_mm || [])} | ${st} | ${String(e.finding || "-").replace(/\|/g, "/")} |`);
  });
  lines.push(``, `---`, `*免责声明：本报告由医学影像研究辅助系统自动生成，仅供科研与辅助参考，不可替代执业医师临床诊断。*`);
  return lines.join("\n");
}

function buildClinicalHtmlReport(rep) {
  const isMock = App.state && App.state.active_provider_id === "mock";
  const evs = rep.evidences || [];
  const imgsHtml = (App.views || []).slice(0, 4).map(v =>
    `<div style="border:1px solid #d5dde5;border-radius:6px;overflow:hidden;background:#0b0f14;">
      <img src="data:image/png;base64,${v.image_b64}" style="width:100%;display:block;" />
      <div style="padding:6px 8px;color:#cbd5e1;font-size:12px;font-family:monospace;">${esc(v.view_id || "")} · ${esc(v.label || "")}</div>
    </div>`
  ).join("");
  const evRows = evs.map(e => {
    const ok = e.verified || e.verification_status === "verified";
    return `<tr>
      <td style="font-family:monospace;font-weight:600;">${esc(e.evidence_id)}</td>
      <td style="font-family:monospace;">${esc(e.source_view_id || "-")}</td>
      <td>${esc(e.anatomical_location || e.modality_anchor || "-")}</td>
      <td style="font-family:monospace;">${e.max_diameter_mm !== undefined && e.max_diameter_mm !== null ? esc(e.max_diameter_mm + " mm / " + (e.volume_mm3 ?? "-") + " mm³") : esc(JSON.stringify(e.bbox_norm || []))}</td>
      <td style="font-family:monospace;">${esc(JSON.stringify(e.physical_coordinate_mm || []))}</td>
      <td style="color:${ok ? '#0f766e' : '#dc2626'};font-weight:600;">${ok ? "已验证" : esc(e.verification_status || "未验证")}</td>
      <td>${esc(e.finding || "-")}</td>
    </tr>`;
  }).join("");

  return `<!DOCTYPE html><html lang="zh-CN"><head><meta charset="UTF-8" /><title>临床影像分析报告 - ${esc(rep.case_id || "")}</title>
<style>
  body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC",sans-serif;color:#111827;background:#f8fafc;margin:0;padding:24px;}
  .sheet{max-width:980px;margin:0 auto;background:#fff;border:1px solid #d5dde5;border-radius:8px;padding:28px 32px;}
  .head{display:flex;justify-content:space-between;align-items:flex-end;border-bottom:2px solid #0f766e;padding-bottom:12px;margin-bottom:18px;}
  h1{margin:0;font-size:20px;color:#0f172a;} h2{font-size:15px;color:#0f766e;margin:18px 0 8px;}
  .meta{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;background:#f4f6f8;padding:12px;border-radius:6px;font-size:13px;}
  table{width:100%;border-collapse:collapse;font-size:12px;} th,td{border:1px solid #d5dde5;padding:7px 8px;text-align:left;} th{background:#f4f6f8;}
  .img-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin-top:8px;}
  .warn{background:#fef3c7;color:#92400e;border:1px solid #fcd34d;padding:8px 12px;border-radius:6px;font-size:12px;margin-bottom:14px;}
  @media print{body{background:#fff;padding:0;}.sheet{border:none;}}
</style></head><body><div class="sheet">
  <div class="head"><div><h1>Med-Harness 结构化医学影像辅助分析报告</h1><div style="font-size:12px;color:#64748b;margin-top:4px;">可溯源空间证据链报告</div></div><div style="font-size:12px;color:#64748b;">生成时间：${new Date().toLocaleString()}</div></div>
  ${isMock ? `<div class="warn">提示：本报告生成于【离线 Mock 演示模式】，仅供系统功能演示，不代表真实模型临床推理结论。</div>` : ""}
  <div class="meta">
    <div><strong>病例编号：</strong>${esc(rep.case_id || App.selectedCase.case_id || "-")}</div>
    <div><strong>影像模态：</strong>${esc(rep.modality || App.selectedCase.modality || "-")}</div>
    <div><strong>验证状态：</strong>${esc(rep.verification_status || "-")}</div>
  </div>
  <h2>一、主要诊断结论</h2><p style="font-size:15px;font-weight:700;">${esc(rep.primary_diagnosis || "-")}</p>
  <h2>二、鉴别诊断与推理摘要</h2><p><strong>鉴别诊断：</strong>${esc((rep.differential_diagnoses || []).join("；") || "-")}</p><p style="line-height:1.65;color:#334155;">${esc(rep.reasoning_summary || "-")}</p>
  <h2>三、空间定位与可溯源证据清单</h2>
  <table><thead><tr><th>ID</th><th>视图来源</th><th>解剖部位</th><th>最大径 / 体积</th><th>物理坐标(mm)</th><th>核验状态</th><th>影像所见</th></tr></thead><tbody>${evRows || '<tr><td colspan="7">暂无证据</td></tr>'}</tbody></table>
  ${imgsHtml ? `<h2>四、关键影像视图留档</h2><div class="img-grid">${imgsHtml}</div>` : ""}
  <p style="margin-top:22px;font-size:11px;color:#64748b;border-top:1px solid #e2e8f0;padding-top:10px;">免责声明：本报告仅供医学影像研究与辅助分析参考，不可替代执业医师临床诊断。</p>
</div></body></html>`;
}

document.getElementById("btnExportMd").onclick = () => {
  if (!App.lastReport) { toast("请先运行病例分析后再导出报告"); return; }
  const md = App.lastMedicalReportMd || buildMarkdownReport(App.lastReport);
  downloadTextFile(`${App.lastReport.case_id || "diagnosis"}_medical_report.md`, md, "text/markdown;charset=utf-8");
  toast("已导出 Markdown 医学报告");
};

document.getElementById("btnExportHtml").onclick = () => {
  if (!App.lastReport) { toast("请先运行病例分析后再导出报告"); return; }
  const htmlDoc = App.lastMedicalReportHtml || buildClinicalHtmlReport(App.lastReport);
  downloadTextFile(`${App.lastReport.case_id || "diagnosis"}_medical_report.html`, htmlDoc, "text/html;charset=utf-8");
  toast("已导出带病灶标注图的正式医学报告 HTML");
};

async function openCurrentCaseInSlicer() {
  const payload = {
    sample_id: (App.selectedCase && App.selectedCase.case_id) || "",
    custom_path: (App.selectedCase && App.selectedCase.custom_path) || "",
    evidences: App.evidences || [],
    lesion_profile: App.lastLesionProfile || null,
  };
  try {
    toast("正在准备 CT/MRI 体数据与病灶 3D 框并调用本机 3D Slicer...");
    const resp = await fetch("/api/slicer/launch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (data.error) { toast(`3D Slicer 调用失败：${data.error}`); return; }
    if (data.launched) {
      toast("已拉起本机 3D Slicer 并定位至病灶中心！");
    } else {
      toast(data.message || `未检测到本机 3D Slicer，已导出至：${data.mrk_json_path}`);
    }
  } catch (err) {
    toast(`3D Slicer 联动异常：${err}`);
  }
}

const _btnSlicer = document.getElementById("btnOpenInSlicer");
if (_btnSlicer) _btnSlicer.onclick = openCurrentCaseInSlicer;

const _btnExportSlicer = document.getElementById("btnExportSlicerRoi");
if (_btnExportSlicer) {
  _btnExportSlicer.onclick = async () => {
    if (!App.evidences || App.evidences.length === 0) {
      toast("请先完成分析获取病灶证据后再导出 Slicer ROI");
      return;
    }
    const resp = await fetch("/api/slicer/export-roi", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        sample_id: (App.selectedCase && App.selectedCase.case_id) || "",
        custom_path: (App.selectedCase && App.selectedCase.custom_path) || "",
        evidences: App.evidences,
        lesion_profile: App.lastLesionProfile || null,
      }),
    });
    const data = await resp.json();
    if (data.error) { toast(data.error); return; }
    downloadTextFile(`${data.case_id || "lesion"}_slicer.mrk.json`, JSON.stringify(data.mrk_json, null, 2), "application/json;charset=utf-8");
    toast("已导出 3D Slicer 标准 .mrk.json 病灶框文件");
  };
}

document.getElementById("btnQuickDemo5Mod").onclick = () => {
  switchPage("workstation");
  document.getElementById("wsRunScope").value = "unified_all";
  document.getElementById("wsPromptInput").value = "请联合分析患者五模态影像，完成空间导航、时序追踪与病理多尺度核验并输出结构化诊断报告。";
  runAnalysis();
};


/* ==================== 任务书 V1.0 补齐：通用 Viewer 控件、时间线折叠、专病/Prompt 编辑与模型调试 ==================== */
document.getElementById("btnOrigSize").onclick = () => {
  App.zoom = 1.0; App.panX = 0; App.panY = 0;
  applyViewportTransform();
  toast("已切换为 1:1 原始比例");
};

document.getElementById("btnToggleGrid").onclick = () => {
  App.gridEnabled = !App.gridEnabled;
  const g = document.getElementById("vpGridOverlay");
  const b = document.getElementById("btnToggleGrid");
  if (g) g.classList.toggle("on", App.gridEnabled);
  if (b) {
    b.classList.toggle("active", App.gridEnabled);
    b.textContent = App.gridEnabled ? "网格: 开" : "网格: 关";
  }
};

document.getElementById("btnToggleTimeline").onclick = () => {
  const grid = document.getElementById("wsGrid");
  const btn = document.getElementById("btnToggleTimeline");
  const collapsed = grid.classList.toggle("tl-collapsed");
  btn.textContent = collapsed ? "展开" : "折叠";
};

document.getElementById("btnRetryAnalysis").onclick = () => runAnalysis();
document.getElementById("historyFilter").addEventListener("input", renderHistoryTable);
document.getElementById("historyDays").addEventListener("change", loadHistoryList);

function loadProfileEditor() {
  const sel = document.getElementById("edProfileSelect");
  if (!sel || !App.state || !App.state.profiles) return;
  const p = App.state.profiles[sel.value];
  if (!p) return;
  document.getElementById("edProfLabel").value = p.label || "";
  document.getElementById("edProfModality").value = p.modality || "ct_3d";
  document.getElementById("edProfTools").value = (p.allowed_tools || []).join(", ");
  document.getElementById("edProfCandidates").value = (p.candidate_diagnoses || []).join("\n");
  document.getElementById("edProfInstruction").value = p.focused_instruction || "";
}
document.getElementById("edProfileSelect").onchange = loadProfileEditor;

document.getElementById("btnSavePrompt").onclick = async () => {
  if (!App.state) return;
  App.state.system_prompt = document.getElementById("edSystemPrompt").value;
  await api("/api/save-settings", App.state);
  toast("System Prompt 已保存，将作用于下一次分析");
};

document.getElementById("btnNewProfile").onclick = () => {
  if (!App.state) return;
  const key = "custom_specialty_" + (Object.keys(App.state.profiles || {}).length + 1);
  App.state.profiles[key] = {
    label: "自定义专病：" + key,
    modality: "ct_3d",
    allowed_tools: ["navigate_3d_volume", "commit_evidence_and_measure"],
    candidate_diagnoses: ["阳性病灶", "阴性/未见异常"],
    focused_instruction: "请先查看全局概览，再定位局部 ROI 核验并提交真实空间坐标证据。",
  };
  const sel = document.getElementById("edProfileSelect");
  sel.add(new Option(`${key} — ${App.state.profiles[key].label}`, key));
  sel.value = key;
  loadProfileEditor();
  toast("已新建专病草稿，编辑后点击「保存专病配置」生效");
};

document.getElementById("btnSaveProfile").onclick = async () => {
  if (!App.state) return;
  const k = document.getElementById("edProfileSelect").value;
  if (!k) return;
  App.state.profiles[k] = {
    label: document.getElementById("edProfLabel").value.trim(),
    modality: document.getElementById("edProfModality").value,
    allowed_tools: document.getElementById("edProfTools").value.split(",").map(s => s.trim()).filter(Boolean),
    candidate_diagnoses: document.getElementById("edProfCandidates").value.split("\n").map(s => s.trim()).filter(Boolean),
    focused_instruction: document.getElementById("edProfInstruction").value,
  };
  await api("/api/save-settings", App.state);
  await refreshState();
  toast("专病配置已保存，将作用于下一次分析");
};

document.getElementById("btnSendDirectChat").onclick = async () => {
  const inp = document.getElementById("directChatInput");
  const out = document.getElementById("directChatOut");
  const q = inp.value.trim();
  if (!q) { toast("请输入调试问题"); return; }
  out.textContent = "正在调用当前激活模型...";
  const d = await api("/api/direct-chat", { messages: [{ role: "user", content: q }] });
  if (d.error) { out.textContent = "[调用失败] " + d.error; return; }
  out.textContent = `[${d.model} · ${d.latency_ms} ms]\n\n${d.reply}`;
};


async function loadHomeRecentTraj() {
  const box = document.getElementById("homeRecentTraj");
  if (!box) return;
  try {
    const d = await api("/api/trajectories?days=7");
    const files = (d.files || []).slice(0, 5);
    if (!files.length) {
      box.innerHTML = `<span style="color:var(--mute);">暂无历史分析记录，点击上方「载入工作台」即可开始首次分析。</span>`;
      return;
    }
    box.innerHTML = "";
    files.forEach(f => {
      const row = document.createElement("div");
      row.style.cssText = "display:flex;justify-content:space-between;align-items:center;padding:5px 0;border-bottom:1px solid var(--border);";
      row.innerHTML = `<span style="font-family:var(--mono);font-size:12px;">${esc(f)}</span><button type="button" class="btn" style="padding:2px 8px;font-size:11px;">查看回放</button>`;
      row.querySelector("button").onclick = async () => {
        switchPage("history");
        const det = await api("/api/trajectory-detail", { filename: f });
        document.getElementById("historyDetail").textContent = JSON.stringify(det.events || det, null, 2);
      };
      box.appendChild(row);
    });
  } catch (_e) {}
}
document.getElementById("btnHomeGoHistory").onclick = () => switchPage("history");

refreshState();


/* ==================== 原生内置 3D Slicer 风格三平面 MPR 阅片器 ==================== */
const MprState = {
  active: false,
  shape: [1, 1, 1], // [nz, ny, nx]
  ix: 0,
  iy: 0,
  iz: 0,
  windowPreset: "lung",
  ww: null,
  wl: null,
  loading: false,
  playing: false,
  playTimer: null,
};

function _mprUpdateCrosshairsAndRoi() {
  const [nz, ny, nx] = MprState.shape;
  const px = (MprState.ix / Math.max(1, nx - 1)) * 100;
  const py = (MprState.iy / Math.max(1, ny - 1)) * 100;
  const pz = (MprState.iz / Math.max(1, nz - 1)) * 100;

  const setPos = (hId, vId, topPct, leftPct) => {
    const h = document.getElementById(hId);
    const v = document.getElementById(vId);
    if (h) h.style.top = `${topPct}%`;
    if (v) v.style.left = `${leftPct}%`;
  };
  // Axial: X horizontal, Y vertical
  setPos("mprAxChH", "mprAxChV", py, px);
  // Coronal: X horizontal, Z vertical
  setPos("mprCoChH", "mprCoChV", pz, px);
  // Sagittal: Y horizontal, Z vertical
  setPos("mprSaChH", "mprSaChV", pz, py);

  const axRoi = document.getElementById("mprAxRoi");
  const coRoi = document.getElementById("mprCoRoi");
  const saRoi = document.getElementById("mprSaRoi");
  const ev = (App.evidences && App.evidences[0]) ? App.evidences[0] : null;
  if (ev && ev.bbox_norm && ev.bbox_norm.length === 4) {
    const [x1, y1, x2, y2] = ev.bbox_norm;
    if (axRoi) {
      axRoi.style.display = "block";
      axRoi.style.left = `${x1 / 10}%`;
      axRoi.style.top = `${y1 / 10}%`;
      axRoi.style.width = `${Math.max(2, (x2 - x1) / 10)}%`;
      axRoi.style.height = `${Math.max(2, (y2 - y1) / 10)}%`;
    }
    const zSpanPct = Math.max(6, Math.min(28, ((x2 - x1) / 10) * 0.8));
    const zTop = Math.max(0, pz - zSpanPct / 2);
    if (coRoi) {
      coRoi.style.display = "block";
      coRoi.style.left = `${x1 / 10}%`;
      coRoi.style.top = `${zTop}%`;
      coRoi.style.width = `${Math.max(2, (x2 - x1) / 10)}%`;
      coRoi.style.height = `${zSpanPct}%`;
    }
    if (saRoi) {
      saRoi.style.display = "block";
      saRoi.style.left = `${y1 / 10}%`;
      saRoi.style.top = `${zTop}%`;
      saRoi.style.width = `${Math.max(2, (y2 - y1) / 10)}%`;
      saRoi.style.height = `${zSpanPct}%`;
    }
  } else {
    [axRoi, coRoi, saRoi].forEach(el => { if (el) el.style.display = "none"; });
  }
}

async function refreshMprViews(ix, iy, iz) {
  if (MprState.loading) return;
  MprState.loading = true;
  try {
    const body = {
      sample_id: (App.selectedCase && App.selectedCase.case_id) || "",
      custom_path: (App.selectedCase && App.selectedCase.custom_path) || "",
      window_preset: MprState.windowPreset,
      size: 360,
    };
    if (typeof ix === "number") body.ix = ix;
    if (typeof iy === "number") body.iy = iy;
    if (typeof iz === "number") body.iz = iz;
    if (MprState.ww !== null) body.ww = MprState.ww;
    if (MprState.wl !== null) body.wl = MprState.wl;

    const resp = await fetch("/api/volume-mpr", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const d = await resp.json();
    if (d.error) { toast(`MPR 加载失败：${d.error}`); return; }

    MprState.shape = d.shape_zyx || [1, 1, 1];
    MprState.ix = d.voxel_xyz[0];
    MprState.iy = d.voxel_xyz[1];
    MprState.iz = d.voxel_xyz[2];

    const axImg = document.getElementById("mprAxImg");
    const coImg = document.getElementById("mprCoImg");
    const saImg = document.getElementById("mprSaImg");
    if (axImg) axImg.src = `data:image/png;base64,${d.axial_b64}`;
    if (coImg) coImg.src = `data:image/png;base64,${d.coronal_b64}`;
    if (saImg) saImg.src = `data:image/png;base64,${d.sagittal_b64}`;

    const setTxt = (id, txt) => { const e = document.getElementById(id); if (e) e.textContent = txt; };
    setTxt("mprAxLbl", `Z: ${MprState.iz} / ${MprState.shape[0] - 1}`);
    setTxt("mprCoLbl", `Y: ${MprState.iy} / ${MprState.shape[1] - 1}`);
    setTxt("mprSaLbl", `X: ${MprState.ix} / ${MprState.shape[2] - 1}`);
    setTxt("mprHuVal", `${d.hu_value} HU`);
    setTxt("mprVoxelVal", `(${MprState.ix}, ${MprState.iy}, ${MprState.iz})`);
    setTxt("mprPhysVal", `(${d.physical_mm[0]}, ${d.physical_mm[1]}, ${d.physical_mm[2]}) mm`);
    setTxt("mprCoordSys", d.coordinate_system || "LPS");
    const wwIn = document.getElementById("mprWwInput");
    const wlIn = document.getElementById("mprWlInput");
    if (wwIn && MprState.ww === null) wwIn.value = d.ww;
    if (wlIn && MprState.wl === null) wlIn.value = d.wl;
    _mprUpdateCrosshairsAndRoi();
    const sZ = document.getElementById("mprSliderZ");
    const sY = document.getElementById("mprSliderY");
    const sX = document.getElementById("mprSliderX");
    if (sZ) { sZ.max = Math.max(0, MprState.shape[0] - 1); sZ.value = MprState.iz; }
    if (sY) { sY.max = Math.max(0, MprState.shape[1] - 1); sY.value = MprState.iy; }
    if (sX) { sX.max = Math.max(0, MprState.shape[2] - 1); sX.value = MprState.ix; }
  } catch (err) {
    toast(`MPR 渲染异常：${err}`);
  } finally {
    MprState.loading = false;
  }
}

function stopMprPlayback() {
  MprState.playing = false;
  if (MprState.playTimer) {
    clearInterval(MprState.playTimer);
    MprState.playTimer = null;
  }
  const pb = document.getElementById("btnMprPlay");
  if (pb) pb.textContent = "▶ 动态播放";
}

function startMprPlayback() {
  stopMprPlayback();
  MprState.playing = true;
  const pb = document.getElementById("btnMprPlay");
  if (pb) pb.textContent = "⏸ 暂停播放";
  const fpsSel = document.getElementById("mprPlayFps");
  const fps = Math.max(1, Number((fpsSel && fpsSel.value) || 5));
  MprState.playTimer = setInterval(() => {
    if (!MprState.active || !MprState.playing) { stopMprPlayback(); return; }
    if (MprState.loading) return;
    const axisSel = document.getElementById("mprPlayAxis");
    const axis = (axisSel && axisSel.value) || "axial";
    const [nz, ny, nx] = MprState.shape;
    if (axis === "axial" && nz > 1) {
      refreshMprViews(MprState.ix, MprState.iy, (MprState.iz + 1) % nz);
    } else if (axis === "coronal" && ny > 1) {
      refreshMprViews(MprState.ix, (MprState.iy + 1) % ny, MprState.iz);
    } else if (axis === "sagittal" && nx > 1) {
      refreshMprViews((MprState.ix + 1) % nx, MprState.iy, MprState.iz);
    }
  }, Math.round(1000 / fps));
}

function toggleNativeMprMode(forceState) {
  MprState.active = typeof forceState === "boolean" ? forceState : !MprState.active;
  if (!MprState.active) stopMprPlayback();
  const grid = document.getElementById("vpMprGrid");
  const btn = document.getElementById("btnToggleMpr");
  if (grid) grid.style.display = MprState.active ? "grid" : "none";
  if (btn) btn.textContent = MprState.active ? "退出 MPR 三视图" : "原生 MPR 三视图";
  if (MprState.active) {
    const ev = (App.evidences && App.evidences[0]) ? App.evidences[0] : null;
    if (ev && ev.voxel_coordinate && ev.voxel_coordinate.length === 3) {
      refreshMprViews(Math.round(ev.voxel_coordinate[0]), Math.round(ev.voxel_coordinate[1]), Math.round(ev.voxel_coordinate[2]));
    } else {
      refreshMprViews();
    }
  }
}

const _btnToggleMpr = document.getElementById("btnToggleMpr");
if (_btnToggleMpr) _btnToggleMpr.onclick = () => toggleNativeMprMode();

function _bindMprPaneEvents(boxId, plane) {
  const box = document.getElementById(boxId);
  if (!box) return;
  box.addEventListener("click", (e) => {
    const rect = box.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const rx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const ry = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    const [nz, ny, nx] = MprState.shape;
    if (plane === "axial") {
      refreshMprViews(Math.round(rx * (nx - 1)), Math.round(ry * (ny - 1)), MprState.iz);
    } else if (plane === "coronal") {
      refreshMprViews(Math.round(rx * (nx - 1)), MprState.iy, Math.round(ry * (nz - 1)));
    } else {
      refreshMprViews(MprState.ix, Math.round(rx * (ny - 1)), Math.round(ry * (nz - 1)));
    }
  });
  box.addEventListener("wheel", (e) => {
    e.preventDefault();
    const delta = e.deltaY > 0 ? 1 : -1;
    const [nz, ny, nx] = MprState.shape;
    if (plane === "axial") {
      refreshMprViews(MprState.ix, MprState.iy, Math.max(0, Math.min(nz - 1, MprState.iz + delta)));
    } else if (plane === "coronal") {
      refreshMprViews(MprState.ix, Math.max(0, Math.min(ny - 1, MprState.iy + delta)), MprState.iz);
    } else {
      refreshMprViews(Math.max(0, Math.min(nx - 1, MprState.ix + delta)), MprState.iy, MprState.iz);
    }
  }, { passive: false });
}
_bindMprPaneEvents("mprAxBox", "axial");
_bindMprPaneEvents("mprCoBox", "coronal");
_bindMprPaneEvents("mprSaBox", "sagittal");

const _winBar = document.getElementById("mprWinBar");
if (_winBar) {
  _winBar.addEventListener("click", (e) => {
    const btn = e.target && e.target.dataset ? e.target : null;
    if (!btn || !btn.dataset.win) return;
    MprState.windowPreset = btn.dataset.win;
    MprState.ww = null;
    MprState.wl = null;
    refreshMprViews(MprState.ix, MprState.iy, MprState.iz);
  });
}
const _btnApplyWl = document.getElementById("btnMprApplyWl");
if (_btnApplyWl) {
  _btnApplyWl.onclick = () => {
    const wwIn = document.getElementById("mprWwInput");
    const wlIn = document.getElementById("mprWlInput");
    MprState.ww = wwIn ? Number(wwIn.value) : null;
    MprState.wl = wlIn ? Number(wlIn.value) : null;
    refreshMprViews(MprState.ix, MprState.iy, MprState.iz);
  };
}

const _btnMprPlay = document.getElementById("btnMprPlay");
if (_btnMprPlay) {
  _btnMprPlay.onclick = () => {
    if (MprState.playing) stopMprPlayback();
    else startMprPlayback();
  };
}
const _mprPlayFps = document.getElementById("mprPlayFps");
if (_mprPlayFps) {
  _mprPlayFps.addEventListener("change", () => { if (MprState.playing) startMprPlayback(); });
}
const _sZ = document.getElementById("mprSliderZ");
const _sY = document.getElementById("mprSliderY");
const _sX = document.getElementById("mprSliderX");
if (_sZ) _sZ.addEventListener("input", () => { stopMprPlayback(); refreshMprViews(MprState.ix, MprState.iy, Number(_sZ.value)); });
if (_sY) _sY.addEventListener("input", () => { stopMprPlayback(); refreshMprViews(MprState.ix, Number(_sY.value), MprState.iz); });
if (_sX) _sX.addEventListener("input", () => { stopMprPlayback(); refreshMprViews(Number(_sX.value), MprState.iy, MprState.iz); });
