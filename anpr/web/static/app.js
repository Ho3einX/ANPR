/* Mini ANPR dashboard – vanilla JS, no build step. */
"use strict";
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmtTs = (t) => (t ? new Date(t * 1000).toLocaleString() : "—");
const fmtTime = (t) => (t ? new Date(t * 1000).toLocaleTimeString() : "—");
const img = (p) => (p ? `/images/${p}` : "");

const state = { cameras: [], liveCam: null, recOffset: 0, recLimit: 25, recTotal: 0, editor: null, settings: {} };

async function api(path, opts = {}) {
  const o = { ...opts };
  if (o.json !== undefined) { o.body = JSON.stringify(o.json); o.headers = { "Content-Type": "application/json" }; delete o.json; }
  const r = await fetch(path, o);
  if (!r.ok) {
    let msg = r.statusText;
    try { const j = await r.json(); msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch (_) {}
    throw new Error(msg);
  }
  const ct = r.headers.get("content-type") || "";
  return ct.includes("json") ? r.json() : r;
}
function toast(msg, err = false) {
  const t = $("#toast"); t.textContent = msg; t.className = "toast" + (err ? " err" : "");
  clearTimeout(toast._t); toast._t = setTimeout(() => t.classList.add("hidden"), 4000);
}
async function guard(fn, okMsg) { try { const r = await fn(); if (okMsg) toast(okMsg); return r; } catch (e) { toast(e.message, true); } }

function plateHtml(plate, review) {
  if (!plate) return `<span class="plate none">unread</span>`;
  return `<span class="plate ${review ? "review" : ""}" title="${review ? "needs manual review" : "validated"}">${esc(plate)}</span>`;
}
function speedHtml(kmh, reliable, method) {
  if (method === "uncalibrated" || kmh === null || kmh === undefined) return `<span class="tag unrel" title="Camera not calibrated – no real-world speed">uncalibrated</span>`;
  return `${kmh.toFixed(1)} km/h ${reliable ? "" : '<span class="tag unrel" title="low confidence">low conf.</span>'}`;
}

/* ---------------- tabs ---------------- */
$$("#tabs button").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
function showTab(name) {
  $$("#tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  $$(".tab").forEach((t) => t.classList.toggle("active", t.id === "tab-" + name));
  location.hash = name;
  if (name === "records") loadRecords();
  if (name === "stats") loadStats();
  if (name === "settings") { loadCameras(); loadPairs(); loadBackups(); }
  if (name === "live") { loadInside(); }
}

/* ---------------- websocket ---------------- */
function connectWS() {
  const ws = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws");
  ws.onopen = () => $("#ws-dot").classList.add("on");
  ws.onclose = () => { $("#ws-dot").classList.remove("on"); setTimeout(connectWS, 2000); };
  ws.onmessage = (m) => {
    const msg = JSON.parse(m.data);
    if (msg.type === "hello") { (msg.recent || []).forEach(handleMsg); return; }
    handleMsg(msg);
  };
}
function handleMsg(msg) {
  if (msg.type === "event") addEventItem(msg);
  else if (msg.type === "speed") addSpeedItem(msg.speed);
  else if (msg.type === "detection") { loadInside(); if ($("#tab-stats").classList.contains("active")) loadStats(); }
  else if (msg.type === "camera_status") updateCamStatus(msg.camera);
}
function addEventItem(msg) {
  const ev = msg.event, ul = $("#feed-events");
  if (ul.firstElementChild && ul.firstElementChild.classList.contains("muted")) ul.innerHTML = "";
  const li = document.createElement("li");
  const plate = ev.plate || msg.plate_provisional;
  const review = ev.needs_review != null ? !!ev.needs_review : (msg.plate_needs_review != null ? msg.plate_needs_review : true);
  li.innerHTML = `${msg.vehicle_image ? `<img src="${img(msg.vehicle_image)}">` : ""}
    <div><span class="tag ${ev.type}">${ev.type}</span> ${plateHtml(plate, review)}
    <div class="t">${esc(msg.camera_name || "cam " + ev.camera_id)} · #${ev.track_id} ${esc(ev.category || "")} · ${fmtTime(ev.ts)}</div></div>`;
  ul.prepend(li); while (ul.children.length > 40) ul.lastChild.remove();
  loadInside();
}
function addSpeedItem(sp) {
  const ul = $("#feed-speeds");
  if (ul.firstElementChild && ul.firstElementChild.classList.contains("muted")) ul.innerHTML = "";
  const li = document.createElement("li");
  const over = sp.reliable && sp.speed_kmh > (state.settings.speed_limit_kmh || 1e9);
  li.innerHTML = `<div>${speedHtml(sp.speed_kmh, sp.reliable, sp.method)} ${over ? '<span class="tag exit">over limit</span>' : ""}
    <div class="t">${sp.plate ? esc(sp.plate) + " · " : ""}${esc(sp.method)} · conf ${(sp.confidence ?? 0).toFixed(2)} · ${fmtTime(sp.ts)}</div></div>`;
  ul.prepend(li); while (ul.children.length > 40) ul.lastChild.remove();
}

/* ---------------- cameras ---------------- */
async function loadCameras() {
  state.cameras = await api("/api/cameras");
  renderCamList(); fillCameraSelects();
}
function camState(c) {
  const s = c.status || {};
  if (s.processing) return ["running", "running"];
  return [s.state || "disconnected", s.state || ""];
}
function renderCamList() {
  const box = $("#cam-list");
  if (!state.cameras.length) { box.innerHTML = `<p class="muted">No cameras yet. Add a webcam, RTSP camera or upload an MP4.</p>`; return; }
  box.innerHTML = state.cameras.map((c) => {
    const [label, cls] = camState(c); const s = c.status || {};
    const prog = s.progress != null ? ` · ${(s.progress * 100).toFixed(0)}%` : "";
    return `<div class="cam" data-id="${c.id}">
      <div class="top"><b>${esc(c.name)}</b><span class="state ${cls}">${esc(label)}${prog}</span></div>
      <div class="src">${esc(c.source_type)}: ${esc(c.source)} · ${c.processing_fps || "default"} fps · skip ${c.frame_skip ?? "default"}
        · ${c.lines.length} line(s), ${c.zones.length} zone(s) · ${c.calibration && c.calibration.image_points ? "calibrated" : "not calibrated"}</div>
      ${s.error ? `<div class="small" style="color:var(--bad)">${esc(s.error)}</div>` : ""}
      <div class="btn-row">
        <button class="btn sm" data-act="connect">Connect</button>
        <button class="btn sm" data-act="start">Start</button>
        <button class="btn sm ghost" data-act="stop">Stop</button>
        <button class="btn sm ghost" data-act="disconnect">Disconnect</button>
        <button class="btn sm ghost" data-act="configure">Configure</button>
        <button class="btn sm ghost" data-act="watch">Watch</button>
        <button class="btn sm danger" data-act="delete">Delete</button>
      </div></div>`;
  }).join("");
}
$("#cam-list").addEventListener("click", async (e) => {
  const b = e.target.closest("button[data-act]"); if (!b) return;
  const id = +b.closest(".cam").dataset.id, act = b.dataset.act;
  if (act === "configure") return openEditor(id);
  if (act === "watch") { state.liveCam = id; showTab("live"); setLiveCam(id); return; }
  if (act === "delete") {
    if (!confirm("Delete this camera? Its records are kept.")) return;
    await guard(() => api(`/api/cameras/${id}`, { method: "DELETE" }), "Camera deleted");
    if (state.editor && state.editor.cam.id === id) state.editor = null;
  } else {
    b.disabled = true;
    await guard(() => api(`/api/cameras/${id}/${act}`, { method: "POST" }), `${act} ✓`);
    b.disabled = false;
    if (act === "start" || act === "connect") { state.liveCam = id; }
  }
  loadCameras();
});
function updateCamStatus(s) {
  const c = state.cameras.find((x) => x.id === s.id); if (c) { c.status = s; }
  if ($("#tab-settings").classList.contains("active")) renderCamList();
  if (state.liveCam === s.id) renderLiveStatus(s);
}
function fillCameraSelects() {
  const opts = state.cameras.map((c) => `<option value="${c.id}">${esc(c.name)}</option>`).join("");
  const live = $("#live-camera");
  live.innerHTML = opts || `<option value="">No cameras</option>`;
  if (state.liveCam && state.cameras.some((c) => c.id === state.liveCam)) live.value = state.liveCam;
  else if (state.cameras.length) {
    // prefer a camera that is analysing, then one that is connected
    const pick = state.cameras.find((c) => c.status && c.status.processing)
      || state.cameras.find((c) => c.status && c.status.state === "connected") || state.cameras[0];
    state.liveCam = pick.id; live.value = state.liveCam;
  }
  setLiveCam(state.liveCam, true);
  const rf = $("#rec-filters [name=camera_id]"), cur = rf.value;
  rf.innerHTML = `<option value="">All cameras</option>` + opts; rf.value = cur;
  $$("#pair-form select").forEach((s) => (s.innerHTML = opts));
}

/* add camera form */
$("#src-type").addEventListener("change", () => {
  const t = $("#src-type").value;
  $$("#add-cam .src").forEach((d) => d.classList.toggle("hidden", !d.classList.contains("src-" + t)));
  $("#add-cam .file-only").classList.toggle("hidden", t !== "file");
});
$("#detect-webcams").addEventListener("click", async (e) => {
  e.target.disabled = true; e.target.textContent = "Detecting…";
  const cams = await guard(() => api("/api/webcams"));
  e.target.disabled = false; e.target.textContent = "Detect webcams";
  if (!cams) return;
  const sel = $("#webcam-select");
  if (!cams.length) { toast("No webcam found on the server machine. You can still pick an index manually.", true); return; }
  sel.innerHTML = cams.map((c) => `<option value="${c.index}">Index ${c.index} (${c.width}×${c.height})</option>`).join("");
  toast(`${cams.length} webcam(s) found`);
});
$("#add-cam").addEventListener("submit", async (e) => {
  e.preventDefault();
  const f = new FormData(e.target), t = f.get("source_type");
  const source = { webcam: f.get("webcam_index"), rtsp: f.get("rtsp_url"), http: f.get("http_url"), file: f.get("file_path") }[t];
  const body = { name: f.get("name"), source_type: t, source: (source || "").trim(), loop: !!f.get("loop"), realtime: !!f.get("realtime") };
  if (f.get("processing_fps")) body.processing_fps = +f.get("processing_fps");
  if (f.get("frame_skip")) body.frame_skip = +f.get("frame_skip");
  const r = await guard(() => api("/api/cameras", { method: "POST", json: body }), "Camera added");
  if (r) { e.target.reset(); $("#src-type").dispatchEvent(new Event("change")); state.liveCam = r.id; loadCameras(); }
});
$("#upload-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const fd = new FormData(e.target);
  if (!fd.get("processing_fps")) fd.delete("processing_fps");
  fd.set("realtime", fd.get("realtime") ? "true" : "false");
  const bar = $("#upload-progress"), xhr = new XMLHttpRequest();
  bar.classList.remove("hidden");
  xhr.upload.onprogress = (ev) => { if (ev.lengthComputable) bar.firstElementChild.style.width = (100 * ev.loaded / ev.total) + "%"; };
  xhr.onload = () => {
    bar.classList.add("hidden"); bar.firstElementChild.style.width = "0";
    if (xhr.status >= 200 && xhr.status < 300) { const r = JSON.parse(xhr.responseText); toast("Video uploaded – press Start to analyse it"); e.target.reset(); state.liveCam = r.id; loadCameras(); openEditor(r.id); }
    else { let m = xhr.statusText; try { m = JSON.parse(xhr.responseText).detail; } catch (_) {} toast("Upload failed: " + m, true); }
  };
  xhr.onerror = () => { bar.classList.add("hidden"); toast("Upload failed", true); };
  xhr.open("POST", "/api/cameras/upload"); xhr.send(fd);
});

/* ---------------- live ---------------- */
$("#live-camera").addEventListener("change", (e) => setLiveCam(+e.target.value));
function setLiveCam(id, soft = false) {
  if (!id) { $("#live-video").removeAttribute("src"); $("#live-placeholder").classList.remove("hidden"); return; }
  const changed = state.liveCam !== id || !$("#live-video").getAttribute("src");
  state.liveCam = id; $("#live-camera").value = id;
  const c = state.cameras.find((x) => x.id === id);
  const running = c && c.status && c.status.state && c.status.state !== "disconnected";
  if (changed || !soft) {
    if (running) { $("#live-video").src = `/api/stream/${id}?t=${Date.now()}`; $("#live-placeholder").classList.add("hidden"); }
    else { $("#live-video").removeAttribute("src"); $("#live-placeholder").classList.remove("hidden"); $("#live-placeholder").innerHTML = "Camera is not connected. Press <b>Start</b>."; }
  }
  if (c) renderLiveStatus(c.status || {});
}
function renderLiveStatus(s) {
  const parts = [s.state || "disconnected"];
  if (s.processing) parts.push(`analysing ${s.processing_fps || 0}/${s.target_fps} fps`);
  if (s.input_fps) parts.push(`input ${s.input_fps} fps`);
  if (s.dropped_frames) parts.push(`dropped ${s.dropped_frames}`);
  if (s.stats) parts.push(`${s.stats.vehicles} vehicles · ${s.stats.plates_read} plates · ${s.stats.events} events`);
  if (s.error) parts.push("⚠ " + s.error);
  $("#live-status").textContent = parts.join(" · ");
  const p = $("#live-progress");
  if (s.progress != null) { p.classList.remove("hidden"); p.firstElementChild.style.width = (s.progress * 100) + "%"; } else p.classList.add("hidden");
  if (s.state && s.state !== "disconnected" && !$("#live-video").getAttribute("src")) {
    $("#live-video").src = `/api/stream/${state.liveCam}?t=${Date.now()}`; $("#live-placeholder").classList.add("hidden");
  }
}
$("#live-start").addEventListener("click", async () => {
  if (!state.liveCam) return toast("Add a camera first", true);
  const s = await guard(() => api(`/api/cameras/${state.liveCam}/start`, { method: "POST" }), "Started");
  if (s) { await loadCameras(); $("#live-video").src = `/api/stream/${state.liveCam}?t=${Date.now()}`; $("#live-placeholder").classList.add("hidden"); }
});
$("#live-stop").addEventListener("click", async () => {
  if (!state.liveCam) return;
  await guard(() => api(`/api/cameras/${state.liveCam}/stop`, { method: "POST" }), "Analysis stopped (stream stays connected)");
  loadCameras();
});
async function loadInside() {
  const rows = await api("/api/records/inside").catch(() => []);
  $("#inside-count").textContent = rows.length;
  $("#inside-list").innerHTML = rows.slice(0, 50).map((r) => `<li>${plateHtml(r.plate, r.needs_review)} <span class="t">${esc(r.category || "")} · since ${fmtTime(r.entry_ts)}</span></li>`).join("") || `<li class="muted">Nobody inside</li>`;
}
async function loadRecentFeeds() {
  const [evs, sps] = await Promise.all([api("/api/events/recent?limit=20").catch(() => []), api("/api/speeds/recent?limit=20").catch(() => [])]);
  if (evs.length) { $("#feed-events").innerHTML = ""; evs.reverse().forEach((ev) => addEventItem({ event: ev, camera_name: ev.camera_name, vehicle_image: ev.vehicle_image })); }
  if (sps.length) { $("#feed-speeds").innerHTML = ""; sps.reverse().forEach(addSpeedItem); }
}

/* ---------------- records ---------------- */
$("#rec-filters").addEventListener("submit", (e) => { e.preventDefault(); state.recOffset = 0; loadRecords(); });
$("#rec-reset").addEventListener("click", () => { $("#rec-filters").reset(); state.recOffset = 0; loadRecords(); });
$("#rec-prev").addEventListener("click", () => { state.recOffset = Math.max(0, state.recOffset - state.recLimit); loadRecords(); });
$("#rec-next").addEventListener("click", () => { if (state.recOffset + state.recLimit < state.recTotal) { state.recOffset += state.recLimit; loadRecords(); } });
async function loadRecords() {
  const f = new FormData($("#rec-filters")), q = new URLSearchParams();
  for (const k of ["plate", "camera_id", "date_from", "date_to", "status"]) if (f.get(k)) q.set(k, f.get(k));
  if (f.get("review")) q.set("review", "true");
  q.set("limit", state.recLimit); q.set("offset", state.recOffset);
  const r = await guard(() => api("/api/records?" + q)); if (!r) return;
  state.recTotal = r.total; state.recRows = r.items;
  $("#rec-body").innerHTML = r.items.map((x) => `<tr data-id="${x.id}">
    <td>${x.vehicle_image ? `<img src="${img(x.vehicle_image)}" data-zoom>` : "—"}</td>
    <td>${x.plate_image ? `<img src="${img(x.plate_image)}" data-zoom title="original">` : "—"}</td>
    <td>${plateHtml(x.plate, x.needs_review)}<div class="t small muted">${x.confidence != null ? "conf " + x.confidence.toFixed(2) : ""}</div></td>
    <td>${esc(x.category || "")}</td><td>${esc(x.camera_name || x.camera_id || x.exit_camera_id || "")}</td>
    <td>${esc(x.direction || "")}</td><td>${fmtTs(x.entry_ts)}</td><td>${fmtTs(x.exit_ts)}</td>
    <td>${x.speed_kmh != null ? speedHtml(x.speed_kmh, x.speed_reliable, "single") : '<span class="muted">—</span>'}</td>
    <td><button class="btn sm ghost" data-open>Details</button></td></tr>`).join("") || `<tr><td colspan="10" class="muted">No records match.</td></tr>`;
  const page = Math.floor(state.recOffset / state.recLimit) + 1, pages = Math.max(1, Math.ceil(r.total / state.recLimit));
  $("#rec-page").textContent = `Page ${page} / ${pages} · ${r.total} records`;
  $("#rec-prev").disabled = state.recOffset === 0; $("#rec-next").disabled = state.recOffset + state.recLimit >= r.total;
}
$("#rec-body").addEventListener("click", (e) => {
  const tr = e.target.closest("tr[data-id]"); if (!tr) return;
  if (e.target.matches("[data-zoom]") || e.target.matches("[data-open]")) openRecord(+tr.dataset.id);
});
function openRecord(id) {
  const x = state.recRows.find((r) => r.id === id); if (!x) return;
  const figs = [["Vehicle", x.vehicle_image], ["Plate (original)", x.plate_image], ["Plate (enhanced)", x.plate_image_enhanced]]
    .map(([c, p]) => `<figure>${p ? `<img src="${img(p)}">` : '<div class="muted">no image</div>'}<figcaption>${c}</figcaption></figure>`).join("");
  $("#modal-body").innerHTML = `<h3>Record #${x.id} ${plateHtml(x.plate, x.needs_review)}</h3>
    <div class="modal-imgs">${figs}</div>
    <p class="small muted">Track ${x.track_id ?? "—"} / exit track ${x.exit_track_id ?? "—"} · ${esc(x.category || "")} · direction ${esc(x.direction || "—")} · confidence ${x.confidence != null ? x.confidence.toFixed(2) : "—"}<br>
    Entry ${fmtTs(x.entry_ts)} · Exit ${fmtTs(x.exit_ts)} · Speed ${x.speed_kmh != null ? speedHtml(x.speed_kmh, x.speed_reliable, "single") : "—"}</p>
    <form id="rec-edit" class="inline"><label>Plate <input name="plate" value="${esc(x.plate || "")}" style="width:140px"></label>
      <button class="btn" type="submit">Save &amp; mark reviewed</button>
      <button class="btn ghost" type="button" id="rec-flag">${x.needs_review ? "Mark reviewed" : "Flag for review"}</button>
      ${x.entry_ts && !x.exit_ts ? '<button class="btn ghost" type="button" id="rec-exit">Mark as exited</button>' : ""}</form>`;
  $("#modal").classList.remove("hidden");
  $("#rec-edit").addEventListener("submit", async (e) => {
    e.preventDefault();
    const plate = new FormData(e.target).get("plate");
    if (await guard(() => api(`/api/records/${id}`, { method: "PATCH", json: { plate, needs_review: false } }), "Record updated")) { closeModal(); loadRecords(); }
  });
  $("#rec-flag").addEventListener("click", async () => {
    if (await guard(() => api(`/api/records/${id}`, { method: "PATCH", json: { needs_review: !x.needs_review } }), "Record updated")) { closeModal(); loadRecords(); }
  });
  const ex = $("#rec-exit");
  if (ex) ex.addEventListener("click", async () => {
    if (await guard(() => api(`/api/records/${id}`, { method: "PATCH", json: { mark_exited: true } }), "Marked as exited")) { closeModal(); loadRecords(); loadInside(); }
  });
}
function closeModal() { $("#modal").classList.add("hidden"); }
$("#modal-close").addEventListener("click", closeModal);
$("#modal").addEventListener("click", (e) => { if (e.target.id === "modal") closeModal(); });

/* ---------------- zone / calibration editor ---------------- */
const cv = $("#ed-canvas"), ctx = cv.getContext("2d");
async function openEditor(id) {
  const cam = state.cameras.find((c) => c.id === id) || (await api(`/api/cameras`)).find((c) => c.id === id);
  if (!cam) return;
  showTab("settings");
  state.editor = {
    cam, mode: null, lines: JSON.parse(JSON.stringify(cam.lines || [])), zones: JSON.parse(JSON.stringify(cam.zones || [])),
    pending: [], calib: cam.calibration && cam.calibration.image_points ? JSON.parse(JSON.stringify(cam.calibration)) : { image_points: [], world_points: [] },
    measure: [], img: null,
  };
  $("#editor-cam").textContent = "— " + cam.name;
  $("#editor").scrollIntoView({ behavior: "smooth" });
  await loadSnapshot(); renderEditorLists(); renderCalibTable();
}
async function loadSnapshot() {
  const ed = state.editor; if (!ed) return toast("Choose “Configure” on a camera first", true);
  $("#ed-placeholder").textContent = "Loading snapshot…"; $("#ed-placeholder").classList.remove("hidden");
  try {
    const r = await fetch(`/api/cameras/${ed.cam.id}/snapshot?t=${Date.now()}`);
    if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
    const blob = await r.blob(), im = new Image();
    im.onload = () => { ed.img = im; cv.width = im.naturalWidth; cv.height = im.naturalHeight; $("#ed-placeholder").classList.add("hidden"); draw(); };
    im.src = URL.createObjectURL(blob);
  } catch (e) { $("#ed-placeholder").textContent = "Snapshot unavailable: " + e.message; ed.img = null; cv.width = 960; cv.height = 540; draw(); }
}
$("#ed-snapshot").addEventListener("click", loadSnapshot);
$$(".tool").forEach((b) => b.addEventListener("click", () => {
  if (!state.editor) return toast("Choose “Configure” on a camera first", true);
  state.editor.mode = state.editor.mode === b.dataset.mode ? null : b.dataset.mode; state.editor.pending = [];
  if (b.dataset.mode === "calib" && state.editor.mode) state.editor.calib.image_points = [];
  if (b.dataset.mode === "measure") state.editor.measure = [];
  $$(".tool").forEach((t) => t.classList.toggle("active", t.dataset.mode === state.editor.mode));
  const hints = { line: "Click two points across the lane. The green arrow shows the ENTRY direction (toggle it in the list).",
    zone: "Click the corners of the zone, then press “Finish zone”. Moving into the zone = entry, out = exit.",
    calib: "Click 4 points on the road surface (e.g. corners of a lane segment), then enter their real positions in metres.",
    measure: "Click two points to measure their real distance with the current calibration." };
  $("#ed-hint").textContent = hints[state.editor.mode] || "Pick a tool, then click on the image.";
  renderCalibTable(); draw();
}));
cv.addEventListener("click", (e) => {
  const ed = state.editor; if (!ed || !ed.mode) return;
  const r = cv.getBoundingClientRect();
  const p = [+((e.clientX - r.left) / r.width).toFixed(4), +((e.clientY - r.top) / r.height).toFixed(4)];
  if (ed.mode === "line") {
    ed.pending.push(p);
    if (ed.pending.length === 2) { ed.lines.push({ id: "L" + (ed.lines.length + 1) + "_" + Date.now() % 10000, name: "Line " + (ed.lines.length + 1), p1: ed.pending[0], p2: ed.pending[1], entry_direction: "forward", mode: "both" }); ed.pending = []; renderEditorLists(); }
  } else if (ed.mode === "zone") ed.pending.push(p);
  else if (ed.mode === "calib") {
    if (ed.calib.image_points.length >= 4) ed.calib.image_points = [];
    ed.calib.image_points.push(p); renderCalibTable();
  } else if (ed.mode === "measure") {
    if (ed.measure.length >= 2) ed.measure = [];
    ed.measure.push(p); if (ed.measure.length === 2) doMeasure();
  }
  draw();
});
$("#ed-finish-zone").addEventListener("click", () => {
  const ed = state.editor; if (!ed || ed.mode !== "zone") return toast("Select “Draw zone” first", true);
  if (ed.pending.length < 3) return toast("A zone needs at least 3 points", true);
  ed.zones.push({ id: "Z" + (ed.zones.length + 1) + "_" + Date.now() % 10000, name: "Zone " + (ed.zones.length + 1), points: ed.pending }); ed.pending = [];
  renderEditorLists(); draw();
});
function renderEditorLists() {
  const ed = state.editor; if (!ed) return;
  $("#ed-lines").innerHTML = ed.lines.map((l, i) => `<li><input value="${esc(l.name)}" data-li="${i}" data-k="name" style="width:110px">
    <select data-li="${i}" data-k="entry_direction"><option value="forward" ${l.entry_direction === "forward" ? "selected" : ""}>entry = arrow side</option><option value="backward" ${l.entry_direction === "backward" ? "selected" : ""}>entry = opposite</option></select>
    <select data-li="${i}" data-k="mode"><option value="both" ${l.mode === "both" ? "selected" : ""}>entry+exit</option><option value="entry" ${l.mode === "entry" ? "selected" : ""}>entry only</option><option value="exit" ${l.mode === "exit" ? "selected" : ""}>exit only</option></select>
    <button class="btn sm danger" data-del-line="${i}">✕</button></li>`).join("") || `<li class="muted">none</li>`;
  $("#ed-zones").innerHTML = ed.zones.map((z, i) => `<li><input value="${esc(z.name)}" data-zi="${i}" style="width:140px"> <span class="muted small">${z.points.length} pts</span><button class="btn sm danger" data-del-zone="${i}">✕</button></li>`).join("") || `<li class="muted">none</li>`;
}
$("#ed-lines").addEventListener("change", (e) => {
  const t = e.target; if (t.dataset.li === undefined) return;
  state.editor.lines[+t.dataset.li][t.dataset.k] = t.value; draw();
});
$("#ed-zones").addEventListener("change", (e) => { if (e.target.dataset.zi !== undefined) state.editor.zones[+e.target.dataset.zi].name = e.target.value; draw(); });
$("#ed-lines").addEventListener("click", (e) => { const b = e.target.closest("[data-del-line]"); if (b) { state.editor.lines.splice(+b.dataset.delLine, 1); renderEditorLists(); draw(); } });
$("#ed-zones").addEventListener("click", (e) => { const b = e.target.closest("[data-del-zone]"); if (b) { state.editor.zones.splice(+b.dataset.delZone, 1); renderEditorLists(); draw(); } });
$("#ed-clear-zones").addEventListener("click", () => { if (!state.editor) return; state.editor.lines = []; state.editor.zones = []; state.editor.pending = []; renderEditorLists(); draw(); toast("Cleared – press Save to apply"); });
$("#ed-save-zones").addEventListener("click", async () => {
  const ed = state.editor; if (!ed) return toast("Choose “Configure” on a camera first", true);
  const r = await guard(() => api(`/api/cameras/${ed.cam.id}/zones`, { method: "PUT", json: { lines: ed.lines, zones: ed.zones } }), "Lines & zones saved");
  if (r) { ed.cam = r; loadCameras(); }
});
function renderCalibTable() {
  const ed = state.editor, c = ed ? ed.calib : { image_points: [], world_points: [] };
  let rows = "";
  for (let i = 0; i < 4; i++) {
    const ip = c.image_points[i], wp = (c.world_points || [])[i] || ["", ""];
    rows += `<tr><td>${i + 1}</td><td class="small">${ip ? ip.map((v) => v.toFixed(3)).join(", ") : "click…"}</td>
      <td><input type="number" step="0.01" data-wi="${i}" data-c="0" value="${wp[0]}"></td><td><input type="number" step="0.01" data-wi="${i}" data-c="1" value="${wp[1]}"></td></tr>`;
  }
  $("#calib-body").innerHTML = rows;
}
$("#calib-body").addEventListener("input", (e) => {
  const t = e.target; if (!state.editor || t.dataset.wi === undefined) return;
  const w = state.editor.calib.world_points = state.editor.calib.world_points || [];
  while (w.length < 4) w.push([0, 0]);
  w[+t.dataset.wi][+t.dataset.c] = parseFloat(t.value);
});
$("#rect-fill").addEventListener("click", () => {
  if (!state.editor) return toast("Choose “Configure” on a camera first", true);
  const W = +$("#rect-w").value, L = +$("#rect-l").value;
  // points in click order: 1 near-left, 2 near-right, 3 far-right, 4 far-left
  state.editor.calib.world_points = [[0, 0], [W, 0], [W, L], [0, L]];
  renderCalibTable(); toast("Filled for clicks in order: near-left, near-right, far-right, far-left");
});
function calibPayload() {
  const c = state.editor.calib;
  if (!c.image_points || c.image_points.length !== 4) throw new Error("Click exactly 4 calibration points");
  if (!c.world_points || c.world_points.length !== 4 || c.world_points.some((p) => p.some((v) => !isFinite(v)))) throw new Error("Enter X/Y metres for all 4 points");
  return { image_points: c.image_points, world_points: c.world_points };
}
$("#ed-save-calib").addEventListener("click", async () => {
  if (!state.editor) return toast("Choose “Configure” on a camera first", true);
  const r = await guard(async () => api(`/api/cameras/${state.editor.cam.id}/calibration`, { method: "PUT", json: calibPayload() }), "Calibration saved – speeds from this camera are now in km/h");
  if (r) { state.editor.cam = r; loadCameras(); }
});
$("#ed-clear-calib").addEventListener("click", async () => {
  if (!state.editor) return toast("Choose “Configure” on a camera first", true);
  const r = await guard(() => api(`/api/cameras/${state.editor.cam.id}/calibration`, { method: "DELETE" }), "Calibration cleared – speeds will be marked uncalibrated");
  if (r) { state.editor.calib = { image_points: [], world_points: [] }; state.editor.cam = r; renderCalibTable(); draw(); loadCameras(); }
});
async function doMeasure() {
  const ed = state.editor;
  try {
    const r = await api("/api/calibration/measure", { method: "POST", json: { calibration: calibPayload(), a: ed.measure[0], b: ed.measure[1] } });
    $("#measure-out").textContent = `Measured distance: ${r.distance_m} m (on the road plane)`;
  } catch (e) { $("#measure-out").textContent = "Measure needs a complete calibration: " + e.message; }
}
function draw() {
  const ed = state.editor, W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  if (ed && ed.img) ctx.drawImage(ed.img, 0, 0, W, H); else { ctx.fillStyle = "#000"; ctx.fillRect(0, 0, W, H); }
  if (!ed) return;
  const P = (p) => [p[0] * W, p[1] * H], lw = Math.max(2, W / 400);
  ctx.lineWidth = lw; ctx.font = `${Math.max(14, W / 70)}px sans-serif`;
  ed.zones.forEach((z) => { ctx.beginPath(); z.points.forEach((p, i) => (i ? ctx.lineTo(...P(p)) : ctx.moveTo(...P(p)))); ctx.closePath();
    ctx.fillStyle = "rgba(255,170,60,.18)"; ctx.fill(); ctx.strokeStyle = "#ffaa3c"; ctx.stroke(); ctx.fillStyle = "#ffaa3c"; ctx.fillText(z.name, ...P(z.points[0])); });
  ed.lines.forEach((l) => {
    const a = P(l.p1), b = P(l.p2); ctx.strokeStyle = "#3cdcff"; ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...b); ctx.stroke();
    const mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2; let nx = -(b[1] - a[1]), ny = b[0] - a[0]; const n = Math.hypot(nx, ny) || 1;
    const s = (l.entry_direction === "backward" ? -1 : 1) * W / 25; nx = nx / n * s; ny = ny / n * s;
    ctx.strokeStyle = "#3cff78"; ctx.beginPath(); ctx.moveTo(mx, my); ctx.lineTo(mx + nx, my + ny); ctx.stroke();
    ctx.beginPath(); ctx.arc(mx + nx, my + ny, lw * 2.5, 0, 7); ctx.fillStyle = "#3cff78"; ctx.fill();
    ctx.fillStyle = "#3cdcff"; ctx.fillText(l.name + " (entry →)", a[0], a[1] - 8);
  });
  if (ed.pending.length) { ctx.strokeStyle = "#fff"; ctx.beginPath(); ed.pending.forEach((p, i) => (i ? ctx.lineTo(...P(p)) : ctx.moveTo(...P(p)))); ctx.stroke();
    ed.pending.forEach((p) => { ctx.beginPath(); ctx.arc(...P(p), lw * 2, 0, 7); ctx.fillStyle = "#fff"; ctx.fill(); }); }
  const cp = ed.calib.image_points || [];
  if (cp.length) { ctx.strokeStyle = "#c878ff"; ctx.setLineDash([8, 6]); ctx.beginPath(); cp.forEach((p, i) => (i ? ctx.lineTo(...P(p)) : ctx.moveTo(...P(p)))); if (cp.length === 4) ctx.closePath(); ctx.stroke(); ctx.setLineDash([]);
    cp.forEach((p, i) => { ctx.beginPath(); ctx.arc(...P(p), lw * 3, 0, 7); ctx.fillStyle = "#c878ff"; ctx.fill(); ctx.fillStyle = "#fff"; ctx.fillText(String(i + 1), P(p)[0] + 8, P(p)[1] - 8); }); }
  if (ed.measure.length) { ctx.strokeStyle = "#ffe14d"; ctx.beginPath(); ed.measure.forEach((p, i) => (i ? ctx.lineTo(...P(p)) : ctx.moveTo(...P(p)))); ctx.stroke();
    ed.measure.forEach((p) => { ctx.beginPath(); ctx.arc(...P(p), lw * 2, 0, 7); ctx.fillStyle = "#ffe14d"; ctx.fill(); }); }
}

/* ---------------- pairs, limit, backups ---------------- */
async function loadPairs() {
  const pairs = await api("/api/camera-pairs").catch(() => []);
  const name = (id) => (state.cameras.find((c) => c.id === id) || {}).name || "cam " + id;
  $("#pair-list").innerHTML = pairs.map((p) => `<li>${esc(name(p.camera_a))} → ${esc(name(p.camera_b))} · ${p.distance_m} m <button class="btn sm danger" data-del-pair="${p.id}">✕</button></li>`).join("") || `<li class="muted">No sections configured</li>`;
}
$("#pair-form").addEventListener("submit", async (e) => {
  e.preventDefault(); const f = new FormData(e.target);
  const body = { camera_a: +f.get("camera_a"), camera_b: +f.get("camera_b"), distance_m: +f.get("distance_m"), max_travel_s: +f.get("max_travel_s") || 600 };
  if (await guard(() => api("/api/camera-pairs", { method: "POST", json: body }), "Section added")) loadPairs();
});
$("#pair-list").addEventListener("click", async (e) => { const b = e.target.closest("[data-del-pair]"); if (b && await guard(() => api(`/api/camera-pairs/${b.dataset.delPair}`, { method: "DELETE" }), "Section removed")) loadPairs(); });
async function loadSettings() {
  state.settings = await api("/api/settings").catch(() => ({}));
  $("#limit-form [name=speed_limit_kmh]").value = state.settings.speed_limit_kmh || "";
  const m = state.settings.models || {};
  $("#sys-info").textContent = `device: ${m.device || "?"} · plate detector: ${m.plate_detector || "loading…"} · OCR: ${m.ocr || "loading…"}`;
}
$("#limit-form").addEventListener("submit", async (e) => {
  e.preventDefault(); const v = +new FormData(e.target).get("speed_limit_kmh");
  if (await guard(() => api("/api/settings", { method: "PUT", json: { speed_limit_kmh: v } }), "Speed threshold saved")) loadSettings();
});
async function loadBackups() {
  const b = await api("/api/backups").catch(() => []);
  $("#backup-list").innerHTML = b.slice(0, 5).map((x) => `<li>${esc(x.name)} <span class="muted">${(x.size / 1024).toFixed(0)} KB</span></li>`).join("") || `<li class="muted">No backups yet</li>`;
}
$("#backup-now").addEventListener("click", async () => { if (await guard(() => api("/api/backup", { method: "POST" }), "Backup written")) loadBackups(); });

/* ---------------- statistics ---------------- */
$("#stats-refresh").addEventListener("click", loadStats);
$("#stats-date").addEventListener("change", loadStats);
async function loadStats() {
  const d = $("#stats-date").value; const s = await guard(() => api("/api/stats" + (d ? "?date=" + d : ""))); if (!s) return;
  $("#k-total").textContent = s.total_vehicles; $("#k-entries").textContent = s.entries; $("#k-exits").textContent = s.exits;
  $("#k-present").textContent = s.present;
  $("#k-avg").textContent = s.avg_speed_kmh != null ? s.avg_speed_kmh + " km/h" : "—";
  $("#k-avg-note").textContent = `${s.speed_measurements} calibrated measurement(s)` + (s.unreliable_speed_measurements ? ` · ${s.unreliable_speed_measurements} uncalibrated/low-confidence excluded` : "");
  $("#k-over").textContent = s.over_limit; $("#k-limit").textContent = `threshold ${s.speed_limit_kmh} km/h`;
  const mx = Math.max(1, ...s.hourly);
  $("#hour-bars").innerHTML = s.hourly.map((n, h) => `<div style="height:${(n / mx) * 100}%" title="${h}:00 – ${n}">${n ? `<b>${n}</b>` : ""}<span>${h % 3 === 0 ? h : ""}</span></div>`).join("");
  $("#by-cat").innerHTML = s.by_category.map((c) => `<li>${esc(c.category)} <b>${c.n}</b></li>`).join("") || `<li class="muted">No vehicles</li>`;
}

/* ---------------- boot ---------------- */
(async function boot() {
  const today = new Date(); const iso = new Date(today - today.getTimezoneOffset() * 60000).toISOString().slice(0, 10);
  $("#stats-date").value = iso;
  connectWS();
  await Promise.all([loadCameras().catch((e) => toast(e.message, true)), loadSettings()]);
  loadInside(); loadRecentFeeds();
  const tab = location.hash.replace("#", ""); if (["live", "records", "settings", "stats"].includes(tab)) showTab(tab);
  setInterval(() => { loadSettings(); if (!$("#tab-settings").classList.contains("active")) loadCameras().catch(() => {}); }, 15000);
  setInterval(() => { if ($("#tab-stats").classList.contains("active")) loadStats(); }, 10000);
})();
