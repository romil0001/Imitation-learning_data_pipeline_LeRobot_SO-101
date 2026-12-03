/**
 * LeRobot SO-101 Operator Console - Client Script (RUI / ReachUI HUD Theme)
 * Manages multi-camera feeds (2x D405 + 1x RGB), joint telemetry, hotkeys, and live logs.
 */

// DOM Elements
const stateEl = document.getElementById("state");
const timerEl = document.getElementById("timer");
const omenEl = document.getElementById("omen-pill");
const hwEl = document.getElementById("hw");
const logEl = document.getElementById("log");
const camsEl = document.getElementById("cams");
const camMeta = document.getElementById("cam-meta");
const toastEl = document.getElementById("toast");
const jointsEl = document.getElementById("joints");
const jointsMeta = document.getElementById("joints-meta");
const jointsPanel = document.querySelector(".panel.joints, #win-joints");
const liveWaveCanvas = document.getElementById("live-joint-waves");
const liveMain = document.getElementById("live-main");
const browseMain = document.getElementById("browse-main");
const livePills = document.getElementById("live-pills");
const datasetSelect = document.getElementById("dataset-select");
const tagFilterEl = document.getElementById("tag-filter");
const tagChipsEl = document.getElementById("tag-chips");
const episodeTbody = document.getElementById("episode-tbody");
const compareToggle = document.getElementById("compare-toggle");
const sharedScrub = document.getElementById("shared-scrub");
const compareMeta = document.getElementById("compare-meta");
const paneA = document.getElementById("pane-a");
const paneB = document.getElementById("pane-b");

let toastTimer = null;
let jointRows = null;
let streamKey = "";
let mode = "live";
let datasetsCache = [];
let datasetDetail = null;
let selectedIndex = null;
let compareA = null;
let compareB = null;
const panes = { a: null, b: null };

/** Rolling buffer for live joint waveforms (~10s at 10 Hz poll). */
const LIVE_WAVE_MAX = 100;
const liveWaveBuf = { names: [], state: [], action: [], lastTs: null };

/** EE trail (top-down approx FK), one point per fresh joint sample / step. */
const EE_TRAIL_MAX = 800;
const eeTrailBuf = { pts: [], lastTs: null, lastStep: null };
const eeTrailCanvas = document.getElementById("ee-trail");

// ---------------------- UTILITY FUNCTIONS ---------------------- //

/** Display an ImGui-styled HUD toast message */
function toast(msg, durationMs = 2800) {
  if (!toastEl) return;
  toastEl.textContent = msg;
  toastEl.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    toastEl.hidden = true;
  }, durationMs);
}

/** Format seconds into MM:SS.S */
function fmtTime(s) {
  const t = Math.max(0, Number(s) || 0);
  const m = Math.floor(t / 60);
  const r = t - m * 60;
  return `${String(m).padStart(2, "0")}:${r.toFixed(1).padStart(4, "0")}`;
}

/** Map session state string to CSS class */
function clsFor(state) {
  const x = (state || "IDLE").toLowerCase();
  if (x === "recording") return "recording";
  if (x === "eval") return "eval";
  if (x === "teleop") return "teleop";
  if (x === "disconnected") return "bad";
  return "idle";
}

/** Generate a key-value row for the hardware telemetry list */
function row(k, v, ok) {
  const li = document.createElement("li");
  const vk = ok === true ? "ok" : ok === false ? "bad" : "";
  li.innerHTML = `<span class="k">${k}</span><span class="v ${vk}">${v}</span>`;
  return li;
}

/** Normalize joint angles / servo positions (-180..180 or -100..100) to 0..100% */
function normPct(v) {
  const x = Number(v) || 0;
  // Standard normalize for +/- 180 deg joint span
  const pct = ((x + 180) / 360) * 100;
  return Math.max(0, Math.min(100, pct));
}

// ---------------------- JOINT TELEMETRY ---------------------- //

/** Ensure UI rows exist for all 6 DOF / gripper joints */
function ensureJointRows(names) {
  if (jointRows && jointRows.length === names.length) return;

  jointsEl.replaceChildren();
  jointRows = names.map((name) => {
    const rowEl = document.createElement("div");
    rowEl.className = "joint-row";
    rowEl.innerHTML = `
      <span class="name" title="${name}">${name}</span>
      <div class="joint-bars">
        <div class="bar-track" title="Measured Physical Joint State">
          <div class="bar-fill state"></div>
        </div>
        <div class="bar-track" title="Commanded Target Action">
          <div class="bar-fill action"></div>
        </div>
      </div>
      <span class="vals">—</span>`;
    jointsEl.appendChild(rowEl);

    return {
      name,
      stateFill: rowEl.querySelector(".bar-fill.state"),
      actionFill: rowEl.querySelector(".bar-fill.action"),
      vals: rowEl.querySelector(".vals"),
    };
  });
}

function pushLiveWaveSample(names, state, action, ts) {
  if (ts != null && ts === liveWaveBuf.lastTs) return;
  liveWaveBuf.lastTs = ts;
  liveWaveBuf.names = names;
  liveWaveBuf.state.push(state.slice());
  liveWaveBuf.action.push(action.slice());
  while (liveWaveBuf.state.length > LIVE_WAVE_MAX) {
    liveWaveBuf.state.shift();
    liveWaveBuf.action.shift();
  }
}

function clearLiveWaveBuffer() {
  liveWaveBuf.names = [];
  liveWaveBuf.state = [];
  liveWaveBuf.action = [];
  liveWaveBuf.lastTs = null;
}

/** Draw scrolling live joint waveforms (state blue, action gold). */
function drawLiveJointWaves() {
  const canvas = liveWaveCanvas;
  if (!canvas) return;
  const parent = canvas.parentElement;
  const cssW = Math.max(120, Math.floor(parent?.clientWidth || canvas.clientWidth || 320));
  const cssH = Math.max(120, Math.floor(canvas.clientHeight || 240));
  if (canvas.width !== cssW || canvas.height !== cssH) {
    canvas.width = cssW;
    canvas.height = cssH;
  }
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#0a0c0f";
  ctx.fillRect(0, 0, w, h);

  const names = liveWaveBuf.names;
  const nJ = names.length || (liveWaveBuf.state[0] || []).length;
  if (!nJ || !liveWaveBuf.state.length) {
    ctx.fillStyle = "#8b93a2";
    ctx.font = "12px ui-monospace, Menlo, monospace";
    ctx.fillText("Waiting for joint stream (record / teleop / eval)…", 12, h / 2);
    return;
  }

  const rows = Math.max(1, nJ);
  const rowH = h / rows;
  let ymin = Infinity;
  let ymax = -Infinity;
  liveWaveBuf.state.forEach((s, i) => {
    const a = liveWaveBuf.action[i] || [];
    for (let j = 0; j < nJ; j += 1) {
      ymin = Math.min(ymin, s[j], a[j] ?? s[j]);
      ymax = Math.max(ymax, s[j], a[j] ?? s[j]);
    }
  });
  if (!(ymax > ymin)) {
    ymin -= 1;
    ymax += 1;
  }
  const pad = (ymax - ymin) * 0.08 || 1;
  ymin -= pad;
  ymax += pad;

  const n = liveWaveBuf.state.length;
  const xAt = (i) => (i / Math.max(1, n - 1)) * (w - 8) + 4;
  const yAt = (row, v) => row * rowH + 4 + (1 - (v - ymin) / (ymax - ymin)) * (rowH - 8);

  for (let j = 0; j < nJ; j += 1) {
    ctx.strokeStyle = "#1d232c";
    ctx.beginPath();
    ctx.moveTo(0, (j + 1) * rowH);
    ctx.lineTo(w, (j + 1) * rowH);
    ctx.stroke();

    ctx.fillStyle = "#8b93a2";
    ctx.font = "10px ui-monospace, Menlo, monospace";
    ctx.fillText(names[j] || `j${j}`, 6, j * rowH + 12);

    ctx.strokeStyle = "#7aa2ff";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    liveWaveBuf.state.forEach((s, i) => {
      const x = xAt(i);
      const y = yAt(j, s[j]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    ctx.strokeStyle = "#e0b45c";
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    liveWaveBuf.action.forEach((a, i) => {
      const x = xAt(i);
      const y = yAt(j, a[j]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    const lastS = liveWaveBuf.state[n - 1];
    const lastA = liveWaveBuf.action[n - 1] || lastS;
    if (lastS) {
      ctx.fillStyle = "#c8ced8";
      ctx.textAlign = "right";
      ctx.fillText(
        `${Number(lastS[j]).toFixed(1)}° / ${Number(lastA[j]).toFixed(1)}°`,
        w - 6,
        j * rowH + 12
      );
      ctx.textAlign = "left";
    }
  }
}

/** Fetch and render real-time joint positions and commanded actions */
async function refreshJoints() {
  if (mode !== "live") return;
  try {
    const r = await fetch("/api/joints");
    if (!r.ok) return;
    const j = await r.json();
    const names = j.names || [];

    if (!names.length) {
      if (jointsMeta) jointsMeta.textContent = "STANDBY";
      if (jointsPanel) jointsPanel.classList.add("stale");
      drawLiveJointWaves();
      drawEeTrail();
      return;
    }

    ensureJointRows(names);
    const state = j.state || [];
    const action = j.action || [];

    jointRows.forEach((item, i) => {
      const s = state[i] != null ? state[i] : 0;
      const a = action[i] != null ? action[i] : s;

      item.stateFill.style.width = `${normPct(s)}%`;
      item.actionFill.style.width = `${normPct(a)}%`;
      item.vals.textContent = `${Number(s).toFixed(1)}° / ${Number(a).toFixed(1)}°`;
    });

    if (j.fresh) {
      pushLiveWaveSample(names, state, action, j.ts);
      pushEeTrailPoint(j.ee, j.ts, j.step);
    }
    drawLiveJointWaves();
    drawEeTrail();

    const skillEl = document.getElementById("skill-gate");
    if (skillEl) {
      const skill = j.skill;
      if (skill && skill.probs) {
        const bits = Object.entries(skill.probs)
          .map(([k, v]) => `${k} ${Math.round(100 * Number(v))}%`)
          .join("  ");
        skillEl.textContent = `skill ${skill.phase || "?"}  ${bits}`;
      } else if (!j.fresh) {
        skillEl.textContent = "skill gate —";
      }
    }

    if (jointsMeta) {
      if (j.fresh) {
        jointsMeta.textContent = "LIVE (waves)";
        jointsMeta.className = "muted ok";
        if (jointsPanel) jointsPanel.classList.remove("stale");
      } else {
        jointsMeta.textContent = j.age_s != null ? `STALE (${j.age_s}s)` : "STALE";
        jointsMeta.className = "muted bad";
        if (jointsPanel) jointsPanel.classList.add("stale");
      }
    }
  } catch {
    if (jointsMeta) jointsMeta.textContent = "OFFLINE";
  }
}

// ---------------------- CAMERA STREAMS ---------------------- //

/** Dynamically render MJPEG feeds from /api/status stream catalog (camera.env). */
function renderStreams(streams) {
  if (!camsEl) return;
  const key = (streams || []).map((s) => `${s.id}:${s.live}`).join("|");
  if (key === streamKey) return;
  streamKey = key;

  camsEl.replaceChildren();

  if (!streams || streams.length === 0) {
    const empty = document.createElement("div");
    empty.className = "cam-slot waiting";
    empty.innerHTML = `
      <span class="cam-hud-tag">OFFLINE</span>
      <div class="stage empty-hint">No streams yet — check config/camera.env and the Omen publisher</div>`;
    camsEl.appendChild(empty);
    return;
  }

  streams.forEach((s) => {
    const slot = document.createElement("div");
    slot.className = `cam-slot ${s.kind || "rgb"} ${s.live ? "live" : "waiting"}`;
    slot.dataset.stream = s.id;

    const kind =
      s.kind === "depth" || String(s.id).includes("depth")
        ? "Z16"
        : String(s.id).includes("d405") || s.id === "wrist" || s.id === "base"
          ? "D405"
          : "RGB";
    const status = s.live ? "LIVE" : "OFFLINE";
    const label = s.label || s.id;

    slot.innerHTML = `
      <span class="cam-hud-tag">${status} · ${kind} · ${label}</span>
      <div class="stage">
        <img
          src="${s.url}?t=${Date.now()}"
          alt="${label}"
          loading="eager"
          onerror="this.style.opacity='0.35'"
          onload="this.style.opacity='1'"
        />
      </div>`;

    camsEl.appendChild(slot);
  });
}

// ---------------------- STATUS & HARDWARE REFRESH ---------------------- //

async function refresh() {
  if (mode !== "live") return;
  try {
    const r = await fetch("/api/status");
    if (!r.ok) throw new Error("API Offline");
    const s = await r.json();

    // 1. Session State & Timer
    const st = s.state || "IDLE";
    if (stateEl) {
      stateEl.textContent = st;
      stateEl.className = `pill status-pill ${clsFor(st)}`;
    }
    if (timerEl) timerEl.textContent = fmtTime(s.elapsed_s);

    // 2. Camera Feeds
    const cam = s.camera || {};
    const streams = s.streams || [];
    renderStreams(streams);

    if (camMeta) {
      const nLive = (cam.live_ids || []).length;
      camMeta.textContent = `${cam.backend.toUpperCase()} · ${nLive}/${streams.length || 0} LIVE · ${cam.fps ?? 0} FPS`;
    }

    // 3. Controller / Bridge Pill — include Ethernet vs Wi-Fi link mode
    const linkMode = String(cam.link_mode || "unknown").toLowerCase();
    const linkLabel =
      linkMode === "ethernet"
        ? "ETHERNET"
        : linkMode === "wifi"
          ? "WIFI"
          : linkMode === "local"
            ? "LOCAL"
            : linkMode === "lan"
              ? "LAN"
              : "LINK";
    if (omenEl) {
      if (cam.reachable) {
        omenEl.textContent = `${linkLabel} · ONLINE`;
        omenEl.className = "pill status-pill ok";
      } else {
        omenEl.textContent = `${linkLabel} · DISCONNECTED`;
        omenEl.className = "pill status-pill bad";
      }
      omenEl.title = cam.host
        ? `ZMQ ${cam.host}:${cam.port || 5555} (${linkMode})`
        : linkMode;
    }

    // 4. Detailed Telemetry Rows
    const arms = s.arms || {};
    const ageStr = cam.last_frame_age_s != null ? `${cam.last_frame_age_s}s` : "—";
    const depthActive = (cam.depth_live || []).length > 0;
    const linkDetail = cam.host
      ? `${linkLabel} → ${cam.host}:${cam.port || 5555}`
      : linkLabel;

    const rows = [
      row("Live Link", linkDetail, cam.reachable || linkMode === "local"),
      row("Camera Engine", `${cam.backend.toUpperCase()} (Port ${cam.port || 8080})`, cam.reachable),
      row("Active Feeds", `${(cam.live_ids || []).length} / ${streams.length || 0} online`, (cam.live_ids || []).length > 0),
      row("Frame Latency", ageStr, cam.last_frame_age_s != null && cam.last_frame_age_s < 2.0),
      row("Capture FPS", `${cam.fps ?? "—"} FPS`, (cam.fps || 0) > 5),
      row("D405 Depth", depthActive ? "ACTIVE (Stereo Z16)" : "STANDBY / RAW RGB", depthActive),
      row(
        "SO-101 Follower",
        arms.follower_ok ? arms.follower_port : (arms.follower_port || "NOT FOUND"),
        !!arms.follower_ok
      ),
      row(
        "Leader Arm",
        arms.leader_ok ? arms.leader_port : (arms.leader_port || "STANDBY"),
        !!arms.leader_ok
      ),
      row("Active Routine", s.last_banner || "Idle Standby"),
    ];

    if (hwEl) hwEl.replaceChildren(...rows);
  } catch {
    if (omenEl) {
      omenEl.textContent = "SERVER DOWN";
      omenEl.className = "pill status-pill bad";
    }
  }
}

// ---------------------- LIVE LOG STREAM (SSE) ---------------------- //

function bindLogs() {
  if (!logEl) return;
  const src = new EventSource("/api/log/stream");

  src.onmessage = (ev) => {
    try {
      const payload = JSON.parse(ev.data);
      if (payload.reset) {
        logEl.textContent = payload.chunk || "";
      } else {
        logEl.textContent += payload.chunk || "";
        // Limit log buffer to prevent browser slowdown
        if (logEl.textContent.length > 150000) {
          logEl.textContent = logEl.textContent.slice(-100000);
        }
      }
      logEl.scrollTop = logEl.scrollHeight;
    } catch {
      // Ignore parse glitches
    }
  };

  src.onerror = () => {
    // EventSource automatically retries connection
  };
}

// ---------------------- HOTKEYS & CONTROLS ---------------------- //

const OP_KEYS = new Set(["a", "b", "c", "n", "r", "q", "y", "p", "s", "f", "e", " "]);

const OP_KEY_LABELS = {
  " ": "SPACE (start episode)",
  a: "A (invalid)",
  b: "B (failure)",
  c: "C (success)",
};

async function sendOpKey(raw) {
  const key = normalizeTermCommand(raw);
  if (!key) {
    toast(`Unknown command: ${raw}`);
    return;
  }

  if (key === " ") {
    clearEeTrail();
  }

  try {
    const r = await fetch("/api/key", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ key }),
    });
    const j = await r.json().catch(() => ({}));

    if (!r.ok) {
      toast(j.detail || `Key [${String(raw).toUpperCase()}] rejected`);
      return false;
    }

    const label = j.label || OP_KEY_LABELS[key] || key.toUpperCase();
    const meta = document.getElementById("term-meta");
    if (meta) {
      meta.textContent = j.listening
        ? `sent ${label} · listening (${j.state || "RUN"})`
        : `queued ${label} · start eval/record first`;
    }
    if (j.listening) {
      toast(`Sent: ${label}`);
    } else if (key === " ") {
      toast("Space queued — Start eval, wait for ready prompt, then Space");
    } else {
      toast(`Queued: ${label} (no eval/record listening yet)`);
    }
    return true;
  } catch {
    toast("Network error sending key command");
    return false;
  }
}

const TERM_DEFAULT_BUTTONS = [
  { label: "Space · Start", send: "space", tone: "" },
  { label: "C · Success", send: "c", tone: "ok" },
  { label: "B · Fail", send: "b", tone: "warn" },
  { label: "A · Invalid", send: "a", tone: "bad" },
];

const TERM_STORE_KEY = "so101.term.quickButtons.v1";

function normalizeTermCommand(raw) {
  const s = String(raw ?? "").trim().toLowerCase();
  if (!s) return null;
  const aliases = {
    " ": " ",
    space: " ",
    start: " ",
    success: "c",
    fail: "b",
    failure: "b",
    invalid: "a",
    abort: "a",
    quit: "a",
    save: "c",
    redo: "b",
  };
  if (aliases[s] != null) return aliases[s];
  if (s.length === 1 && OP_KEYS.has(s)) return s;
  // allow "key c" / "send a"
  const m = s.match(/^(?:key|send)\s+(.+)$/);
  if (m) return normalizeTermCommand(m[1]);
  return null;
}

function loadTermButtons() {
  try {
    const raw = localStorage.getItem(TERM_STORE_KEY);
    if (!raw) return TERM_DEFAULT_BUTTONS.slice();
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed) || !parsed.length) return TERM_DEFAULT_BUTTONS.slice();
    return parsed
      .map((b) => ({
        label: String(b.label || b.send || "?").slice(0, 32),
        send: String(b.send || "").trim().toLowerCase(),
        tone: String(b.tone || ""),
      }))
      .filter((b) => normalizeTermCommand(b.send));
  } catch {
    return TERM_DEFAULT_BUTTONS.slice();
  }
}

function saveTermButtons(buttons) {
  localStorage.setItem(TERM_STORE_KEY, JSON.stringify(buttons));
}

function renderTermQuickButtons() {
  const root = document.getElementById("term-quick");
  if (!root) return;
  const buttons = loadTermButtons();
  root.innerHTML = "";
  for (const b of buttons) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `status-btn op-key ${b.tone || ""}`.trim();
    btn.textContent = b.label;
    btn.title = `Send ${b.send}`;
    btn.addEventListener("click", () => {
      sendOpKey(b.send).catch(() => {});
    });
    root.appendChild(btn);
  }
}

function termButtonsToText(buttons) {
  return buttons.map((b) => `${b.label} | ${b.send}${b.tone ? ` | ${b.tone}` : ""}`).join("\n");
}

function termTextToButtons(text) {
  const out = [];
  for (const line of String(text || "").split("\n")) {
    const t = line.trim();
    if (!t || t.startsWith("#")) continue;
    const parts = t.split("|").map((p) => p.trim());
    if (parts.length < 2) continue;
    const send = parts[1].toLowerCase();
    if (!normalizeTermCommand(send)) continue;
    out.push({
      label: parts[0].slice(0, 32),
      send,
      tone: parts[2] || "",
    });
  }
  return out.length ? out : TERM_DEFAULT_BUTTONS.slice();
}

function bindOperatorTerminal() {
  renderTermQuickButtons();
  const form = document.getElementById("term-form");
  const input = document.getElementById("term-input");
  const modal = document.getElementById("term-customize-modal");
  const area = document.getElementById("term-customize-text");
  form?.addEventListener("submit", (e) => {
    e.preventDefault();
    const v = (input?.value || "").trim();
    if (!v) return;
    sendOpKey(v).then((ok) => {
      if (ok !== false && input) input.value = "";
    });
  });
  document.getElementById("term-customize-btn")?.addEventListener("click", () => {
    if (!modal || !area) return;
    area.value = termButtonsToText(loadTermButtons());
    modal.hidden = false;
  });
  document.getElementById("term-customize-cancel")?.addEventListener("click", () => {
    if (modal) modal.hidden = true;
  });
  document.getElementById("term-customize-reset")?.addEventListener("click", () => {
    if (area) area.value = termButtonsToText(TERM_DEFAULT_BUTTONS);
  });
  document.getElementById("term-customize-save")?.addEventListener("click", () => {
    const buttons = termTextToButtons(area?.value || "");
    saveTermButtons(buttons);
    renderTermQuickButtons();
    if (modal) modal.hidden = true;
    toast("Terminal buttons saved");
  });
}

function handleDashboardKey(raw) {
  if (mode !== "live") return;
  const k = raw === " " ? " " : String(raw).toLowerCase();

  // Highlight matching keyboard button visually
  const kbdEl = document.querySelector(`kbd[data-key="${k === ' ' ? 'space' : k}"]`);
  if (kbdEl) {
    kbdEl.style.transform = "scale(0.94)";
    setTimeout(() => { kbdEl.style.transform = ""; }, 120);
  }

  if (k === "d") {
    Promise.all([refresh(), refreshJoints()])
      .then(() => toast("Telemetry Refreshed [D]"))
      .catch(() => toast("Refresh Failed"));
    return;
  }

  if (OP_KEYS.has(k)) {
    sendOpKey(k);
  }
}

function clearEeTrail() {
  eeTrailBuf.pts = [];
  eeTrailBuf.lastTs = null;
  eeTrailBuf.lastStep = null;
  drawEeTrail();
}

function pushEeTrailPoint(ee, ts, step) {
  if (!ee || ee.x_mm == null || ee.y_mm == null) return;
  if (ts != null && ts === eeTrailBuf.lastTs) return;
  if (step != null && step === eeTrailBuf.lastStep && ts === eeTrailBuf.lastTs) return;
  eeTrailBuf.lastTs = ts;
  if (step != null) eeTrailBuf.lastStep = step;
  eeTrailBuf.pts.push({
    x: Number(ee.x_mm),
    y: Number(ee.y_mm),
    z: ee.z_mm != null ? Number(ee.z_mm) : null,
    step: step != null ? Number(step) : eeTrailBuf.pts.length,
  });
  while (eeTrailBuf.pts.length > EE_TRAIL_MAX) eeTrailBuf.pts.shift();
}

function drawEeTrail() {
  const canvas = eeTrailCanvas;
  if (!canvas) return;
  const parent = canvas.parentElement;
  const cssW = Math.max(120, Math.floor(parent?.clientWidth || canvas.clientWidth || 320));
  const cssH = Math.max(100, Math.floor(canvas.clientHeight || 160));
  if (canvas.width !== cssW || canvas.height !== cssH) {
    canvas.width = cssW;
    canvas.height = cssH;
  }
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#0a0c0f";
  ctx.fillRect(0, 0, w, h);

  const pts = eeTrailBuf.pts;
  ctx.fillStyle = "#6e7681";
  ctx.font = "10px ui-monospace, Menlo, monospace";
  ctx.fillText("top-down EE (mm)", 8, 14);
  if (pts.length < 1) {
    ctx.fillText("waiting for motion…", 8, h / 2);
    return;
  }

  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const p of pts) {
    minX = Math.min(minX, p.x);
    maxX = Math.max(maxX, p.x);
    minY = Math.min(minY, p.y);
    maxY = Math.max(maxY, p.y);
  }
  const pad = 20;
  const spanX = Math.max(40, maxX - minX);
  const spanY = Math.max(40, maxY - minY);
  const scale = Math.min((w - 2 * pad) / spanX, (h - 2 * pad) / spanY);
  const midX = (minX + maxX) / 2;
  const midY = (minY + maxY) / 2;
  const toPx = (p) => ({
    x: w / 2 + (p.x - midX) * scale,
    y: h / 2 - (p.y - midY) * scale,
  });

  ctx.strokeStyle = "#30363d";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad, h / 2);
  ctx.lineTo(w - pad, h / 2);
  ctx.moveTo(w / 2, pad);
  ctx.lineTo(w / 2, h - pad);
  ctx.stroke();

  ctx.lineWidth = 2;
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  for (let i = 1; i < pts.length; i++) {
    const a = toPx(pts[i - 1]);
    const b = toPx(pts[i]);
    const t = i / Math.max(1, pts.length - 1);
    ctx.strokeStyle = `rgba(88, 166, 255, ${0.25 + 0.75 * t})`;
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.stroke();
  }

  const last = toPx(pts[pts.length - 1]);
  ctx.fillStyle = "#3fb950";
  ctx.beginPath();
  ctx.arc(last.x, last.y, 4, 0, Math.PI * 2);
  ctx.fill();
  const tip = pts[pts.length - 1];
  ctx.fillStyle = "#c8ced8";
  ctx.fillText(
    `step ${tip.step}  x=${tip.x.toFixed(0)} y=${tip.y.toFixed(0)}`,
    8,
    h - 8
  );
}

function setMode(next) {
  mode = next;
  document.querySelectorAll(".mode-tab").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.mode === next);
  });
  if (liveMain) liveMain.hidden = next !== "live";
  if (browseMain) browseMain.hidden = next !== "browse";
  if (livePills) livePills.hidden = next !== "live";
  if (next === "browse") {
    loadDatasets().catch((e) => toast(String(e.message || e)));
  }
}

function filterTokens() {
  return (tagFilterEl.value || "")
    .split(/\s+/)
    .map((t) => t.trim().toLowerCase())
    .filter(Boolean);
}

function episodeMatches(ep, tokens) {
  if (!tokens.length) return true;
  const tags = (ep.tags || []).map((t) => String(t).toLowerCase());
  return tokens.every((tok) => tags.some((t) => t.includes(tok)));
}

function allTags(episodes) {
  const set = new Set();
  (episodes || []).forEach((ep) => (ep.tags || []).forEach((t) => set.add(t)));
  return [...set].sort();
}

function renderTagChips(episodes) {
  tagChipsEl.replaceChildren();
  allTags(episodes).forEach((tag) => {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "tag-chip";
    chip.textContent = tag;
    chip.addEventListener("click", () => {
      const cur = tagFilterEl.value.trim();
      tagFilterEl.value = cur ? `${cur} ${tag}` : tag;
      renderEpisodeTable();
    });
    tagChipsEl.appendChild(chip);
  });
}

function renderEpisodeTable() {
  if (!datasetDetail) {
    episodeTbody.replaceChildren();
    return;
  }
  const tokens = filterTokens();
  const rows = (datasetDetail.episodes || []).filter((ep) => episodeMatches(ep, tokens));
  episodeTbody.replaceChildren();
  rows.forEach((ep) => {
    const tr = document.createElement("tr");
    const active = selectedIndex === ep.index || compareA === ep.index || compareB === ep.index;
    if (active) tr.classList.add("selected");
    const mark =
      compareA === ep.index ? "A" : compareB === ep.index ? "B" : selectedIndex === ep.index ? "•" : "";
    tr.innerHTML = `
      <td class="mark-cell">${mark}</td>
      <td>${String(ep.index).padStart(6, "0")}</td>
      <td>${ep.num_frames}</td>
      <td>${Number(ep.duration_s).toFixed(1)}s</td>
      <td>${ep.source}${ep.intervention ? " *" : ""}</td>
      <td class="tags-cell">${(ep.tags || []).map((t) => `<span class="tag">${t}</span>`).join(" ")}</td>`;
    tr.addEventListener("click", () => onEpisodeClick(ep.index));
    episodeTbody.appendChild(tr);
  });
}

function updateCompareMeta() {
  if (!compareToggle.checked) {
    compareMeta.textContent = "Single episode view";
    return;
  }
  compareMeta.textContent = `A=${compareA == null ? "—" : String(compareA).padStart(6, "0")}  B=${compareB == null ? "—" : String(compareB).padStart(6, "0")}`;
}

async function onEpisodeClick(index) {
  if (compareToggle.checked) {
    if (compareA == null || (compareA != null && compareB != null)) {
      compareA = index;
      compareB = null;
    } else if (compareB == null && index !== compareA) {
      compareB = index;
    } else if (index === compareA) {
      compareA = compareB;
      compareB = null;
    }
    selectedIndex = compareA;
    updateCompareMeta();
    renderEpisodeTable();
    await loadComparePanes();
    return;
  }
  selectedIndex = index;
  compareA = index;
  compareB = null;
  updateCompareMeta();
  renderEpisodeTable();
  await loadPane("a", index);
  paneB.hidden = true;
  panes.b = null;
  paneB.replaceChildren();
}

async function loadDatasets() {
  const r = await fetch("/api/datasets");
  const j = await r.json();
  datasetsCache = j.datasets || [];
  const prev = datasetSelect.value;
  datasetSelect.replaceChildren();
  if (!datasetsCache.length) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "(no datasets found)";
    datasetSelect.appendChild(opt);
    datasetDetail = null;
    renderEpisodeTable();
    paneA.innerHTML = `<div class="empty-browse">No datasets under data/datasets/</div>`;
    return;
  }
  datasetsCache.forEach((ds) => {
    const opt = document.createElement("option");
    opt.value = ds.path_name || ds.name;
    opt.textContent = `${ds.path_name || ds.name} · ${ds.episode_count} eps · ${ds.task || ""}`;
    datasetSelect.appendChild(opt);
  });
  if (prev && [...datasetSelect.options].some((o) => o.value === prev)) {
    datasetSelect.value = prev;
  }
  await loadDataset(datasetSelect.value);
}

async function loadDataset(name) {
  if (!name) return;
  const r = await fetch(`/api/datasets/${encodeURIComponent(name)}`);
  if (!r.ok) {
    const err = await r.json().catch(() => ({}));
    throw new Error(err.detail || `Failed to load ${name}`);
  }
  datasetDetail = await r.json();
  selectedIndex = null;
  compareA = null;
  compareB = null;
  panes.a = null;
  panes.b = null;
  paneA.replaceChildren();
  paneB.replaceChildren();
  paneB.hidden = true;
  renderTagChips(datasetDetail.episodes || []);
  renderEpisodeTable();
  updateCompareMeta();
  const first = (datasetDetail.episodes || [])[0];
  if (first) await onEpisodeClick(first.index);
}

function drawJointChart(canvas, joints, frame, fps) {
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#0a0c0f";
  ctx.fillRect(0, 0, w, h);
  if (!joints || !joints.state || !joints.state.length) return;
  const names = joints.joint_names || [];
  const nJ = (joints.state[0] || []).length;
  const rows = Math.max(1, nJ);
  const rowH = h / rows;
  let ymin = Infinity;
  let ymax = -Infinity;
  joints.state.forEach((s, i) => {
    const a = joints.action[i] || [];
    for (let j = 0; j < nJ; j += 1) {
      ymin = Math.min(ymin, s[j], a[j] ?? s[j]);
      ymax = Math.max(ymax, s[j], a[j] ?? s[j]);
    }
  });
  if (!(ymax > ymin)) {
    ymin -= 1;
    ymax += 1;
  }
  const pad = (ymax - ymin) * 0.08;
  ymin -= pad;
  ymax += pad;
  const n = joints.state.length;
  const indices = joints.indices || joints.state.map((_, i) => i);
  const xAt = (i) => (i / Math.max(1, n - 1)) * (w - 8) + 4;
  const yAt = (row, v) => row * rowH + 4 + (1 - (v - ymin) / (ymax - ymin)) * (rowH - 8);

  for (let j = 0; j < nJ; j += 1) {
    ctx.strokeStyle = "#1d232c";
    ctx.beginPath();
    ctx.moveTo(0, (j + 1) * rowH);
    ctx.lineTo(w, (j + 1) * rowH);
    ctx.stroke();
    ctx.fillStyle = "#8b93a2";
    ctx.font = "10px ui-monospace, Menlo, monospace";
    ctx.fillText(names[j] || `j${j}`, 6, j * rowH + 12);

    ctx.strokeStyle = "#7aa2ff";
    ctx.beginPath();
    joints.state.forEach((s, i) => {
      const x = xAt(i);
      const y = yAt(j, s[j]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    ctx.strokeStyle = "#e0b45c";
    ctx.beginPath();
    joints.action.forEach((a, i) => {
      const x = xAt(i);
      const y = yAt(j, a[j]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  if (frame != null && joints.num_frames > 0) {
    let best = 0;
    let bestDist = Infinity;
    indices.forEach((idx, i) => {
      const d = Math.abs(idx - frame);
      if (d < bestDist) {
        bestDist = d;
        best = i;
      }
    });
    const x = xAt(best);
    ctx.strokeStyle = "#ee5b5b";
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, h);
    ctx.stroke();
  }
}

function buildPaneShell(label, detail) {
  const root = document.createElement("div");
  root.className = "pane-inner";
  root.innerHTML = `
    <div class="panel-h">
      <h1>${label} · episode ${String(detail.index).padStart(6, "0")}</h1>
      <span class="muted">${detail.num_frames} frames · ${detail.fps} fps</span>
    </div>
    <div class="tag-row">${(detail.tags || []).map((t) => `<span class="tag">${t}</span>`).join("")}</div>
    <div class="file-chips"></div>
    <div class="browse-cams"></div>
    <div class="scrub-row">
      <button type="button" class="btn play-btn">Play</button>
      <input type="range" class="scrub" min="0" max="${Math.max(0, detail.num_frames - 1)}" value="0" />
      <span class="frame-label muted">0 / ${detail.num_frames}</span>
    </div>
    <canvas class="joint-canvas" width="900" height="360"></canvas>
    <div class="joint-legend browse-legend">
      <span class="lg state">state</span>
      <span class="lg action">action</span>
    </div>`;
  return root;
}

async function loadPane(which, index) {
  const name = datasetSelect.value;
  const paneEl = which === "a" ? paneA : paneB;
  const [detailR, jointsR] = await Promise.all([
    fetch(`/api/datasets/${encodeURIComponent(name)}/episodes/${index}`),
    fetch(`/api/datasets/${encodeURIComponent(name)}/episodes/${index}/joints`),
  ]);
  if (!detailR.ok || !jointsR.ok) {
    toast(`Failed to load episode ${index}`);
    return;
  }
  const detail = await detailR.json();
  const joints = await jointsR.json();
  paneEl.hidden = false;
  paneEl.replaceChildren();
  const shell = buildPaneShell(which.toUpperCase(), detail);
  paneEl.appendChild(shell);

  const chips = shell.querySelector(".file-chips");
  (detail.files || []).forEach((f) => {
    const span = document.createElement("span");
    span.className = "file-chip";
    const kb = Math.round((f.size || 0) / 1024);
    span.textContent = `${f.name} (${kb} KB)`;
    chips.appendChild(span);
  });

  const cams = shell.querySelector(".browse-cams");
  const videos = [];
  (detail.camera_names || []).forEach((cam) => {
    if (!(detail.video_urls || {})[cam]) return;
    const slot = document.createElement("div");
    slot.className = "browse-cam";
    slot.innerHTML = `<div class="panel-h"><h1>${cam}</h1></div><video src="${detail.video_urls[cam]}" preload="metadata" playsinline></video>`;
    cams.appendChild(slot);
    videos.push(slot.querySelector("video"));
  });
  const depthImgs = {};
  (detail.depth_cameras || []).forEach((cam) => {
    const slot = document.createElement("div");
    slot.className = "browse-cam depth";
    slot.innerHTML = `<div class="panel-h"><h1>${cam} depth</h1></div><img alt="${cam} depth"/>`;
    cams.appendChild(slot);
    depthImgs[cam] = slot.querySelector("img");
  });

  const scrub = shell.querySelector(".scrub");
  const frameLabel = shell.querySelector(".frame-label");
  const playBtn = shell.querySelector(".play-btn");
  const canvas = shell.querySelector(".joint-canvas");
  let frame = 0;
  let playing = false;
  let raf = 0;
  let syncing = false;

  const state = {
    which,
    detail,
    joints,
    videos,
    depthImgs,
    scrub,
    frameLabel,
    playBtn,
    canvas,
    get frame() {
      return frame;
    },
    setFrame,
    play,
    pause,
  };

  function setDepth(t) {
    Object.entries(depthImgs).forEach(([cam, img]) => {
      img.src = `/api/datasets/${encodeURIComponent(name)}/episodes/${index}/depth/${encodeURIComponent(cam)}/frame/${t}?v=${Date.now() % 100000}`;
    });
  }

  function setFrame(t, { fromVideo = false, fromShared = false } = {}) {
    const maxF = Math.max(0, detail.num_frames - 1);
    frame = Math.max(0, Math.min(maxF, Math.round(t)));
    scrub.value = String(frame);
    frameLabel.textContent = `${frame} / ${detail.num_frames}`;
    drawJointChart(canvas, joints, frame, detail.fps);
    setDepth(frame);
    if (!fromVideo && videos.length) {
      syncing = true;
      const tSec = frame / Math.max(1, detail.fps);
      videos.forEach((v) => {
        if (Math.abs((v.currentTime || 0) - tSec) > 1 / Math.max(1, detail.fps)) {
          try {
            v.currentTime = tSec;
          } catch {
            /* ignore seek errors while metadata loads */
          }
        }
      });
      syncing = false;
    }
    if (sharedScrub.checked && compareToggle.checked && !fromShared) {
      const other = which === "a" ? panes.b : panes.a;
      if (other && other.frame !== frame) other.setFrame(frame, { fromShared: true });
    }
  }

  function tick() {
    if (!playing) return;
    const v = videos[0];
    if (v && !v.paused && !v.ended) {
      const t = Math.round((v.currentTime || 0) * detail.fps);
      if (!syncing) setFrame(t, { fromVideo: true });
      raf = requestAnimationFrame(tick);
      return;
    }
    playing = false;
    playBtn.textContent = "Play";
  }

  function play() {
    playing = true;
    playBtn.textContent = "Pause";
    videos.forEach((v) => v.play().catch(() => {}));
    raf = requestAnimationFrame(tick);
  }

  function pause() {
    playing = false;
    playBtn.textContent = "Play";
    cancelAnimationFrame(raf);
    videos.forEach((v) => v.pause());
  }

  scrub.addEventListener("input", () => {
    pause();
    setFrame(Number(scrub.value));
  });
  playBtn.addEventListener("click", () => {
    if (playing) pause();
    else play();
  });
  videos.forEach((v) => {
    v.addEventListener("timeupdate", () => {
      if (syncing || !playing) return;
      setFrame(Math.round((v.currentTime || 0) * detail.fps), { fromVideo: true });
    });
  });

  panes[which] = state;
  setFrame(0);
}

async function loadComparePanes() {
  if (compareA == null) return;
  await loadPane("a", compareA);
  if (compareB != null) {
    paneB.hidden = false;
    await loadPane("b", compareB);
  } else {
    paneB.hidden = true;
    panes.b = null;
    paneB.replaceChildren();
  }
}

document.querySelectorAll(".mode-tab").forEach((btn) => {
  btn.addEventListener("click", () => setMode(btn.dataset.mode || "live"));
});

const browseRefresh = document.getElementById("browse-refresh");
if (browseRefresh) {
  browseRefresh.addEventListener("click", () => {
    loadDatasets().catch((e) => toast(String(e.message || e)));
  });
}

if (datasetSelect) {
  datasetSelect.addEventListener("change", () => {
    loadDataset(datasetSelect.value).catch((e) => toast(String(e.message || e)));
  });
}

if (tagFilterEl) {
  tagFilterEl.addEventListener("input", () => renderEpisodeTable());
}

if (compareToggle) {
  compareToggle.addEventListener("change", () => {
    updateCompareMeta();
    if (!compareToggle.checked) {
      compareB = null;
      if (paneB) {
        paneB.hidden = true;
        panes.b = null;
        paneB.replaceChildren();
      }
      if (selectedIndex != null) {
        loadPane("a", selectedIndex);
      }
    }
    renderEpisodeTable();
  });
}

// Physical Keyboard Listener (capture phase so SELECT dropdowns don't eat A/B/C/Space)
document.addEventListener(
  "keydown",
  (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const tag = (e.target && e.target.tagName) || "";
    const inputType = (e.target && e.target.type) || "";
    const raw = e.key === " " ? " " : e.key;
    const k = raw === " " ? " " : String(raw).toLowerCase();

    // Never steal keystrokes while typing in env / dataset fields.
    if (tag === "TEXTAREA") return;
    if (tag === "INPUT" && !["button", "submit", "checkbox", "radio"].includes(inputType)) return;

    if (k === "d" || OP_KEYS.has(k)) {
      e.preventDefault();
      e.stopPropagation();
      if (tag === "SELECT" && typeof e.target?.blur === "function") {
        e.target.blur();
      }
      handleDashboardKey(k === " " ? " " : k);
    }
  },
  true
);

function bindControlKeypads() {
  document.querySelectorAll("kbd[data-key], [data-op-key]").forEach((el) => {
    if (el.dataset.keyBound) return;
    el.dataset.keyBound = "1";
    const triggerKey = (ev) => {
      if (ev) {
        ev.preventDefault();
        ev.stopPropagation();
      }
      let keyVal = el.getAttribute("data-op-key") || el.getAttribute("data-key") || "";
      if (keyVal === "space") keyVal = " ";
      handleDashboardKey(keyVal);
    };
    el.addEventListener("click", triggerKey);
  });
}
bindControlKeypads();

// ---------------------- EVAL LAUNCHER ---------------------- //

let evalOptionsCache = null;

function fillSelect(el, items, valueKey, labelKey, selected) {
  if (!el) return;
  el.innerHTML = "";
  for (const item of items) {
    const opt = document.createElement("option");
    if (typeof item === "string") {
      opt.value = item;
      opt.textContent = item;
    } else {
      opt.value = item[valueKey];
      opt.textContent = item[labelKey] || item[valueKey];
    }
    if (opt.value === selected) opt.selected = true;
    el.appendChild(opt);
  }
}

function syncEvalModeVisibility() {
  const mode = document.getElementById("eval-mode")?.value || "protocol";
  const protoWrap = document.getElementById("eval-protocol-wrap");
  const durWrap = document.getElementById("eval-duration-wrap");
  if (protoWrap) protoWrap.style.display = mode === "protocol" ? "" : "none";
  if (durWrap) durWrap.style.display = mode === "timed" ? "" : "none";
}

function syncEvalPolicyVisibility() {
  const policy = document.getElementById("eval-policy")?.value || "act";
  const baseWrap = document.getElementById("eval-base-wrap");
  if (baseWrap) baseWrap.style.display = policy === "hybrid" ? "" : "none";
}

function syncEvalWeightsForCheckpoint() {
  const sel = document.getElementById("eval-checkpoint");
  const weightsEl = document.getElementById("eval-weights");
  if (!sel || !weightsEl || !evalOptionsCache) return;
  const path = sel.value;
  const ck = (evalOptionsCache.checkpoints || []).find((c) => c.path === path);
  const weights = (ck && ck.weights && ck.weights.length) ? ck.weights : ["best_val", "last"];
  const prev = weightsEl.value;
  fillSelect(weightsEl, weights, null, null, weights.includes(prev) ? prev : weights[0]);
}

function renderEvalStatus(status) {
  const line = document.getElementById("eval-status-line");
  if (!line) return;
  if (status && status.running && status.info) {
    const info = status.info;
    line.textContent = `RUNNING pid=${status.pid} · ${info.policy} · ${info.mode} · ${info.elapsed_s}s`;
  } else if (status && status.running) {
    line.textContent = "RUNNING (external terminal eval)";
  } else if (status && status.last && status.last.ok === false) {
    const last = status.last;
    line.textContent =
      last.hint ||
      `Last eval failed (exit ${last.exit_code}) — see Session Console`;
  } else {
    line.textContent =
      "Idle — Start eval, then Space when scene is ready; score with C/B/A";
  }
}

async function loadEvalOptions() {
  const line = document.getElementById("eval-status-line");
  try {
    const r = await fetch("/api/eval/options");
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const data = await r.json();
    evalOptionsCache = data;
    const d = data.defaults || {};
    fillSelect(document.getElementById("eval-policy"), data.policies || [], null, null, d.policy || "act");
    fillSelect(document.getElementById("eval-policy-base"), data.policy_bases || [], null, null, d.policy_base || "smolvla");
    const ckpts = data.checkpoints || [];
    if (!ckpts.length) {
      const sel = document.getElementById("eval-checkpoint");
      if (sel) {
        sel.innerHTML = "";
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "(no checkpoints — train first)";
        sel.appendChild(opt);
      }
    } else {
      const prefer = ckpts.find((c) => c.name === `act_${d.dataset}`) || ckpts[0];
      fillSelect(
        document.getElementById("eval-checkpoint"),
        ckpts,
        "path",
        "label",
        prefer.path
      );
    }
    fillSelect(
      document.getElementById("eval-protocol"),
      data.protocols || [],
      "path",
      "name",
      d.protocol || ""
    );
    const ds = document.getElementById("eval-dataset");
    if (ds && d.dataset) ds.value = d.dataset;
    const dur = document.getElementById("eval-duration");
    if (dur && d.duration) dur.value = d.duration;
    const modeEl = document.getElementById("eval-mode");
    if (modeEl && d.mode) modeEl.value = d.mode;
    syncEvalModeVisibility();
    syncEvalPolicyVisibility();
    syncEvalWeightsForCheckpoint();
    renderEvalStatus(data.status);
  } catch (e) {
    if (line) line.textContent = `Failed to load eval options: ${e.message || e}`;
  }
}

async function startEvalFromDashboard() {
  const checkpoint = document.getElementById("eval-checkpoint")?.value;
  if (!checkpoint) {
    toast("No checkpoint selected");
    return;
  }
  const control = document.getElementById("eval-control")?.value || "act25";
  let nActionSteps = 25;
  if (control === "reactive") nActionSteps = 1;
  if (control === "act5") nActionSteps = 5;
  if (control === "act25" || control === "smooth") nActionSteps = 25;
  if (control === "act200" || control === "ensemble") nActionSteps = 200;
  const body = {
    policy: document.getElementById("eval-policy")?.value || "act",
    checkpoint,
    weights: document.getElementById("eval-weights")?.value || "best_val",
    dataset: document.getElementById("eval-dataset")?.value || "so101_bag_clip_bowl",
    mode: document.getElementById("eval-mode")?.value || "protocol",
    duration: Number(document.getElementById("eval-duration")?.value || 60),
    protocol: document.getElementById("eval-protocol")?.value || "",
    policy_base: document.getElementById("eval-policy-base")?.value || "smolvla",
    n_action_steps: nActionSteps,
  };
  const line = document.getElementById("eval-status-line");
  if (line) line.textContent = "Starting…";
  try {
    const r = await fetch("/api/eval/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await r.json().catch(() => ({}));
    if (!r.ok) {
      const detail = data.detail;
      const msg = Array.isArray(detail)
        ? detail.map((d) => d.msg || JSON.stringify(d)).join("; ")
        : detail || `HTTP ${r.status}`;
      throw new Error(msg);
    }
    toast(`Eval started pid=${data.pid} — Space when ready`);
    renderEvalStatus({
      running: true,
      pid: data.pid,
      info: {
        policy: data.policy,
        mode: data.mode,
        elapsed_s: 0,
        checkpoint: data.checkpoint,
      },
    });
  } catch (e) {
    toast(String(e.message || e));
    if (line) line.textContent = String(e.message || e);
  }
}

async function stopEvalFromDashboard() {
  try {
    const r = await fetch("/api/eval/stop", { method: "POST" });
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.detail || `HTTP ${r.status}`);
    toast(data.stopped ? "Eval stopped" : (data.hint || "No eval to stop"));
    await loadEvalOptions();
  } catch (e) {
    toast(String(e.message || e));
  }
}

function bindEvalForm() {
  if (!document.getElementById("eval-form")) return;
  document.getElementById("eval-mode")?.addEventListener("change", syncEvalModeVisibility);
  document.getElementById("eval-policy")?.addEventListener("change", syncEvalPolicyVisibility);
  document.getElementById("eval-checkpoint")?.addEventListener("change", syncEvalWeightsForCheckpoint);
  document.getElementById("eval-start-btn")?.addEventListener("click", () => {
    startEvalFromDashboard().catch(() => {});
  });
  document.getElementById("eval-stop-btn")?.addEventListener("click", () => {
    stopEvalFromDashboard().catch(() => {});
  });
  loadEvalOptions().catch(() => {});
  setInterval(() => {
    fetch("/api/eval/status")
      .then((r) => (r.ok ? r.json() : null))
      .then((s) => {
        if (s) renderEvalStatus(s);
      })
      .catch(() => {});
  }, 2000);
}

// ---------------------- SCRIPT LAUNCHER ---------------------- //

function openControlPopup() {
  // Second window of the SAME dashboard (feeds + script controls).
  const features = "popup=yes,width=1400,height=900,menubar=no,toolbar=no,location=yes,status=no,resizable=yes,scrollbars=yes";
  const w = window.open("/", "so101-dashboard", features);
  if (!w) {
    toast("Popup blocked — allow popups for this site");
    return;
  }
  try {
    w.focus();
  } catch {
    /* ignore */
  }
}

function parseScriptEnvText(text) {
  const env = {};
  for (const raw of (text || "").split("\n")) {
    const line = raw.trim();
    if (!line || line.startsWith("#")) continue;
    const eq = line.indexOf("=");
    if (eq <= 0) continue;
    env[line.slice(0, eq).trim()] = line.slice(eq + 1).trim();
  }
  return env;
}

function renderScriptStatus(status) {
  const line = document.getElementById("script-status-line");
  if (!line) return;
  if (status?.running && status.info) {
    const info = status.info;
    line.textContent = `RUNNING ${info.label || info.id} · ${info.elapsed_s ?? "?"}s · pid ${status.pid}`;
    document.querySelectorAll("#script-catalog .script-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.id === info.id);
    });
  } else {
    line.textContent = "Idle — click a script to run it here";
    document.querySelectorAll("#script-catalog .script-btn").forEach((btn) => {
      btn.classList.remove("active");
    });
  }
}

function renderScriptCatalog(data) {
  const root = document.getElementById("script-catalog");
  const sel = document.getElementById("script-select");
  if (!root) return;
  const cats = data.categories || ["operate", "eval", "train", "setup", "tools"];
  const byCat = {};
  for (const s of data.scripts || []) {
    (byCat[s.category] ||= []).push(s);
  }
  if (sel) {
    sel.innerHTML = "";
    for (const s of data.scripts || []) {
      const opt = document.createElement("option");
      opt.value = s.id;
      opt.textContent = s.label;
      opt.disabled = s.exists === false;
      sel.appendChild(opt);
    }
  }
  const parts = [];
  for (const cat of cats) {
    const list = byCat[cat] || [];
    if (!list.length) continue;
    parts.push(`<div><div class="cat-title">${cat}</div><div class="script-grid">`);
    for (const s of list) {
      const miss = s.exists === false;
      parts.push(
        `<button type="button" class="script-btn" data-id="${s.id}" title="${(s.description || "").replace(/"/g, "&quot;")}" ${
          miss ? "disabled" : ""
        }><span class="name">${s.label}</span><span class="desc">${s.file}</span></button>`
      );
    }
    parts.push("</div></div>");
  }
  root.innerHTML = parts.join("") || "<div>No scripts.</div>";
  root.querySelectorAll(".script-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      startScriptFromDashboard(btn.dataset.id).catch(() => {});
    });
  });
  renderScriptStatus(data.status);
}

async function loadScriptOptions() {
  const line = document.getElementById("script-status-line");
  if (!document.getElementById("scripts-form")) return;
  try {
    const r = await fetch("/api/scripts/options");
    if (!r.ok) throw new Error(await r.text());
    const data = await r.json();
    renderScriptCatalog(data);
  } catch (e) {
    if (line) line.textContent = `Failed to load scripts: ${e.message || e}`;
    const cat = document.getElementById("script-catalog");
    if (cat) cat.textContent = `Failed: ${e.message || e}`;
  }
}

async function startScriptFromDashboard(scriptId) {
  scriptId = scriptId || document.getElementById("script-select")?.value;
  if (!scriptId) {
    toast("Pick a script first");
    return;
  }
  const env = parseScriptEnvText(document.getElementById("script-env")?.value || "");
  const line = document.getElementById("script-status-line");
  try {
    const r = await fetch("/api/scripts/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ script_id: scriptId, env, extra_args: "" }),
    });
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.detail || r.statusText);
    toast(`Started ${data.label || scriptId} (pid ${data.pid})`);
    renderScriptStatus({
      running: true,
      pid: data.pid,
      info: { id: data.id, label: data.label, elapsed_s: 0 },
    });
  } catch (e) {
    if (line) line.textContent = String(e.message || e);
    toast(String(e.message || e));
  }
}

async function stopScriptFromDashboard() {
  try {
    const r = await fetch("/api/scripts/stop", { method: "POST" });
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.detail || r.statusText);
    toast(data.stopped ? `Stopped ${data.id || "script"}` : data.hint || "Nothing to stop");
    await loadScriptOptions();
  } catch (e) {
    toast(String(e.message || e));
  }
}

function bindScriptForm() {
  if (!document.getElementById("scripts-form")) return;
  document.getElementById("script-stop-btn")?.addEventListener("click", () => {
    stopScriptFromDashboard().catch(() => {});
  });
  loadScriptOptions().catch(() => {});
  setInterval(() => {
    fetch("/api/scripts/status")
      .then((r) => (r.ok ? r.json() : null))
      .then((s) => {
        if (s) renderScriptStatus(s);
      })
      .catch(() => {});
  }, 2000);
}

// ---------------------- INITIALIZATION ---------------------- //

bindLogs();
bindEvalForm();
bindScriptForm();
bindOperatorTerminal();
document.getElementById("ee-trail-clear")?.addEventListener("click", () => clearEeTrail());
refresh();
refreshJoints().catch(() => {});
drawLiveJointWaves();
drawEeTrail();

window.addEventListener("resize", () => {
  drawLiveJointWaves();
  drawEeTrail();
});

// Poll hardware status every 1 second
setInterval(() => {
  refresh().catch(() => {});
}, 1000);

// Poll joint telemetry at 10 Hz for smooth bars + live waves
setInterval(() => {
  refreshJoints().catch(() => {});
}, 100);
