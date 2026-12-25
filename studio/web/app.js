/* RoboRL-Studio (RL-Lab v3) · Researcher-Centric 6-Tab Cockpit (light palette, single-robot mode) */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const COLORS = window.RLCharts ? window.RLCharts.PALETTE : ["#1165bc", "#137875", "#c46723", "#7b4fc9", "#c92d20", "#0f7c72"];
  const VNC_URL = "/vnc/vnc.html?autoconnect=true&resize=scale&path=vnc/websockify&reconnect=true&reconnect_delay=2000";
  const RESEARCH = "/workspace/v3/research";
  const ACTIVE_PHASES = ["running", "paused", "queued"];
  const TABS = ["overview", "code", "launch", "jobs", "compare", "models"];

  // Researcher-friendly 4 parameter buckets for Launch form (budget & rewards open by default)
  const LAUNCH_BUCKETS = [
    { id: "budget", label: "基础预算", groups: ["training"], openDefault: true },
    { id: "rewards", label: "奖励权重", groups: ["rewards"], openDefault: true },
    { id: "algo", label: "算法超参", groups: ["algo", "distill"], openDefault: false },
    { id: "env", label: "控制与环境", groups: ["control", "obs", "loop", "eval", "runtime"], openDefault: false },
  ];

  const S = {
    tab: "overview",
    state: null,
    robot: null,
    exps: [],
    expMap: {},
    git: null,
    gitAt: 0,
    tree: null,
    sig: {},
    epoch: 0,

    // Overview
    focusRun: null,
    focusHist: null,
    focusFetchedAt: 0,
    ovChart: null,

    // Code Dev
    codeMode: "vscode", // "vscode" | "quick"
    codeSidebarOpen: false,
    codeTopDrawer: null, // null | "git" | "tools"
    codeFile: null, // rel_path
    codeLoadedFile: null, // rel_path currently loaded in Quick Edit textarea
    codeOriginal: "",
    codeDirty: false,
    vscodeLoaded: false,
    vscodeFile: null,
    codeSmokeRunId: null,
    codeWorkspace: {
      show_core: false,
      readonly_core: true,
      workspace_path: "/workspace/v3/data/code-server-data/research.code-workspace",
      workspace_url: "/code/?workspace=/workspace/v3/data/code-server-data/research.code-workspace",
    },
    codeDropOpen: null, // null | "course" | "task" | "custom" | "core"
    codeWorkspaceToggling: false,

    // Course Management
    courses: [],
    coursesLoaded: false,
    cmOpen: false,
    cmMode: "derive", // "derive" | "flat_standard" | "custom_loop"
    cmSubmitting: false,

    // Launch
    entry: null,
    values: {},
    sweepOn: {}, // path -> { enabled: bool, raw: string }

    // Monitor (Jobs)
    jobsFilter: "all",   // "all" | "run" | "smoke" | "eval" | "active"
    selectedRun: null,
    detail: null,
    detailRunId: null,
    detailSig: "",
    detailCtrlSig: "",
    detailSmokeSig: "",
    detailTransferSig: "",
    detailEvalSig: "",
    detailProvSig: "",
    detailChart: null,
    provTab: "yaml",
    consoleRaw: "",
    lastConsoleRaw: null,
    consolePaused: false,

    // Compare
    cmp: [],
    cmpData: null,
    cmpChart: null,
    diffTab: "files",     // "files" | "keys"
    diffA: null,
    diffB: null,
    diffCat: "all",       // "all" | "code" | "config"
    diffFileSearch: "",
    diffSelectedFile: null,
    diffExpandAll: false,
    diffOnlyChanges: false,
    syncVideos: [],
    syncRaf: 0,

    // Models (Master-Detail + client-side single-flight guard)
    selectedModel: null,
    modelArtifacts: {},   // modelKey -> { sim2sim, exports, loaded }
    modelSchemas: {},     // run_id -> { interface_schema, git_commit, git_diff }
    sdkPreview: {},       // `${modelKey}::${fmt}` -> { path, previewUrl, downloadUrl, sizeBytes, loading, text, error }
    sdkTextCache: {},     // `${previewUrl}|${createdAt}` -> string
    inflightOps: new Set(),
    opStartedAt: {},      // opKey -> epochMs
    opTimers: {},         // opKey -> intervalId
    opErrors: {},         // opKey -> string
    schemaData: null,
    schemaFor: "",
    schemaObsGroup: "all",
    modelGitHtml: "",

    // VNC Drawer
    vncLoaded: false,

    // Onboarding Wizard
    obOpen: false,
    obStep: 1,
    obStatus: null,
    obInspect: null,
    obJoints: [],      // [{name, group, offset, default_pos, lower, upper, max_vel, max_torque}]
    obGroupCtrl: {},   // groupName -> {control_mode, kp, kd, kv, ki}
    obSupport: new Set(),
    obIllegal: new Set(),
    obGen: null,
    obSmokeRunId: null,
  };

  // ------------------------------------------------------------------ Helpers
  function esc(v) {
    return String(v ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }
  function num(v) { return typeof v === "number" && Number.isFinite(v); }
  function fmtNum(v, d = 3) {
    if (!num(v)) return "—";
    const a = Math.abs(v);
    if (a >= 1e5 || (a > 0 && a < 1e-3)) return v.toExponential(2);
    return String(Number(v.toFixed(d)));
  }
  function pct(v, d = 1) { return num(v) ? (v * 100).toFixed(d) + "%" : "—"; }
  function fmtBytes(b) {
    if (!num(b) || b <= 0) return "0 B";
    if (b < 1024) return b + " B";
    if (b < 1048576) return (b / 1024).toFixed(1) + " KB";
    return (b / 1048576).toFixed(2) + " MB";
  }
  function asGiB(mib) { return num(mib) ? (mib / 1024).toFixed(1) + " GiB" : "—"; }
  function when(ts) {
    if (!ts) return "—";
    const d = new Date(Number(ts) * 1000);
    const p = (n) => String(n).padStart(2, "0");
    return `${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`;
  }
  function dur(sec) {
    if (!num(sec)) return "—";
    const s = Math.round(sec);
    if (s < 60) return s + " 秒";
    if (s < 3600) return Math.floor(s / 60) + " 分 " + (s % 60) + " 秒";
    return Math.floor(s / 3600) + " 时 " + Math.floor((s % 3600) / 60) + " 分";
  }
  function phaseText(p) {
    return ({ queued: "排队中", running: "运行中", paused: "已暂停", completed: "已完成", stopped: "已停止", failed: "失败", cancelled: "已取消" })[p] || p || "—";
  }
  function modeText(m) { return ({ run: "训练", smoke: "冒烟", eval: "评估" })[m] || m || "—"; }
  function tagCls(p) { return ["running", "paused", "queued", "stopped", "cancelled", "failed"].includes(p) ? p : ""; }
  function gateText(g) {
    const raw = String(g || "");
    const key = raw.split(" ")[0];
    const map = {
      idle: "空闲", running: "运行中", slots_full: "并发槽已满", low_vram: "显存不足", low_ram: "内存不足",
      stagger_cooldown: "错峰冷却", gui_exclusive_active: "GUI 独占中", waiting_for_gui_exclusive: "等待 GUI 独占",
      worker_offline: "队列离线", stopped: "已停止",
    };
    const rest = raw.slice(key.length).trim();
    return (map[key] || raw || "—") + (rest ? " " + rest : "");
  }
  function changed(key, value) {
    const s = JSON.stringify(value);
    if (S.sig[key] === s) return false;
    S.sig[key] = s;
    return true;
  }
  function same(a, b) { return JSON.stringify(a) === JSON.stringify(b); }
  function parseScalar(raw, type) {
    const s = String(raw).trim();
    if (type === "bool") return s === "true" || s === "1";
    if (s === "true") return true;
    if (s === "false") return false;
    if (s === "null" || s === "None") return null;
    if ((s.startsWith("[") && s.endsWith("]")) || (s.startsWith("{") && s.endsWith("}"))) {
      try { return JSON.parse(s); } catch (_e) { /* keep */ }
    }
    if (s !== "" && !Number.isNaN(Number(s)) && (type === "int" || type === "float" || /^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/.test(s))) {
      return type === "int" ? Math.round(Number(s)) : Number(s);
    }
    return s;
  }
  function fillSelect(sel, options, prefer) {
    const prev = prefer !== undefined && prefer !== null ? prefer : sel.value;
    sel.innerHTML = options.map(([v, t]) => `<option value="${esc(v)}">${esc(t)}</option>`).join("");
    if (options.some(([v]) => String(v) === String(prev))) sel.value = prev;
    return sel.value;
  }
  function facts(entries) {
    return `<div class="facts">${entries.map(([k, v]) => `<div><small>${esc(k)}</small><b>${esc(v)}</b></div>`).join("")}</div>`;
  }
  function diffHtml(text, onlyChanges = false) {
    if (!text || !String(text).trim()) return '<span class="muted">（无差异）</span>';
    let lines = String(text).split("\n");
    if (onlyChanges) {
      lines = lines.filter((l) => l.startsWith("+") || l.startsWith("-") || l.startsWith("@@") || l.startsWith("diff "));
      if (!lines.length) return '<span class="muted">（无差异行）</span>';
    }
    return lines.map((line) => {
      let c = "";
      if (line.startsWith("+++") || line.startsWith("---") || line.startsWith("diff ") || line.startsWith("index ")) c = "dMeta";
      else if (line.startsWith("@@")) c = "dHunk";
      else if (line.startsWith("+")) c = "dAdd";
      else if (line.startsWith("-")) c = "dDel";
      return `<span class="dLine ${c}">${esc(line)}</span>`;
    }).join("");
  }

  async function api(path, opts = {}) {
    const init = { method: opts.method || "GET", headers: { Accept: "application/json" } };
    if (opts.body !== undefined) {
      init.headers["Content-Type"] = "application/json";
      init.body = JSON.stringify(opts.body);
    }
    const resp = await fetch(path, init);
    const text = await resp.text();
    let data = {};
    try { data = text ? JSON.parse(text) : {}; } catch (_e) { data = { error: text.slice(0, 400) }; }
    if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
    return data;
  }

  function showToast(msg, kind = "ok", durationMs = 4500) {
    const host = $("toastHost");
    if (!host) return;
    while (host.children.length >= 4) host.firstElementChild?.remove();
    const el = document.createElement("div");
    el.className = `toastItem ${kind}`;
    el.setAttribute("role", kind === "err" ? "alert" : "status");
    el.innerHTML = `<span>${esc(msg)}</span><button type="button" class="toastClose" aria-label="关闭通知">✕</button>`;
    const dismiss = () => { if (el.parentNode) el.remove(); };
    el.querySelector(".toastClose").onclick = dismiss;
    host.appendChild(el);
    if (durationMs > 0) setTimeout(dismiss, durationMs);
  }
  function notice(msg) { showToast(msg, "ok", 4500); }
  function fail(msg) { showToast(msg, "err", 7500); }

  function ask(caption, value = "", label = "名称") {
    return new Promise((resolve) => {
      const dlg = $("dialog");
      $("caption").textContent = caption;
      $("titleField").firstChild.textContent = label;
      $("title").value = value;
      let settled = false;
      const done = (v) => {
        if (settled) return;
        settled = true;
        dlg.oncancel = null;
        dlg.onclose = null;
        if (dlg.open) dlg.close();
        resolve(v);
      };
      $("dialogForm").onsubmit = (e) => { e.preventDefault(); done($("title").value.trim()); };
      $("close").onclick = () => done(null);
      dlg.oncancel = (e) => { e.preventDefault(); done(null); };
      dlg.onclose = () => done(null);
      dlg.showModal();
      $("title").focus();
    });
  }

  async function copyText(text, label) {
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
      } else {
        const ta = document.createElement("textarea");
        ta.value = text;
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        ta.remove();
      }
      notice(`已复制${label}：${text}`);
    } catch (_e) {
      notice(`${label}：${text}`);
    }
  }

  // ------------------------------------------------------------------ Navigation & Deep Links
  function buildTabHash(tab) {
    let h = "#" + tab;
    if (tab === "jobs" && S.selectedRun) h += "=" + encodeURIComponent(S.selectedRun);
    if (tab === "compare" && S.cmp.length) h += "=" + S.cmp.map(encodeURIComponent).join(",");
    if (tab === "code" && S.codeFile) h += "=" + encodeURIComponent(S.codeFile);
    return h;
  }

  function show(next, opts = {}) {
    if (!TABS.includes(next)) next = "overview";
    if (!opts.fromInit) S._userNavigated = true;
    S.tab = next;
    try {
      const h = buildTabHash(next);
      if (opts.replace) {
        history.replaceState({ tab: next, hash: h }, "", h);
      } else if (!opts.fromHistory && location.hash !== h) {
        history.pushState({ tab: next, hash: h }, "", h);
      }
      S._lastHandledHash = location.hash;
    } catch (_e) { /* ignore */ }

    for (const b of document.querySelectorAll("#mainNav button")) {
      const active = b.dataset.tab === next;
      b.classList.toggle("active", active);
      const sec = $(b.dataset.tab);
      if (b.dataset.tab === "code") {
        sec.classList.toggle("codeStandby", !active);
        if (!active && sec.classList.contains("codeFullscreen")) {
          sec.classList.remove("codeFullscreen");
          $("codeFullscreenBtn").textContent = "⛶ 全屏";
        }
      } else {
        sec.hidden = !active;
      }
    }

    if (next === "overview") { renderOverviewTab(); if (S.ovChart) S.ovChart.redraw(); }
    if (next === "code") { enterCodeTab(opts); }
    if (next === "launch") { S.sig.queue = null; renderLaunchTab(); loadExperiments(false); loadCourses(false); }
    if (next === "jobs") { S.sig.list = null; renderJobsList(); if (S.selectedRun) loadDetail(S.selectedRun, S.detailRunId !== S.selectedRun); }
    if (next === "compare") { loadCompare(); }
    if (next === "models") { S.sig.models = null; renderModelsTab(); loadGit(false); }
  }

  function setJobsFilter(val) {
    S.jobsFilter = val || "all";
    if ($("jobsFilterChips")) {
      $("jobsFilterChips").querySelectorAll("[data-jf]").forEach((b) => {
        b.classList.toggle("active", b.dataset.jf === S.jobsFilter);
      });
    }
    S.sig.list = null;
    renderJobsList();
  }

  function openRun(id) {
    S.selectedRun = id;
    if ($("filter")) $("filter").value = "";
    setJobsFilter("all");
    show("jobs");
  }

  // ------------------------------------------------------------------ Topbar & Global Live Job Pill
  const HDR_COLOR_KEY = "rllab_v3_hdr_bg";
  const DEFAULT_HDR_COLOR = "#e6f2fe";

  function applyHeaderColor(hex, { persist = true } = {}) {
    const clean = /^#[0-9a-fA-F]{6}$/.test(String(hex || "").trim())
      ? String(hex).trim().toLowerCase()
      : DEFAULT_HDR_COLOR;
    const hdr = $("v3Header") || document.querySelector("header.v3Header");
    if (hdr) {
      const r = parseInt(clean.slice(1, 3), 16);
      const g = parseInt(clean.slice(3, 5), 16);
      const b = parseInt(clean.slice(5, 7), 16);
      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      hdr.style.setProperty("--hdr-bg", clean);
      hdr.classList.toggle("hdrLight", lum >= 158);
    }
    if ($("hdrColorDot")) $("hdrColorDot").style.background = clean;
    if ($("hdrColorInput")) $("hdrColorInput").value = clean;
    if ($("hdrColorHex")) $("hdrColorHex").textContent = clean;
    document.querySelectorAll("#hdrColorPresets .hdrSwatch").forEach((b) => {
      b.classList.toggle("active", (b.dataset.hdrColor || "").toLowerCase() === clean);
    });
    if (persist) {
      try { localStorage.setItem(HDR_COLOR_KEY, clean); } catch (_e) { /* ignore */ }
    }
  }

  function closeHeaderColorPop() {
    if ($("hdrColorPop")) $("hdrColorPop").hidden = true;
    if ($("hdrColorBtn")) $("hdrColorBtn").setAttribute("aria-expanded", "false");
  }

  function initHeaderColorPicker() {
    let saved = DEFAULT_HDR_COLOR;
    try {
      const raw = localStorage.getItem(HDR_COLOR_KEY);
      if (raw && /^#[0-9a-fA-F]{6}$/.test(raw)) saved = raw;
    } catch (_e) { /* ignore */ }
    applyHeaderColor(saved, { persist: false });

    if ($("hdrColorBtn") && $("hdrColorPop")) {
      $("hdrColorBtn").onclick = (e) => {
        e.stopPropagation();
        const willOpen = $("hdrColorPop").hidden;
        closeCodeDropMenus();
        $("hdrColorPop").hidden = !willOpen;
        $("hdrColorBtn").setAttribute("aria-expanded", willOpen ? "true" : "false");
      };
      $("hdrColorPop").onclick = (e) => e.stopPropagation();
    }
    document.querySelectorAll("#hdrColorPresets .hdrSwatch").forEach((btn) => {
      btn.onclick = () => applyHeaderColor(btn.dataset.hdrColor, { persist: true });
    });
    if ($("hdrColorInput")) {
      $("hdrColorInput").addEventListener("input", (e) => applyHeaderColor(e.target.value, { persist: true }));
    }
    if ($("hdrColorReset")) {
      $("hdrColorReset").onclick = () => applyHeaderColor(DEFAULT_HDR_COLOR, { persist: true });
    }
    document.addEventListener("click", closeHeaderColorPop);
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeHeaderColorPop(); });
    window.addEventListener("blur", closeHeaderColorPop);
  }

  function renderTopbar() {
    const s = S.state;
    if (!s) return;
    const g = s.git || S.git;
    if (g && g.ok) {
      const sha = String(g.commit || "").slice(0, 7);
      const pill = $("hdrGitPill");
      const cnt = g.dirty_count ?? g.changed_count;
      pill.innerHTML = `${esc(g.branch || "main")} @ ${esc(sha)}${g.dirty ? ` <span class="dirtyBadge">dirty${cnt ? " (" + cnt + ")" : ""}</span>` : ""}`;
      pill.classList.toggle("isDirty", !!g.dirty);
    }

    const w = s.worker || {};
    const h = $("health");
    h.textContent = w.alive ? "● 在线" : "● 离线";
    h.className = w.alive ? "hOk" : "hBad";

    // Global live running job pill visible from ANY tab
    const runs = s.runs || [];
    const liveRun = runs.find((x) => x.phase === "running" || x.phase === "paused") || runs.find((x) => x.phase === "queued");
    const box = $("hdrLiveJob");
    if (liveRun) {
      box.hidden = false;
      const lv = liveRun.live || {};
      const iterTxt = num(lv.iteration) && num(lv.total_iters) ? `${lv.iteration}/${lv.total_iters}` : phaseText(liveRun.phase);
      $("hdrLiveDot").className = "liveDot " + liveRun.phase;
      $("hdrLiveJump").textContent = `${modeText(liveRun.mode)} ${liveRun.exp_id}`;
      $("hdrLiveJump").dataset.rid = liveRun.id;
      $("hdrLiveProg").textContent = iterTxt;
      const pBtn = $("hdrLivePause");
      pBtn.hidden = liveRun.phase === "queued";
      pBtn.textContent = liveRun.phase === "paused" ? "▶" : "⏸";
      pBtn.title = liveRun.phase === "paused" ? "恢复运行" : "暂停运行";
      pBtn.dataset.rid = liveRun.id;
      pBtn.dataset.act = liveRun.phase === "paused" ? "resume" : "pause";
      const sBtn = $("hdrLiveStop");
      sBtn.dataset.rid = liveRun.id;
      sBtn.dataset.act = liveRun.phase === "queued" ? "cancel" : "save_stop";
      sBtn.title = liveRun.phase === "queued" ? "取消排队" : "安全保存并停止";
    } else {
      box.hidden = true;
    }

    // Nav badges
    const activeN = runs.filter((x) => ACTIVE_PHASES.includes(x.phase)).length;
    $("navJobsBadge").textContent = String(activeN);
    $("navJobsBadge").hidden = activeN === 0;
    $("navCmpBadge").textContent = String(S.cmp.length);
    $("navCmpBadge").hidden = S.cmp.length === 0;
    $("navModelsBadge").textContent = String((s.models || []).length);
  }

  // ------------------------------------------------------------------ TAB 1: 总览 (overview)
  function slotBar(node) {
    const w = S.state?.worker || {};
    const mc = w.max_concurrency || 1;
    node.innerHTML = `
      <div class="row m0b"><small><b>GPU 并发槽</b> · 当前 ${w.active_slots ?? 0}/${mc}</small><small>${esc(gateText(w.gate_reason))}</small></div>
      <div class="slotBtns">${[1, 2].map((n) => `<button type="button" class="slotBtn ${mc === n ? "active" : ""}" data-slots="${n}">${n} 并发</button>`).join("")}</div>
      <small class="muted">门控：空闲显存 ≥ ${w.min_vram_mib ?? 5500} MiB · 空闲内存 ≥ ${w.min_ram_mib ?? 4500} MiB · 错峰 ${w.stagger_sec ?? 20}s · GUI 独占</small>`;
    node.querySelectorAll("[data-slots]").forEach((b) => {
      b.onclick = async () => {
        try {
          await api("/api/worker_config", { method: "POST", body: { max_concurrency: Number(b.dataset.slots) } });
          notice(`GPU 并发上限已切换为 ${b.dataset.slots}`);
          S.sig = {};
          refresh();
        } catch (e) { fail("切换并发失败：" + e.message); }
      };
    });
  }

  function renderOverviewHero() {
    const s = S.state, r = S.robot || s?.robot;
    if (!s) return;
    const runs = s.runs || [];
    const active = runs.filter((x) => x.phase === "running" || x.phase === "paused").length;
    const queued = runs.filter((x) => x.phase === "queued").length;
    const bestScore = Math.max(-Infinity, ...(s.models || []).map((m) => (num(m.eval_score) ? m.eval_score : -Infinity)));
    const val = [r?.name, r?.dof, S.exps.length, active, queued, (s.models || []).length, Number.isFinite(bestScore) ? bestScore : null];
    if (!changed("ovHero", val)) return;
    const head = r
      ? `<div><div class="heroTitleRow"><h1>${esc(r.title || r.name)}</h1><button id="openOnboardBtn" type="button" class="btnSm">导入机器人</button></div><small class="mono">${esc(r.name)}${r.description ? " · " + esc(r.description) : ""}</small></div>`
      : `<div><div class="heroTitleRow"><h1>正在加载…</h1><button id="openOnboardBtn" type="button" class="btnSm">导入机器人</button></div></div>`;
    $("overviewHero").innerHTML = head + facts([
      ["自由度 / 控制频率", r ? `${r.dof}-DOF · ${r.control_hz ?? "—"} Hz` : "—"],
      ["已注册课程", S.exps.length || (s.experiments || []).length],
      ["活跃 / 排队", `${active} / ${queued}`],
      ["已登记模型", (s.models || []).length],
      ["最高物理评分", Number.isFinite(bestScore) ? fmtNum(bestScore, 2) : "—"],
    ]);
    if ($("openOnboardBtn")) $("openOnboardBtn").onclick = () => openOnboardModal();
  }

  function renderResources() {
    const s = S.state;
    const g = s.telemetry?.gpu || {}, ram = s.telemetry?.ram || {}, disk = s.telemetry?.disk || {};
    $("resourceTime").textContent = when(s.time);
    const gpuModel = $("gpuModelLine");
    if (gpuModel) {
      const gname = String(g.name || "").trim();
      const hasName = Boolean(g.available && gname && gname.toLowerCase() !== "unavailable");
      gpuModel.textContent = hasName ? gname : "";
      gpuModel.hidden = !hasName;
    }
    const rows = [
      ["GPU 计算利用率", g.util, 100, `${g.util ?? "—"}%${g.pstate ? " (" + g.pstate + ")" : ""}`],
      ["GPU 显存", g.vram_used_mib, g.vram_total_mib, `${asGiB(g.vram_used_mib)} / ${asGiB(g.vram_total_mib)}`],
      [ram.cgroup_limited ? "容器内存配额" : "系统内存", ram.used_mib, ram.total_mib, `${asGiB(ram.used_mib)} / ${asGiB(ram.total_mib)}`],
      ["数据盘已用", disk.used_gb, disk.total_gb, `剩余 ${disk.free_gb ?? "—"} GiB`],
    ];
    $("resourceRows").innerHTML = rows.map(([t, v, mx, hint]) => {
      const ok = num(v) && num(mx) && mx > 0;
      const hot = ok && v / mx > 0.85;
      return `<div><div class="row"><span>${esc(t)}</span><b>${ok ? esc(hint) : "暂不可用"}</b></div>${ok ? `<progress max="${mx}" value="${v}" class="${hot ? "hot" : ""}" aria-label="${esc(t)}"></progress>` : ""}</div>`;
    }).join("") + `<div class="row fs12 mt8"><span class="muted">温度 ${g.temp_c ?? "—"}°C · 功耗 ${g.power_w ?? "—"} / ${g.power_limit_w ?? "—"} W</span></div>`;
    if (changed("slots", s.worker)) slotBar($("workerSlotBar"));
  }

  function pickFocus() {
    const runs = S.state?.runs || [];
    return (
      runs.find((r) => r.phase === "running" || r.phase === "paused") ||
      runs.find((r) => r.phase === "queued") ||
      runs.find((r) => r.mode === "run") ||
      runs[0] ||
      null
    );
  }

  function controlsHtml(r) {
    const b = (act, label, cls = "") => `<button type="button" class="${cls}" data-ctrl="${act}" data-run="${esc(r.id)}">${label}</button>`;
    if (r.phase === "queued") return b("cancel", "✕ 取消排队", "bad");
    if (r.phase === "running") return b("pause", "⏸ 暂停") + b("save_stop", "💾 安全保存停止") + b("stop", "■ 强停", "bad");
    if (r.phase === "paused") return b("resume", "▶ 恢复", "primary") + b("save_stop", "💾 安全保存停止") + b("stop", "■ 强停", "bad");
    return "";
  }

  function bindControls(node) {
    node.querySelectorAll("[data-ctrl]").forEach((btn) => {
      btn.onclick = () => sendControl(btn.dataset.run, btn.dataset.ctrl);
    });
  }

  async function sendControl(runId, action) {
    try {
      const res = await api(`/api/runs/${encodeURIComponent(runId)}/control`, { method: "POST", body: { action } });
      notice(`已发送 [${action}] → ${runId}（${phaseText(res.phase)}）`);
      S.sig = {};
      await refresh();
      if (S.selectedRun === runId && S.tab === "jobs") loadDetail(runId, true);
    } catch (e) { fail("控制指令失败：" + e.message); }
  }

  function renderFocus() {
    const r = pickFocus();
    S.focusRun = r ? r.id : null;
    if (!r) {
      $("focusLabel").textContent = "当前任务";
      $("focusName").textContent = "暂无运行记录";
      $("focusPhase").textContent = "";
      $("focusPhase").className = "tag";
      $("focusStats").innerHTML = '<p class="muted">暂无运行。</p>';
      $("focusProgress").hidden = true;
      $("focusInfo").textContent = "";
      $("focusControls").innerHTML = "";
      return;
    }
    const live = r.live || {};
    const active = ["running", "paused"].includes(r.phase);
    $("focusLabel").textContent = active ? "当前活跃任务" : r.phase === "queued" ? "排队任务" : "最近训练任务";
    $("focusName").textContent = `${modeText(r.mode)} · ${r.exp_id}`;
    $("focusPhase").textContent = phaseText(r.phase);
    $("focusPhase").className = "tag " + tagCls(r.phase);
    $("focusStats").innerHTML = facts([
      ["迭代进度", num(live.iteration) ? `${live.iteration} / ${live.total_iters ?? "—"}` : "—"],
      ["回合回报", fmtNum(live.mean_return, 2)],
      ["吞吐 (步/秒)", num(live.fps) ? Math.round(live.fps).toLocaleString() : "—"],
      [num(r.eval_score) ? "物理评分" : "已用时", num(r.eval_score) ? fmtNum(r.eval_score, 2) : dur(live.elapsed_s)],
    ]);
    const pr = $("focusProgress");
    if (num(live.progress)) { pr.hidden = false; pr.max = 1; pr.value = Math.min(1, live.progress); } else pr.hidden = true;
    $("focusInfo").textContent = `${r.id} · ${when(r.created_at)}${r.tag ? " · " + r.tag : ""}${r.error ? " · " + r.error : ""}`;
    const ctr = $("focusControls");
    ctr.innerHTML = controlsHtml(r);
    bindControls(ctr);
  }

  async function refreshOverviewChart() {
    if (!S.ovChart && window.RLCharts) {
      S.ovChart = window.RLCharts.mount($("ovChartMount"), {
        mode: "single",
        allowGrid: false,
        defaultMetric: "ep_return_mean",
        defaultSmooth: 0.6,
        height: 235,
      });
    }
    const rid = S.focusRun;
    if (!rid || !S.ovChart) return;
    const run = (S.state?.runs || []).find((r) => r.id === rid);
    const active = run && ["running", "paused"].includes(run.phase);
    const stale = Date.now() - S.focusFetchedAt > (active ? 4000 : 45000);
    if (!S.focusHist || S.focusHist.id !== rid || stale) {
      try {
        const d = await api(`/api/runs/${encodeURIComponent(rid)}?log_tail=512`);
        S.focusHist = { id: rid, exp: d.run.exp_id, history: d.history || [] };
        S.focusFetchedAt = Date.now();
        $("ovCurveSource").textContent = `${rid} · ${d.run.exp_id}`;
        S.ovChart.setData([{ id: rid, label: `${rid} (${d.run.exp_id})`, history: S.focusHist.history }]);
      } catch (_e) { /* ignore */ }
    }
  }

  function renderRunFeed() {
    const runs = (S.state?.runs || []).slice(0, 12);
    if (!changed("feed", runs.map((r) => [r.id, r.phase, r.eval_score, r.live?.iteration]))) return;
    $("runFeed").innerHTML = runs.length ? runs.map((r) => `
      <button type="button" data-run="${esc(r.id)}" title="${esc(r.id)} · ${esc(r.exp_id)}">
        <span><b>${esc(modeText(r.mode))} · ${esc(r.exp_id)}</b><small>${esc(r.id)} · ${when(r.created_at)}${num(r.eval_score) ? " · 评分 " + fmtNum(r.eval_score, 1) : ""}</small></span>
        <span class="tag ${tagCls(r.phase)}">${phaseText(r.phase)}</span>
      </button>
    `).join("") : '<p class="muted">暂无运行记录</p>';
    $("runFeed").querySelectorAll("[data-run]").forEach((b) => { b.onclick = () => openRun(b.dataset.run); });
  }

  function renderOverviewTab() {
    if (!S.state) return;
    renderOverviewHero();
    renderResources();
    renderFocus();
    renderRunFeed();
    refreshOverviewChart();
  }

  // ------------------------------------------------------------------ TAB 2: 代码开发 (code)
  function firstTreeFile() {
    const groups = S.tree?.groups || [];
    for (const g of groups) {
      if (g.files && g.files.length) return g.files[0].rel_path;
    }
    return null;
  }

  function normalizeResearchRel(rawPath) {
    let p = String(rawPath || "").trim();
    if (!p) return "";
    const rdir = instanceMeta().container_research_dir.replace(/\/+$/, "") + "/";
    if (p.startsWith(rdir)) p = p.slice(rdir.length);
    else if (p.startsWith(RESEARCH + "/")) p = p.slice(RESEARCH.length + 1);
    return p.replace(/^\/+/, "");
  }

  async function loadTree(force = false) {
    if (!force && S.tree) { renderModuleTree(); return; }
    try {
      S.tree = await api("/api/tree");
      if (S.tree.git) { S.git = S.tree.git; S.gitAt = Date.now(); }
      renderModuleTree();
      renderGitPanels();
      if (S.codeMode === "quick" && !S.codeFile) {
        const firstSpec = firstTreeFile();
        if (firstSpec) openSourceFile(firstSpec);
      }
    } catch (e) {
      if ($("codeModuleTree")) $("codeModuleTree").innerHTML = `<p class="warnBox">加载文件树失败：${esc(e.message)}</p>`;
    }
  }

  function setCodeSidebar(open) {
    S.codeSidebarOpen = !!open;
    if ($("codeSidebar")) $("codeSidebar").hidden = !S.codeSidebarOpen;
    if ($("codeSidebarToggle")) $("codeSidebarToggle").classList.toggle("activeToggle", S.codeSidebarOpen);
  }

  function setCodeTopDrawer(name) {
    // Toggle off if clicking already-open drawer, else switch cleanly
    S.codeTopDrawer = name || null;
    const isGit = S.codeTopDrawer === "git";
    const isTools = S.codeTopDrawer === "tools";
    if ($("codeGitDrawer")) $("codeGitDrawer").hidden = !isGit;
    if ($("codeToolsDrawer")) $("codeToolsDrawer").hidden = !isTools;
    if ($("codeToolsDrawerBtn")) {
      $("codeToolsDrawerBtn").classList.toggle("activeToggle", isTools);
      $("codeToolsDrawerBtn").setAttribute("aria-expanded", isTools ? "true" : "false");
      $("codeToolsDrawerBtn").textContent = isTools ? "本地接入 ▴" : "本地接入 ▾";
    }
    if (isTools && $("codeSmokeExpWrap")) {
      $("codeSmokeExpWrap").hidden = S.exps.length <= 1;
    }
    if (isGit) loadGit(false);
    syncCodeWorkspaceLayout();
  }

  function courseKindLabel(c) {
    if (c.has_custom_loop || c.template_kind === "custom_loop") return { text: "显式循环", cls: "running" };
    if (c.template_kind === "derive") return { text: "派生", cls: "queued" };
    return { text: "标准平地", cls: "" };
  }

  async function loadCourses(force = false) {
    try {
      const res = await api(`/api/courses${force ? "?refresh=1" : ""}`);
      S.courses = res.courses || [];
      S.coursesLoaded = true;
      if ($("codeCoursesBadge")) $("codeCoursesBadge").textContent = String(S.courses.length);
      if ($("codeCoursesCount")) $("codeCoursesCount").textContent = `(${S.courses.length})`;
      if ($("codeCoursesRobot")) {
        $("codeCoursesRobot").textContent = res.robot || "";
        $("codeCoursesRobot").hidden = !res.robot;
      }
      renderCoursesDrawer();
      renderCodeQuickJump();
    } catch (e) {
      if ($("codeCoursesGrid")) $("codeCoursesGrid").innerHTML = `<p class="warnBox m0">加载课程失败：${esc(e.message)}</p>`;
    }
  }

  function renderCoursesDrawer() {
    const grid = $("codeCoursesGrid");
    if (!grid) return;
    if (!S.courses.length) {
      grid.innerHTML = '<p class="muted m0">当前机器人暂无课程，点击右上角「＋ 新建课程」快速生成。</p>';
      return;
    }
    grid.innerHTML = S.courses.map((c) => {
      const kb = courseKindLabel(c);
      const scoreTxt = num(c.best_score) ? `最高 ${fmtNum(c.best_score, 1)}` : "暂无评分";
      return `<div class="courseCard" data-cid="${esc(c.id)}">
        <div class="courseCardTop">
          <span class="courseCardTitle" title="${esc(c.title || c.id)}">${esc(c.title || c.id)}</span>
          <span class="tag ${kb.cls}">${kb.text}</span>
        </div>
        <div class="courseCardSub">
          <span class="mono" title="${esc(c.id)}">${esc(c.id)}</span>
          <span>${c.run_count || 0} 次运行 · ${scoreTxt}</span>
          <span>${c.num_envs ?? "—"} env × ${c.total_iters ?? "—"}</span>
        </div>
        <div class="courseCardActs">
          ${c.is_package && c.course_files ? `<button type="button" class="btnSm" data-c-edit="${esc(c.course_files.config || c.rel_path)}" title="核心参数 config.py">参数</button><button type="button" class="btnSm" data-c-edit="${esc(c.course_files.scene || c.course_files.terrain || c.rel_path)}" title="场景配置 scene.py">场景</button><button type="button" class="btnSm" data-c-edit="${esc(c.course_files.rewards || c.rel_path)}" title="奖励权重与公式 rewards.py">奖励</button><button type="button" class="btnSm" data-c-edit="${esc(c.course_files.terminations || c.rel_path)}" title="终止条件 terminations.py">终止</button><button type="button" class="btnSm" data-c-edit="${esc(c.course_files.env || c.rel_path)}" title="环境总装 env.py">环境</button>` : `<button type="button" class="btnSm" data-c-edit="${esc(c.rel_path || `experiments/${c.id}.py`)}">编辑源码</button>`}
          <button type="button" class="btnSm" data-c-smoke="${esc(c.id)}">⚡ 冒烟</button>
          <button type="button" class="btnSm primary" data-c-launch="${esc(c.id)}">🚀 训练</button>
          <button type="button" class="btnSm" data-c-derive="${esc(c.id)}">派生</button>
          <button type="button" class="btnSm cDelBtn" data-c-del="${esc(c.id)}" ${c.deletable ? "" : 'disabled title="至少保留 1 个课程"'}>删除</button>
        </div>
      </div>`;
    }).join("");

    grid.querySelectorAll("[data-c-edit]").forEach((b) => {
      b.onclick = () => {
        jumpToCodeFile(b.dataset.cEdit);
      };
    });
    grid.querySelectorAll("[data-c-smoke]").forEach((b) => {
      b.onclick = () => runInlineDevSmoke(b.dataset.cSmoke);
    });
    grid.querySelectorAll("[data-c-launch]").forEach((b) => {
      b.onclick = () => {
        const cid = b.dataset.cLaunch;
        if (S.expMap[cid]) selectEntry(cid);
        show("launch");
      };
    });
    grid.querySelectorAll("[data-c-derive]").forEach((b) => {
      b.onclick = () => openCourseModal({ mode: "derive", sourceId: b.dataset.cDerive });
    });
    grid.querySelectorAll("[data-c-del]").forEach((b) => {
      b.onclick = () => deleteCourse(b.dataset.cDel);
    });
  }

  const COURSE_ID_RE = /^[a-z][a-z0-9_]{2,40}$/;

  function openCourseModal(opts = {}) {
    S.cmOpen = true;
    const defaultMode = opts.mode || (S.courses.length || S.exps.length ? "derive" : "flat_standard");
    const courses = S.courses.length ? S.courses : S.exps;
    if ($("cmRobotBadge")) $("cmRobotBadge").textContent = S.robot?.name || S.state?.robot?.name || "";
    if ($("cmSourceSel")) {
      fillSelect($("cmSourceSel"), courses.map((c) => [c.id, `${c.title || c.id} (${c.id})`]));
      const src = opts.sourceId || S.entry || courses[0]?.id || "";
      if (src && [...$("cmSourceSel").options].some((o) => o.value === src)) $("cmSourceSel").value = src;
    }
    $("cmCourseId").value = opts.courseId || "";
    $("cmTitle").value = opts.title || "";
    $("cmDesc").value = opts.description || "";
    $("cmEnableDr").checked = false;
    $("cmEnableCurr").checked = false;
    $("cmControlMode").value = "default";
    $("cmError").hidden = true;
    setCourseModalMode(defaultMode);
    validateCourseIdInput();
    $("courseBackdrop").hidden = false;
    $("courseModal").hidden = false;
    setTimeout(() => $("cmCourseId").focus(), 40);
  }

  function closeCourseModal() {
    S.cmOpen = false;
    $("courseBackdrop").hidden = true;
    $("courseModal").hidden = true;
  }

  function setCourseModalMode(mode) {
    S.cmMode = mode || "derive";
    $("cmModeTabs").querySelectorAll("[data-cmode]").forEach((b) => {
      b.classList.toggle("active", b.dataset.cmode === S.cmMode);
    });
    const isDerive = S.cmMode === "derive";
    $("cmDeriveBox").hidden = !isDerive;
    $("cmTemplateBox").hidden = isDerive;
    if (!isDerive && $("cmTemplateHint")) {
      $("cmTemplateHint").textContent = S.cmMode === "custom_loop"
        ? "独立课程包（config / scene / rewards / terminations / env / train），自动接通机器人 5 个固定入口"
        : "标准空白课程包（config · scene · rewards · terminations · env），自动接通机器人 5 个固定入口";
    }
  }

  function validateCourseIdInput() {
    const raw = ($("cmCourseId")?.value || "").trim();
    const hint = $("cmIdHint");
    if (!hint) return false;
    if (!raw) {
      hint.className = "cmIdHint muted";
      hint.textContent = "长度 3–41，需以小写字母开头，将生成 experiments/<id>.py";
      return false;
    }
    if (!COURSE_ID_RE.test(raw) || raw === "_common" || raw === "__init__") {
      hint.className = "cmIdHint err";
      hint.textContent = "仅支持小写字母、数字和下划线，须以字母开头（3–41 字符）";
      return false;
    }
    const existing = new Set([...S.courses.map((c) => c.id), ...S.exps.map((e) => e.id)]);
    if (existing.has(raw)) {
      hint.className = "cmIdHint err";
      hint.textContent = `课程 ID "${raw}" 已存在，请更换名称`;
      return false;
    }
    hint.className = "cmIdHint ok";
    hint.textContent = `✓ 将生成独立课程包 experiments/${raw}/ (config · scene · rewards · terminations · env)`;
    return true;
  }

  async function submitCreateCourse(afterAction) {
    if (S.cmSubmitting) return;
    const errEl = $("cmError");
    errEl.hidden = true;
    const courseId = ($("cmCourseId").value || "").trim();
    if (!validateCourseIdInput()) {
      errEl.hidden = false;
      errEl.textContent = "请先填写合法且未重复的课程 ID（如 flat_balance_v2）。";
      $("cmCourseId").focus();
      return;
    }
    const payload = {
      mode: S.cmMode,
      course_id: courseId,
      title: ($("cmTitle").value || "").trim() || undefined,
      description: ($("cmDesc").value || "").trim() || undefined,
    };
    if (S.cmMode === "derive") {
      payload.source_id = $("cmSourceSel").value;
      if (!payload.source_id) {
        errEl.hidden = false;
        errEl.textContent = "请选择派生源课程。";
        return;
      }
    } else {
      payload.enable_dr = $("cmEnableDr").checked;
      payload.enable_curriculum = $("cmEnableCurr").checked;
      payload.control_mode = $("cmControlMode").value || "default";
    }

    S.cmSubmitting = true;
    $("cmSubmitEdit").disabled = true;
    $("cmSubmitLaunch").disabled = true;
    try {
      const res = await api("/api/courses/create", { method: "POST", body: payload });
      await Promise.all([loadCourses(true), loadExperiments(true), loadTree(true), loadGit(true)]);
      closeCourseModal();
      notice(`已创建课程：${res.title || res.id} (${res.rel_path || `experiments/${res.id}.py`})`);
      if (afterAction === "launch") {
        if (S.expMap[res.id]) selectEntry(res.id);
        show("launch");
      } else {
        const rel = res.rel_path || `experiments/${res.id}.py`;
        jumpToCodeFile(rel);
      }
    } catch (e) {
      errEl.hidden = false;
      errEl.textContent = "创建课程失败：" + e.message;
    } finally {
      S.cmSubmitting = false;
      $("cmSubmitEdit").disabled = false;
      $("cmSubmitLaunch").disabled = false;
    }
  }

  async function deleteCourse(courseId) {
    const c = S.courses.find((x) => x.id === courseId) || S.expMap[courseId];
    if (!c) return;
    const canDel = c.deletable !== undefined ? !!c.deletable : (S.courses.length > 1 || S.exps.length > 1);
    if (!canDel) return fail("至少保留 1 个课程，无法删除。");
    if (!window.confirm(`确定删除课程「${c.title || c.id}」吗？\n\n仅删除 ${c.rel_path || `experiments/${c.id}.py`}，历史训练记录与模型不会被删除。`)) return;
    try {
      await api("/api/courses/delete", { method: "POST", body: { course_id: courseId } });
      const wasEditing = S.codeFile === (c.rel_path || `experiments/${courseId}.py`);
      if (wasEditing) {
        S.codeFile = null;
        S.codeLoadedFile = null;
        S.codeDirty = false;
      }
      await Promise.all([loadCourses(true), loadExperiments(true), loadTree(true), loadGit(true)]);
      if (S.entry === courseId && S.exps.length) selectEntry(S.exps[0].id);
      notice(`已删除课程：${courseId}`);
    } catch (e) {
      fail("删除课程失败：" + e.message);
    }
  }

  function renderModuleTree() {
    const tree = S.tree;
    if (!tree || !tree.groups || !$("codeModuleTree")) return;
    $("codeModuleTree").innerHTML = tree.groups.map((g, idx) => {
      const openAttr = g.collapsed === true ? "" : (g.collapsed === false || idx < 3 ? "open" : "");
      const files = [...(g.files || [])].sort((a, b) => (a.name === "__init__.py" ? 1 : 0) - (b.name === "__init__.py" ? 1 : 0));
      return `
      <details class="expGroup" data-group-id="${esc(g.id)}" ${openAttr}>
        <summary title="${esc(g.label)}"><span class="expGrpLbl">${esc(g.label)}</span><small>${files.length}</small>${g.id === "experiments" ? '<button type="button" class="expAddBtn" data-tree-new-course="1" title="新建课程">＋</button>' : ""}</summary>
        <div class="expFiles">
          ${files.length ? files.map((f) => {
            const label = g.id === "other_robots" && f.rel_path.startsWith("robots/")
              ? f.rel_path.replace(/^robots\//, "")
              : f.name;
            return `<button type="button" class="expFileBtn ${f.rel_path === S.codeFile ? "active" : ""} ${f.name === "__init__.py" ? "dimFile" : ""}" data-rel="${esc(f.rel_path)}" title="${esc(f.rel_path)}">
              <span class="mono">${esc(label)}</span>
              ${f.modified ? '<span class="modDot" title="工作区已修改">●</span>' : ""}
            </button>`;
          }).join("") : '<small class="muted" style="padding:4px 22px">（空）</small>'}
        </div>
      </details>`;
    }).join("");

    $("codeModuleTree").querySelectorAll("[data-tree-new-course]").forEach((b) => {
      b.onclick = (e) => {
        e.preventDefault();
        e.stopPropagation();
        openCourseModal({ mode: "flat_standard" });
      };
    });

    $("codeModuleTree").querySelectorAll("[data-rel]").forEach((b) => {
      b.onclick = () => {
        const rel = b.dataset.rel;
        if (S.codeMode === "vscode") {
          openFileInVsCode(rel);
        } else {
          openSourceFile(rel);
        }
      };
    });
  }

  function detectFileLang(relPath) {
    const p = String(relPath || "").toLowerCase();
    if (p.endsWith(".py")) return "Python";
    if (p.endsWith(".yaml") || p.endsWith(".yml")) return "YAML";
    if (p.endsWith(".json")) return "JSON";
    if (p.endsWith(".md")) return "Markdown";
    if (p.endsWith(".xml") || p.endsWith(".urdf")) return "XML / URDF";
    if (p.endsWith(".usda")) return "USD";
    return "Text";
  }

  function updateQuickEditorMeta() {
    const ta = $("quickEditorArea");
    const lnEl = $("quickLineNums");
    if (!ta) return;
    const val = ta.value || "";
    const lineCount = val ? val.split("\n").length : 1;
    if (lnEl && lnEl.dataset.lines !== String(lineCount)) {
      lnEl.dataset.lines = String(lineCount);
      const nums = new Array(lineCount);
      for (let i = 0; i < lineCount; i++) nums[i] = String(i + 1);
      lnEl.textContent = nums.join("\n");
    }
    if (lnEl) lnEl.scrollTop = ta.scrollTop;
    if ($("quickLineCount")) $("quickLineCount").textContent = `${lineCount} 行`;
    if ($("quickLangBadge")) $("quickLangBadge").textContent = detectFileLang(S.codeFile);
    updateQuickCursorPos();
  }

  function updateQuickCursorPos() {
    const ta = $("quickEditorArea");
    const el = $("quickCursorPos");
    if (!ta || !el) return;
    const pos = ta.selectionStart || 0;
    const before = (ta.value || "").slice(0, pos);
    const lastNl = before.lastIndexOf("\n");
    const ln = before.split("\n").length;
    const col = pos - lastNl;
    el.textContent = `Ln ${ln}, Col ${col}`;
  }

  function syncQuickDirtyUi() {
    if ($("codeDirtyBadge")) $("codeDirtyBadge").hidden = !S.codeDirty;
    if ($("quickSaveBtn")) $("quickSaveBtn").disabled = !S.codeDirty;
    if ($("quickReloadBtn")) $("quickReloadBtn").hidden = S.codeMode === "vscode" || !S.codeDirty;
  }

  async function openSourceFile(relPath) {
    if (S.codeDirty && S.codeFile && S.codeFile !== relPath) {
      if (!window.confirm(`当前文件 ${S.codeFile} 有未保存修改，确定放弃并切换吗？`)) return;
    }
    const prevFile = S.codeFile;
    const seq = (S._openFileSeq = (S._openFileSeq || 0) + 1);
    S.codeFile = relPath;
    $("codeActiveFile").textContent = relPath;
    $("codeActiveFile").title = relPath;
    renderModuleTree();
    const msg = $("quickSaveMsg");
    msg.hidden = true;
    try {
      const data = await api(`/api/source?path=${encodeURIComponent(relPath)}`);
      if (seq !== S._openFileSeq) return;
      S.codeFile = data.rel_path;
      S.codeLoadedFile = data.rel_path;
      S.codeOriginal = data.text;
      S.codeDirty = false;
      $("quickEditorArea").value = data.text;
      $("codeActiveFile").textContent = data.rel_path + (data.truncated ? "（只读）" : "");
      $("codeActiveFile").title = data.rel_path;
      $("quickEditorArea").readOnly = !!data.truncated;
      syncQuickDirtyUi();
      updateQuickEditorMeta();
      renderModuleTree();
      if (S.tab === "code") {
        try { history.replaceState(null, "", buildTabHash("code")); } catch (_e) { /* ignore */ }
      }
    } catch (e) {
      if (seq !== S._openFileSeq) return;
      S.codeFile = prevFile;
      if (prevFile) {
        $("codeActiveFile").textContent = prevFile;
        $("codeActiveFile").title = prevFile;
      }
      renderModuleTree();
      msg.hidden = false;
      msg.className = "saveBanner err";
      msg.textContent = "读取文件失败：" + e.message;
    }
  }

  async function saveQuickSource() {
    if (!S.codeFile) return;
    const content = $("quickEditorArea").value;
    const btn = $("quickSaveBtn");
    const msg = $("quickSaveMsg");
    btn.disabled = true;
    msg.hidden = false;
    msg.className = "saveBanner";
    msg.textContent = "正在校验语法并原子保存…";
    try {
      const res = await api("/api/source/save", {
        method: "POST",
        body: { path: S.codeFile, content },
      });
      S.codeOriginal = content;
      S.codeDirty = false;
      syncQuickDirtyUi();
      msg.className = "saveBanner ok";
      msg.textContent = `✓ 已保存 ${res.path}（${fmtBytes(res.bytes)}）`;
      if (res.git) { S.git = res.git; S.gitAt = Date.now(); }
      loadTree(true);
      loadExperiments(true);
      renderGitPanels();
      renderTopbar();
    } catch (e) {
      btn.disabled = false;
      msg.className = "saveBanner err";
      msg.textContent = `✗ 保存被拒绝：${e.message}`;
    }
  }

  function syncCodeModeDom() {
    const isVs = S.codeMode === "vscode";
    $("modeQuickBtn").classList.toggle("primary", !isVs);
    $("modeVscodeBtn").classList.toggle("primary", isVs);
    if ($("codeQuickJump")) $("codeQuickJump").hidden = !isVs;
    $("quickEditorPane").hidden = isVs;
    $("codeSidebarToggle").hidden = isVs;
    $("codeActiveFile").hidden = isVs;
    $("quickSaveBtn").hidden = isVs;
    $("quickReloadBtn").hidden = isVs || !S.codeDirty;
    $("codeDirtyBadge").hidden = isVs || !S.codeDirty;
    if ($("ideNewTab")) $("ideNewTab").hidden = !isVs;
    $("vscodeWrap").hidden = !isVs;
    if (!isVs) closeCodeDropMenus();
    setCodeSidebar(!isVs);
  }

  function syncCodeWorkspaceLayout() {
    const sec = $("code");
    if (!sec || sec.classList.contains("codeStandby")) return;
    if (!sec.classList.contains("codeFullscreen")) {
      const top = Math.max(80, Math.round(sec.getBoundingClientRect().top));
      sec.style.setProperty("--code-top-offset", `${top}px`);
    }
    if (S.codeMode === "vscode" && S.vscodeLoaded) {
      const fire = () => {
        try { $("vscodeFrame")?.contentWindow?.dispatchEvent(new Event("resize")); } catch (_e) { /* ignore */ }
      };
      requestAnimationFrame(() => requestAnimationFrame(fire));
      setTimeout(fire, 140);
    }
  }

  function setCodeMode(mode, opts = {}) {
    const isVs = mode === "vscode";
    if (isVs && S.codeMode !== "vscode" && S.codeDirty) {
      if (!window.confirm(`当前文件 ${S.codeFile} 有未保存修改，切换到 VS Code 将读取磁盘旧版本，确定继续吗？`)) return;
    }
    S.codeMode = isVs ? "vscode" : "quick";
    syncCodeModeDom();
    syncCodeWorkspaceLayout();
    if (isVs) {
      if (S.codeFile && S.vscodeFile !== S.codeFile) {
        openFileInVsCode(S.codeFile, { silent: true });
      } else {
        ensureVsCodeLoaded();
      }
    } else if (!opts.skipReload) {
      if (S.codeFile && S.codeLoadedFile !== S.codeFile) {
        openSourceFile(S.codeFile);
      } else if (!S.codeFile) {
        const firstSpec = firstTreeFile();
        if (firstSpec) openSourceFile(firstSpec);
        else loadTree(false);
      } else {
        updateQuickEditorMeta();
      }
    }
  }

  function instanceMeta() {
    const inst = S.state?.instance || {};
    return {
      container: inst.container || "",
      ssh_host: inst.ssh_host || location.hostname || "localhost",
      host_research_dir: inst.host_research_dir || RESEARCH,
      container_research_dir: inst.container_research_dir || RESEARCH,
      workspace_file: inst.workspace_file || "/workspace/v3/data/code-server-data/research.code-workspace",
    };
  }

  function codeWorkspaceUrl() {
    const wsPath = S.codeWorkspace?.workspace_path || instanceMeta().workspace_file;
    return `/code/?workspace=${encodeURIComponent(wsPath)}`;
  }

  function ensureVsCodeLoaded(forceReload = false) {
    const f = $("vscodeFrame");
    if (!f) return;
    if (S.vscodeLoaded && !forceReload) return;
    const url = codeWorkspaceUrl();
    if (forceReload) {
      f.src = "about:blank";
      requestAnimationFrame(() => { f.src = url; });
    } else {
      f.src = url;
    }
    S.vscodeLoaded = true;
  }

  const DEFAULT_CORE_REFS = [
    { path: "core/obs_pipeline.py", name: "obs_pipeline.py", label: "观测管道", category: "core" },
    { path: "core/control_pipeline.py", name: "control_pipeline.py", label: "控制器与映射", category: "core" },
    { path: "core/sensors.py", name: "sensors.py", label: "内置传感器", category: "core" },
    { path: "core/dr_pipeline.py", name: "dr_pipeline.py", label: "域随机化", category: "core" },
    { path: "core/curriculum.py", name: "curriculum.py", label: "课程学习", category: "core" },
    { path: "core/task_env.py", name: "task_env.py", label: "环境与场景钩子", category: "core" },
    { path: "tasks/rewards.py", name: "rewards.py", label: "内置奖励积木", category: "tasks" },
    { path: "tasks/terminations.py", name: "terminations.py", label: "内置终止积木", category: "tasks" },
    { path: "tasks/commands.py", name: "commands.py", label: "内置指令采样", category: "tasks" },
    { path: "tasks/terrains.py", name: "terrains.py", label: "内置地形基类", category: "tasks" },
    { path: "eval/suite.py", name: "suite.py", label: "统一评估", category: "eval" },
    { path: "eval/sim2sim.py", name: "sim2sim.py", label: "MuJoCo Sim2Sim", category: "eval" },
  ];

  function closeCodeDropMenus() {
    S.codeDropOpen = null;
    for (const [menuId, btnId] of [
      ["qjCourseMenu", "qjCourseBtn"],
      ["qjTaskMenu", "qjTaskBtn"],
      ["qjCoreMenu", "qjCoreBtn"],
    ]) {
      if ($(menuId)) $(menuId).hidden = true;
      if ($(btnId)) {
        $(btnId).setAttribute("aria-expanded", "false");
        $(btnId).classList.remove("open");
      }
    }
  }

  function setCodeDropMenu(which) {
    const next = S.codeDropOpen === which ? null : which;
    closeCodeDropMenus();
    if (!next) return;
    S.codeDropOpen = next;
    const map = {
      course: ["qjCourseMenu", "qjCourseBtn"],
      task: ["qjTaskMenu", "qjTaskBtn"],
      core: ["qjCoreMenu", "qjCoreBtn"],
    };
    const pair = map[next];
    if (!pair) return;
    const [menuId, btnId] = pair;
    renderCodeQuickJump();
    if ($(menuId)) $(menuId).hidden = false;
    if ($(btnId)) {
      $(btnId).setAttribute("aria-expanded", "true");
      $(btnId).classList.add("open");
    }
  }

  function renderCodeQuickJump() {
    const unlocked = !!S.codeWorkspace?.show_core;
    const coreBtn = $("qjCoreBtn");
    if (coreBtn) {
      coreBtn.textContent = unlocked ? "🔓 内核 ▾" : "🔒 内核 ▾";
      coreBtn.classList.toggle("coreUnlocked", unlocked);
      coreBtn.title = unlocked
        ? "平台内核已展开且可编辑；点击查看内核文件或恢复只读保护"
        : "点击只读查阅平台底层引擎源码，或解锁展开平台内核";
      coreBtn.disabled = !!S.codeWorkspaceToggling;
    }

    const robotName = S.robot?.name || S.state?.robot?.name || S.codeWorkspace?.robot || "";
    const rfMap = new Map((S.codeWorkspace?.robot_files || []).map((rf) => [rf.name, rf]));
    document.querySelectorAll("[data-qj-robot-file]").forEach((btn) => {
      const fname = btn.dataset.qjRobotFile;
      const info = rfMap.get(fname);
      const exists = info ? info.exists !== false : true;
      btn.disabled = !robotName || !exists;
      btn.title = robotName
        ? (exists ? `在 VS Code 中打开 robots/${robotName}/${fname}` : `当前机器人尚未生成 ${fname}`)
        : "尚未激活机器人";
    });

    // 1) 课程 ▾ menu (5+1 Course Packages: 参数 / 场景 / 奖励 / 终止 / 环境 / 循环)
    const courseMenu = $("qjCourseMenu");
    if (courseMenu) {
      const list = S.courses.length ? S.courses : S.exps;
      const itemsHtml = list.length
        ? list.map((c) => {
            const cfiles = c.course_files || {};
            const isPkg = Boolean(c.is_package && Object.keys(cfiles).length);
            const sub = c.title && c.title !== c.id ? c.title : "";
            if (isPkg) {
              const scenePath = cfiles.scene || cfiles.terrain;
              const pills = [
                cfiles.config ? `<button type="button" class="qjMiniPill" data-qj-file="${esc(cfiles.config)}" title="${esc(cfiles.config)}">参数</button>` : "",
                scenePath ? `<button type="button" class="qjMiniPill" data-qj-file="${esc(scenePath)}" title="${esc(scenePath)}">${cfiles.scene ? "场景" : "地形"}</button>` : "",
                cfiles.rewards ? `<button type="button" class="qjMiniPill" data-qj-file="${esc(cfiles.rewards)}" title="${esc(cfiles.rewards)}">奖励</button>` : "",
                cfiles.terminations ? `<button type="button" class="qjMiniPill" data-qj-file="${esc(cfiles.terminations)}" title="${esc(cfiles.terminations)}">终止</button>` : "",
                cfiles.env ? `<button type="button" class="qjMiniPill" data-qj-file="${esc(cfiles.env)}" title="${esc(cfiles.env)}">环境</button>` : "",
                cfiles.train ? `<button type="button" class="qjMiniPill" data-qj-file="${esc(cfiles.train)}" title="${esc(cfiles.train)}">循环</button>` : "",
              ].filter(Boolean).join("");
              return `<div class="qjCourseRow">
                <div class="qjCourseMeta" title="${esc(c.package_rel || c.id)}">
                  <span class="qjCourseName mono">${esc(c.id)}</span>
                  ${sub ? `<span class="qjCourseSub">${esc(sub)}</span>` : ""}
                </div>
                <div class="qjCoursePills">${pills}</div>
              </div>`;
            }
            const rel = c.rel_path || `experiments/${c.id}.py`;
            const fname = rel.split("/").pop();
            return `<button type="button" class="codeDropItem" role="menuitem" data-qj-file="${esc(rel)}" title="${esc(rel)}"><span class="mono">${esc(fname)}</span>${sub ? `<small>${esc(sub)}</small>` : ""}</button>`;
          }).join("")
        : '<div class="muted fs12" style="padding:5px 9px">暂无课程包</div>';
      courseMenu.innerHTML =
        '<div class="codeDropHeader"><span>当前机器人课程包</span><span class="codeDropBadge ok">' + list.length + '</span></div>' +
        itemsHtml +
        '<div class="codeDropSep" role="separator"></div>' +
        '<button type="button" class="codeDropItem accent" role="menuitem" data-qj-new-course="1"><span>＋ 新建空白 / 派生课程包</span></button>' +
        '<button type="button" class="codeDropItem" role="menuitem" data-qj-manage-courses="1"><span>管理课程 →</span></button>';
      courseMenu.querySelectorAll("[data-qj-file]").forEach((b) => {
        b.onclick = (e) => {
          e.stopPropagation();
          closeCodeDropMenus();
          openFileInVsCode(b.dataset.qjFile);
        };
      });
      const newBtn = courseMenu.querySelector("[data-qj-new-course]");
      if (newBtn) {
        newBtn.onclick = (e) => {
          e.stopPropagation();
          closeCodeDropMenus();
          openCourseModal();
        };
      }
      const mgBtn = courseMenu.querySelector("[data-qj-manage-courses]");
      if (mgBtn) {
        mgBtn.onclick = (e) => {
          e.stopPropagation();
          closeCodeDropMenus();
          show("launch");
        };
      }
    }

    // 2) 算法/工作区 ▾ menu (user algos + user workspace; tasks/ moved to 🔒 内核 ▾)
    const taskMenu = $("qjTaskMenu");
    if (taskMenu) {
      const wsFiles = S.codeWorkspace?.workspace_files || [];
      const wsItems = wsFiles.length
        ? wsFiles.slice(0, 8).map((f) =>
            `<button type="button" class="codeDropItem" role="menuitem" data-qj-file="${esc(f.path)}" title="${esc(f.path)}"><span class="mono">${esc(f.name)}</span><small>workspace</small></button>`
          ).join("")
        : '<button type="button" class="codeDropItem" role="menuitem" data-qj-file="workspace/README.md"><span class="mono">workspace/README.md</span><small>使用说明</small></button>';
      taskMenu.innerHTML =
        '<div class="codeDropHeader"><span>RL 算法与网络</span></div>' +
        '<button type="button" class="codeDropItem" role="menuitem" data-qj-file="algos/networks.py"><span class="mono">networks.py</span><small>策略网络</small></button>' +
        '<button type="button" class="codeDropItem" role="menuitem" data-qj-file="algos/ppo.py"><span class="mono">ppo.py</span><small>PPO 算法</small></button>' +
        '<button type="button" class="codeDropItem" role="menuitem" data-qj-file="algos/distill.py"><span class="mono">distill.py</span><small>师生蒸馏</small></button>' +
        '<button type="button" class="codeDropItem" role="menuitem" data-qj-file="algos/base.py"><span class="mono">base.py</span><small>算法基类</small></button>' +
        '<div class="codeDropSep" role="separator"></div>' +
        '<div class="codeDropHeader"><span>我的工作区 (workspace)</span></div>' +
        wsItems;
      taskMenu.querySelectorAll("[data-qj-file]").forEach((b) => {
        b.onclick = (e) => {
          e.stopPropagation();
          closeCodeDropMenus();
          openFileInVsCode(b.dataset.qjFile);
        };
      });
    }

    // 3) 🔒/🔓 内核 ▾ menu (core engine + built-in tasks library + eval/sim2sim + live unlock toggle)
    const coreMenu = $("qjCoreMenu");
    if (coreMenu) {
      const refs = (S.codeWorkspace?.core_refs && S.codeWorkspace.core_refs.length) ? S.codeWorkspace.core_refs : DEFAULT_CORE_REFS;
      const modeBadge = unlocked
        ? '<span class="codeDropBadge unlocked">可编辑</span>'
        : '<span class="codeDropBadge">只读参考</span>';
      const renderCat = (cat, title) => {
        const items = refs.filter((r) => r.category === cat);
        if (!items.length) return "";
        return `<div class="codeDropHeader"><span>${title}</span>${cat === "core" ? modeBadge : ""}</div>` +
          items.map((ref) =>
            `<button type="button" class="codeDropItem" role="menuitem" data-qj-core-file="${esc(ref.path)}" title="${esc(ref.path)}"><span class="codeDropLbl">${esc(ref.label)}</span><small class="mono">${esc(ref.path)}</small></button>`
          ).join("");
      };
      const toggleBtn = unlocked
        ? `<button type="button" class="codeDropItem warnItem" role="menuitem" data-qj-toggle-core="1" ${S.codeWorkspaceToggling ? "disabled" : ""}><span>🔒 恢复内核只读并隐藏</span></button>`
        : `<button type="button" class="codeDropItem accent" role="menuitem" data-qj-toggle-core="1" ${S.codeWorkspaceToggling ? "disabled" : ""}><span>🔓 解锁并展开平台内核</span></button>`;
      coreMenu.innerHTML =
        renderCat("core", "核心引擎 (core)") +
        '<div class="codeDropSep" role="separator"></div>' +
        renderCat("tasks", "内置积木库 (tasks)") +
        '<div class="codeDropSep" role="separator"></div>' +
        renderCat("eval", "评估与仿真 (eval)") +
        '<div class="codeDropSep" role="separator"></div>' +
        toggleBtn;

      coreMenu.querySelectorAll("[data-qj-core-file]").forEach((b) => {
        b.onclick = (e) => {
          e.stopPropagation();
          closeCodeDropMenus();
          openFileInVsCode(b.dataset.qjCoreFile);
        };
      });
      const tg = coreMenu.querySelector("[data-qj-toggle-core]");
      if (tg) {
        tg.onclick = (e) => {
          e.stopPropagation();
          toggleCoreWorkspace();
        };
      }
    }

    if ($("ideNewTab")) $("ideNewTab").href = codeWorkspaceUrl();
  }

  async function loadCodeWorkspace() {
    try {
      const ws = await api("/api/code/workspace");
      if (ws && ws.ok) {
        S.codeWorkspace = ws;
        renderCodeQuickJump();
      }
    } catch (_e) { /* keep defaults */ }
  }

  function hasCoreRootInVsCode() {
    try {
      const doc = $("vscodeFrame")?.contentDocument;
      if (!doc) return null;
      const rows = [...doc.querySelectorAll('.explorer-folders-view .monaco-list-row[aria-level="1"]')];
      if (!rows.length) return null;
      return rows.some((r) => {
        const txt = (r.getAttribute("aria-label") || r.textContent || "");
        return txt.includes("(core)") || txt.includes("(eval)");
      });
    } catch (_e) {
      return null;
    }
  }

  async function toggleCoreWorkspace() {
    if (S.codeWorkspaceToggling) return;
    closeCodeDropMenus();
    const targetShowCore = !S.codeWorkspace?.show_core;
    S.codeWorkspaceToggling = true;
    renderCodeQuickJump();
    try {
      const ws = await api("/api/code/workspace", {
        method: "POST",
        body: { show_core: targetShowCore },
      });
      if (ws && ws.ok) {
        S.codeWorkspace = ws;
        notice(
          ws.show_core
            ? "已解锁并展开平台内核（core / tasks / eval 已显示并可编辑）"
            : "已恢复平台内核只读并隐藏（仅保留 4 个用户目录）"
        );
        // Check if running VS Code picks up .code-workspace folder changes live; fallback reload only if needed
        if (S.codeMode === "vscode" && S.vscodeLoaded) {
          let matchedLive = false;
          for (let i = 0; i < 8; i++) {
            await new Promise((r) => setTimeout(r, 250));
            const hasCore = hasCoreRootInVsCode();
            if (hasCore === !!ws.show_core) {
              matchedLive = true;
              break;
            }
          }
          if (!matchedLive) {
            const reopen = S.codeFile;
            S.vscodeLoaded = false;
            if (reopen) {
              openFileInVsCode(reopen, { silent: true });
            } else {
              ensureVsCodeLoaded(true);
            }
          }
        }
      }
    } catch (e) {
      fail("切换工作区模式失败：" + e.message);
    } finally {
      S.codeWorkspaceToggling = false;
      renderCodeQuickJump();
    }
  }

  function vscodeHasTab(baseName) {
    try {
      const doc = $("vscodeFrame")?.contentDocument;
      if (!doc) return false;
      const tabs = doc.querySelectorAll(".tabs-container .tab .label-name, .tabs-container .tab");
      for (const el of tabs) {
        if ((el.textContent || "").trim() === baseName) return true;
      }
    } catch (_e) { /* cross-origin */ }
    return false;
  }

  function vscodeWorkbenchReady() {
    try {
      const doc = $("vscodeFrame")?.contentDocument;
      if (!doc || !doc.title || !doc.title.includes("code-server")) return false;
      return Boolean(doc.querySelector(".monaco-workbench .part.editor .editor-group-container"));
    } catch (_e) {
      return false;
    }
  }

  async function confirmVsCodeFileOpen(rel, opts, seq) {
    const baseName = rel.split("/").pop();
    const deadline = Date.now() + 18000;
    while (Date.now() < deadline) {
      await new Promise((r) => setTimeout(r, 500));
      if (S._vsOpenSeq !== seq || S.codeMode !== "vscode") return;
      if (vscodeHasTab(baseName)) return;
      if (vscodeWorkbenchReady()) {
        await new Promise((r) => setTimeout(r, 700));
        if (S._vsOpenSeq !== seq || S.codeMode !== "vscode") return;
        if (vscodeHasTab(baseName)) return;
        try {
          await api("/api/code/open", {
            method: "POST",
            body: { path: rel, line: opts.line || 1, col: opts.col || 1, wait_fresh: false },
          });
        } catch (_e) { /* ignore */ }
        await new Promise((r) => setTimeout(r, 1500));
        if (S._vsOpenSeq !== seq || S.codeMode !== "vscode") return;
        if (vscodeHasTab(baseName)) return;
        // One final retry in case workbench editor service finished late
        try {
          await api("/api/code/open", {
            method: "POST",
            body: { path: rel, line: opts.line || 1, col: opts.col || 1, wait_fresh: false },
          });
        } catch (_e) { /* ignore */ }
        return;
      }
    }
  }

  async function openFileInVsCode(relPath, opts = {}) {
    const rel = normalizeResearchRel(relPath);
    if (!rel) {
      ensureVsCodeLoaded();
      return true;
    }
    const seq = (S._vsOpenSeq = (S._vsOpenSeq || 0) + 1);
    const needFresh = !S.vscodeLoaded;
    S.codeFile = rel;
    if (S.tab === "code") {
      try { history.replaceState(null, "", buildTabHash("code")); } catch (_e) { /* ignore */ }
    }
    if (S.state?.services?.code_server?.up === false) {
      setCodeMode("quick", { skipReload: true });
      await openSourceFile(rel);
      return false;
    }
    try {
      const res = await api("/api/code/open", {
        method: "POST",
        body: { path: rel, line: opts.line || 1, col: opts.col || 1, wait_fresh: needFresh },
      });
      if (needFresh) ensureVsCodeLoaded();
      if (res && res.ok) {
        S.vscodeFile = rel;
        if (needFresh || res.opened === "queued_ipc") {
          confirmVsCodeFileOpen(rel, opts, seq);
        }
        if (!opts.silent) {
          notice(res.opened === "queued_ipc" ? `正在 VS Code 中打开 ${rel}…` : `已在 VS Code 中打开 ${rel}`);
        }
        return true;
      }
    } catch (_e) {
      if (needFresh) ensureVsCodeLoaded();
    }
    // Seamless fallback to Quick Edit when VS Code IPC is unavailable
    setCodeMode("quick", { skipReload: true });
    await openSourceFile(rel);
    return false;
  }

  async function jumpToCodeFile(relPath, opts = {}) {
    const rel = normalizeResearchRel(relPath);
    if (!rel) {
      show("code");
      return;
    }
    if (S.codeMode === "quick" && S.codeDirty && S.codeFile && S.codeFile !== rel) {
      if (!window.confirm(`当前文件 ${S.codeFile} 有未保存修改，确定放弃并切换吗？`)) return;
      S.codeDirty = false;
    }
    S.codeFile = rel;
    if (S.codeMode === "quick") {
      show("code");
      await openSourceFile(rel);
    } else {
      show("code", { deferVsCodeLoad: !S.vscodeLoaded });
      await openFileInVsCode(rel, opts);
    }
  }

  function enterCodeTab(opts = {}) {
    syncCodeWorkspaceLayout();
    loadTree(false);
    loadGit(false);
    loadCourses(false);
    loadCodeWorkspace();
    if (changed("codeSmokeSel", S.exps.map((e) => e.id))) {
      fillSelect($("codeSmokeExp"), S.exps.map((e) => [e.id, `${e.id} · ${e.title || ""}`]));
    }
    if ($("codeSmokeExpWrap")) $("codeSmokeExpWrap").hidden = S.exps.length <= 1;
    renderCodeQuickJump();
    if (S.codeMode === "vscode") {
      if (!opts.deferVsCodeLoad) ensureVsCodeLoaded();
      requestAnimationFrame(syncCodeWorkspaceLayout);
    } else {
      if (S.codeFile && S.codeLoadedFile !== S.codeFile) openSourceFile(S.codeFile);
      else if (!S.codeFile && S.tree) {
        const firstSpec = firstTreeFile();
        if (firstSpec) openSourceFile(firstSpec);
      } else {
        updateQuickEditorMeta();
      }
    }
  }

  async function runInlineDevSmoke(overrideExpId = null) {
    const expId = (typeof overrideExpId === "string" && overrideExpId) || $("codeSmokeExp").value || S.exps[0]?.id;
    if (!expId) return fail("暂无可体检课程");
    if ($("codeSmokeExp") && [...$("codeSmokeExp").options].some((o) => o.value === expId)) {
      $("codeSmokeExp").value = expId;
    }
    const btn = $("codeSmokeBtn");
    const box = $("codeSmokeResult");
    if (btn.disabled) return;
    btn.disabled = true;
    const t0 = Date.now();
    const tick = setInterval(() => {
      const s = Math.max(0, Math.floor((Date.now() - t0) / 1000));
      btn.textContent = `冒烟中 ${s}s…`;
    }, 1000);
    btn.textContent = "冒烟中 0s…";
    box.hidden = false;
    box.innerHTML = `<div class="row m0"><span class="muted">正在提交 ${esc(expId)} 30 秒冒烟体检…</span><button type="button" class="btnSm sideIconBtn" id="codeSmokeDismiss">✕</button></div>`;
    if ($("codeSmokeDismiss")) $("codeSmokeDismiss").onclick = () => { box.hidden = true; };
    try {
      const res = await api("/api/smoke", { method: "POST", body: { exp_id: expId, tag: "dev-smoke" } });
      S.codeSmokeRunId = res.run_id;
      box.innerHTML = `<div class="row m0"><span>已入队 <b class="mono">${esc(res.run_id)}</b>（等待 GPU 完成，无需离开编辑器）</span><button type="button" class="btnSm sideIconBtn" id="codeSmokeDismiss">✕</button></div>`;
      if ($("codeSmokeDismiss")) $("codeSmokeDismiss").onclick = () => { box.hidden = true; };
      notice(`开发态 30 秒冒烟体检已提交：${res.run_id}`);
      refresh();
      await pollInlineSmoke(res.run_id);
    } catch (e) {
      box.innerHTML = `<div class="warnBox m0">${esc(e.message)} <button type="button" class="btnSm sideIconBtn" id="codeSmokeDismiss">✕</button></div>`;
      if ($("codeSmokeDismiss")) $("codeSmokeDismiss").onclick = () => { box.hidden = true; };
    } finally {
      clearInterval(tick);
      btn.disabled = false;
      btn.textContent = "⚡ 30秒冒烟";
    }
  }

  async function pollInlineSmoke(runId) {
    const box = $("codeSmokeResult");
    for (let i = 0; i < 45; i++) {
      if (S.codeSmokeRunId !== runId) return;
      await new Promise((r) => setTimeout(r, 2500));
      try {
        const d = await api(`/api/runs/${encodeURIComponent(runId)}?log_tail=1024`);
        const ph = d.run.phase;
        if (ACTIVE_PHASES.includes(ph)) {
          box.innerHTML = `<div class="row m0"><span><span class="tag ${tagCls(ph)}">${phaseText(ph)}</span> <span class="mono fs12">${esc(runId)}</span></span><button type="button" class="btnSm sideIconBtn" id="codeSmokeDismiss">✕</button></div>`;
          if ($("codeSmokeDismiss")) $("codeSmokeDismiss").onclick = () => { box.hidden = true; };
          continue;
        }
        const sm = d.smoke_report;
        if (sm) {
          const ok = String(sm.status || "").toUpperCase() === "PASS";
          box.innerHTML = `<div class="${ok ? "okBox" : "warnBox"} m0"><div class="row m0"><span><b>${ok ? "PASS ✓" : esc(sm.status || "FAIL")}</b> · NaN=${sm.nan_count ?? 0} · 饱和=${fmtNum(sm.action_saturation_pct, 1)}% · 均值=${fmtNum(sm.reward_total_mean, 3)} (${num(sm.elapsed_s) ? sm.elapsed_s.toFixed(1) + "s" : ""}) <button type="button" class="textLink" id="codeSmokeOpen">详情 →</button></span><button type="button" class="btnSm sideIconBtn" id="codeSmokeDismiss">✕</button></div></div>`;
        } else {
          box.innerHTML = `<div class="warnBox m0"><div class="row m0"><span>${phaseText(ph)}：${esc(d.run.error || "")} <button type="button" class="textLink" id="codeSmokeOpen">日志 →</button></span><button type="button" class="btnSm sideIconBtn" id="codeSmokeDismiss">✕</button></div></div>`;
        }
        if ($("codeSmokeOpen")) $("codeSmokeOpen").onclick = () => openRun(runId);
        if ($("codeSmokeDismiss")) $("codeSmokeDismiss").onclick = () => { box.hidden = true; };
        return;
      } catch (_e) { /* retry */ }
    }
  }

  async function loadGit(force) {
    if (!force && S.git && Date.now() - S.gitAt < 10000) { renderGitPanels(); return; }
    try {
      S.git = await api(`/api/git${force ? "?refresh=1" : ""}`);
      S.gitAt = Date.now();
    } catch (e) { S.git = { ok: false, error: e.message }; }
    renderGitPanels();
    renderTopbar();
  }

  function renderGitPanels() {
    const g = S.git;
    if (!g) return;
    const modList = g.ok ? (g.modified_files || g.changed_files || []) : [];
    const untList = g.ok ? (g.untracked_files || g.added_files || []) : [];
    const delList = g.ok ? (g.deleted_files || []) : [];
    const seen = new Set();
    const files = [];
    for (const [tag, list] of [["M", modList], ["?", untList], ["D", delList]]) {
      for (const f of list) {
        if (seen.has(f)) continue;
        seen.add(f);
        files.push([tag, f]);
      }
    }

    if ($("codeGitTabBadge")) {
      $("codeGitTabBadge").textContent = String(files.length);
      $("codeGitTabBadge").hidden = !g.ok || files.length === 0;
    }

    if ($("codeGitMeta")) {
      $("codeGitMeta").innerHTML = g.ok
        ? `<span class="tag queued mono">${esc(g.branch || "main")} @ ${esc(String(g.commit || "").slice(0, 8))}</span> <span class="tag ${g.dirty ? "paused" : ""}">${g.dirty ? `dirty (${files.length})` : "clean"}</span>`
        : `<span class="tag failed">${esc(g.error || "Git 不可用")}</span>`;
    }

    if ($("codeGitSummary")) {
      $("codeGitSummary").innerHTML = g.ok
        ? (files.length
            ? files.map(([k, f]) => `<button type="button" class="fileChip mono" data-gfile="${esc(f)}" title="${esc(f)}"><span class="tag ${k === "D" ? "failed" : k === "?" ? "running" : "paused"}">${k}</span><span>${esc(f)}</span></button>`).join("")
            : '<small class="muted">工作区干净</small>')
        : "";
      $("codeGitSummary").querySelectorAll("[data-gfile]").forEach((b) => {
        b.onclick = () => { jumpToCodeFile(b.dataset.gfile); };
      });
      if ($("codeGitDiffPre")) $("codeGitDiffPre").innerHTML = diffHtml(g.diff || "");
    }

    if ($("history")) {
      $("history").innerHTML = (g.ok
        ? facts([["分支", g.branch || "main"], ["提交", String(g.commit || "").slice(0, 10)], ["工作区", g.dirty ? `dirty (${files.length})` : "clean"]])
        : `<p class="warnBox">${esc(g.error || "不可用")}</p>`) + (S.modelGitHtml || "");
    }
  }

  // ------------------------------------------------------------------ TAB 3: 启动训练 (launch)
  function editableFields(exp) {
    return (exp?.schema || []).filter((f) => f.group !== "meta" && !f.readonly && !["id", "title", "description", "robot", "gui"].includes(f.path));
  }

  function renderExpCards() {
    const sig = [S.exps.map((e) => e.id), S.entry, S.courses.length];
    if (!changed("expCards", sig)) return;
    const canDelete = S.exps.length > 1;
    $("expCardsGrid").innerHTML = S.exps.length
      ? S.exps.map((e) => `
        <div class="expCard ${e.id === S.entry ? "selected" : ""}" data-exp="${esc(e.id)}" role="button" tabindex="0">
          <div class="expCardHead">
            <strong>${esc(e.title || e.id)}</strong>
            ${e.has_custom_train ? '<span class="tag running">显式循环</span>' : ""}
          </div>
          <div class="expCardSubRow">
            <span class="mono fs12 muted">${esc(e.id)}</span>
            <span class="expCardLinks">
              <button type="button" class="expMiniAct" data-exp-edit="${esc(e.id)}" title="编辑课程核心参数 config.py">参数</button>
              ${e.course_files?.rewards ? `<button type="button" class="expMiniAct" data-exp-rew="${esc(e.id)}" title="编辑课程奖励权重与公式 rewards.py">奖励</button>` : ""}
              <button type="button" class="expMiniAct" data-exp-derive="${esc(e.id)}" title="从此课程整包派生新课程">派生</button>
              <button type="button" class="expMiniAct delAct" data-exp-del="${esc(e.id)}" ${canDelete ? 'title="删除课程包"' : 'disabled title="至少保留 1 个课程"'}>删除</button>
            </span>
          </div>
          <small>${esc(e.description || "")}</small>
        </div>
      `).join("")
      : '<p class="muted">尚未发现已注册课程，请点击「＋ 新建课程」或刷新。</p>';
    $("expCardsGrid").querySelectorAll("[data-exp]").forEach((el) => {
      el.onclick = () => selectEntry(el.dataset.exp);
      el.onkeydown = (ev) => {
        if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); selectEntry(el.dataset.exp); }
      };
    });
    $("expCardsGrid").querySelectorAll("[data-exp-edit]").forEach((b) => {
      b.onclick = (ev) => {
        ev.stopPropagation();
        const cid = b.dataset.expEdit;
        const c = S.courses.find((x) => x.id === cid);
        const rel = c?.course_files?.config || S.expMap[cid]?.course_files?.config || c?.rel_path || `experiments/${cid}.py`;
        jumpToCodeFile(rel);
      };
    });
    $("expCardsGrid").querySelectorAll("[data-exp-rew]").forEach((b) => {
      b.onclick = (ev) => {
        ev.stopPropagation();
        const cid = b.dataset.expRew;
        const c = S.courses.find((x) => x.id === cid);
        const rel = c?.course_files?.rewards || S.expMap[cid]?.course_files?.rewards;
        if (rel) jumpToCodeFile(rel);
      };
    });
    $("expCardsGrid").querySelectorAll("[data-exp-derive]").forEach((b) => {
      b.onclick = (ev) => {
        ev.stopPropagation();
        openCourseModal({ mode: "derive", sourceId: b.dataset.expDerive });
      };
    });
    $("expCardsGrid").querySelectorAll("[data-exp-del]").forEach((b) => {
      b.onclick = (ev) => {
        ev.stopPropagation();
        deleteCourse(b.dataset.expDel);
      };
    });
  }

  function suggestSweep(def) {
    if (typeof def === "number" && def !== 0) return `${def}, ${Number((def * 2).toPrecision(4))}`;
    if (typeof def === "boolean") return "false, true";
    return String(def ?? "");
  }

  function selectEntry(id) {
    S.entry = id || null;
    S.values = {};
    S.sweepOn = {};
    S.sig.expCards = null;
    renderExpCards();
    $("transferTable").innerHTML = "";
    $("migrationHint").hidden = true;
    if ($("transferBand")) $("transferBand").hidden = true;

    const exp = S.expMap[id];
    if (!exp) { $("fields").innerHTML = ""; renderPlan(); return; }

    const fields = editableFields(exp);
    for (const f of fields) {
      S.values[f.path] = f.default;
      S.sweepOn[f.path] = { enabled: false, raw: "" };
    }

    // Group into 4 clean researcher buckets (budget & rewards open; algo & env collapsed)
    const buckets = LAUNCH_BUCKETS.map((b) => ({
      ...b,
      fields: fields.filter((f) => b.groups.includes(f.group || "runtime")),
    })).filter((b) => b.fields.length);
    const covered = new Set(buckets.flatMap((b) => b.fields.map((f) => f.path)));
    const extra = fields.filter((f) => !covered.has(f.path));
    if (extra.length) buckets.push({ id: "other", label: "其他参数", fields: extra, openDefault: false });

    $("fields").innerHTML = buckets.map((b) => `
      <details class="paramGroup" data-bucket="${esc(b.id)}" data-defopen="${b.openDefault ? "1" : "0"}" ${b.openDefault ? "open" : ""}>
        <summary><span>${esc(b.label)}</span><small>· ${b.fields.length} 项</small><span class="paramGroupMod" data-bmod="${esc(b.id)}" hidden></span></summary>
        <div class="paramList">${b.fields.map((f) => fieldRowHtml(f)).join("")}</div>
      </details>
    `).join("");

    if ($("launchParamSearch")) $("launchParamSearch").value = "";
    if ($("launchModOnly")) $("launchModOnly").checked = false;
    bindFieldRows(fields);
    renderPlan();
  }

  function fieldInputHtml(f, isSweep, val) {
    if (isSweep) {
      return `<input type="text" data-val-inp value="${esc(val)}" placeholder="逗号分隔多值，如 1e-4, 3e-4">`;
    }
    if (Array.isArray(f.choices) && f.choices.length) {
      return `<select data-val-inp>${f.choices.map((c) => `<option value="${esc(c)}" ${String(c) === String(val) ? "selected" : ""}>${esc(c)}</option>`).join("")}</select>`;
    }
    if (f.type === "bool" || typeof f.default === "boolean") {
      return `<label class="check m0"><input type="checkbox" data-val-inp ${val ? "checked" : ""}>启用</label>`;
    }
    if (f.type === "int" || f.type === "float" || typeof f.default === "number") {
      const lim = `${num(f.min) ? ` min="${f.min}"` : ""}${num(f.max) ? ` max="${f.max}"` : ""}`;
      return `<input type="number" step="${f.type === "int" ? 1 : "any"}"${lim} data-val-inp value="${esc(val)}">`;
    }
    const tv = val !== null && typeof val === "object" ? JSON.stringify(val) : (val ?? "");
    return `<input type="text" data-val-inp value="${esc(tv)}">`;
  }

  function fieldRowHtml(f) {
    const desc = f.description && f.description.replace(/\s+/g, "_") !== f.path.split(".").pop() ? f.description : "";
    const defStr = typeof f.default === "object" ? JSON.stringify(f.default) : String(f.default);
    const tip = desc ? `${f.path}\n${desc}\n默认: ${defStr}` : `${f.path} (默认: ${defStr})`;
    return `
      <div class="paramRow" data-prow="${esc(f.path)}" data-psearch="${esc((f.path + " " + desc).toLowerCase())}" title="${esc(tip)}">
        <div class="paramRowTop">
          <span class="paramName mono">${esc(f.path)}</span>
          <span class="paramDef mono" title="默认 ${esc(defStr)}">默认 ${esc(defStr)}</span>
          <button type="button" class="sweepPill" data-swtoggle="${esc(f.path)}" title="开启多值扫参（逗号分隔，按笛卡尔积展开）">扫参</button>
        </div>
        <div class="paramInputSlot">${fieldInputHtml(f, false, f.default)}</div>
      </div>`;
  }

  function updateBucketModBadges() {
    $("fields").querySelectorAll("details.paramGroup").forEach((det) => {
      const bid = det.dataset.bucket;
      const cnt = det.querySelectorAll(".paramRow.isModified, .paramRow.isSwept").length;
      const badge = det.querySelector(`[data-bmod="${bid}"]`);
      if (badge) {
        badge.textContent = `${cnt} 已改`;
        badge.hidden = cnt === 0;
      }
    });
  }

  function filterLaunchParams() {
    const q = ($("launchParamSearch")?.value || "").trim().toLowerCase();
    const modOnly = !!$("launchModOnly")?.checked;
    const filtering = Boolean(q || modOnly);
    $("fields").querySelectorAll("details.paramGroup").forEach((det) => {
      let visible = 0;
      det.querySelectorAll(".paramRow").forEach((row) => {
        const hitQ = !q || (row.dataset.psearch || "").includes(q);
        const hitM = !modOnly || row.classList.contains("isModified") || row.classList.contains("isSwept");
        const showRow = hitQ && hitM;
        row.hidden = !showRow;
        if (showRow) visible++;
      });
      det.hidden = filtering && visible === 0;
      if (filtering && visible > 0) det.open = true;
      else if (!filtering) det.open = det.dataset.defopen === "1";
    });
  }

  function bindFieldRows(fields) {
    const map = Object.fromEntries(fields.map((f) => [f.path, f]));
    $("fields").querySelectorAll("[data-prow]").forEach((row) => {
      const path = row.dataset.prow;
      const f = map[path];
      const wireInput = () => {
        const inp = row.querySelector("[data-val-inp]");
        if (!inp) return;
        const onChange = () => {
          if (S.sweepOn[path].enabled) {
            S.sweepOn[path].raw = inp.value;
          } else {
            S.values[path] = inp.type === "checkbox" ? inp.checked : parseScalar(inp.value, f.type);
            row.classList.toggle("isModified", !same(S.values[path], f.default));
          }
          renderPlan();
        };
        inp.addEventListener("input", onChange);
        inp.addEventListener("change", onChange);
      };
      wireInput();

      const swBtn = row.querySelector("[data-swtoggle]");
      swBtn.onclick = () => {
        const st = S.sweepOn[path];
        st.enabled = !st.enabled;
        if (st.enabled && !st.raw) st.raw = suggestSweep(f.default);
        swBtn.classList.toggle("on", st.enabled);
        row.classList.toggle("isSwept", st.enabled);
        row.querySelector(".paramInputSlot").innerHTML = fieldInputHtml(f, st.enabled, st.enabled ? st.raw : S.values[path]);
        wireInput();
        renderPlan();
      };
    });
  }

  function collectLaunchParams() {
    const exp = S.expMap[S.entry];
    const overrides = {};
    const axes = {};
    for (const f of editableFields(exp)) {
      const sw = S.sweepOn[f.path];
      if (sw && sw.enabled) {
        const vals = String(sw.raw || "").split(",").map((x) => x.trim()).filter((x) => x !== "").map((x) => parseScalar(x, f.type));
        if (vals.length) axes[f.path] = vals;
      } else if (!same(S.values[f.path], f.default)) {
        overrides[f.path] = S.values[f.path];
      }
    }
    return { overrides, axes };
  }

  function fromRef() {
    if ($("mode").value !== "transfer") return {};
    const v = $("input").value;
    if (!v) return {};
    const [from_run, ckpt] = v.split("::");
    return { from_run, ckpt, transfer_mode: $("transferMode").value };
  }

  function renderPlan() {
    const exp = S.expMap[S.entry];
    const plan = $("plan");
    if (!exp) { plan.innerHTML = '<p class="muted">请先选择课程卡片</p>'; $("submit").disabled = true; $("smokeBtn").disabled = true; return; }
    const { overrides, axes } = collectLaunchParams();
    const ovList = Object.entries(overrides);
    const axKeys = Object.keys(axes);
    updateBucketModBadges();
    $("launchModCount").textContent = `${ovList.length} 项修改${axKeys.length ? ` · ${axKeys.length} 扫参轴` : ""}`;
    $("launchModCount").className = "tag " + (ovList.length || axKeys.length ? "running" : "queued");

    let count = 1;
    for (const k of axKeys) count *= axes[k].length;
    let combos = [{}];
    for (const k of axKeys) {
      const next = [];
      for (const b of combos) for (const v of axes[k]) if (next.length < 12) next.push({ ...b, [k]: v });
      combos = next;
    }

    const swBox = $("sweepPreviewBox");
    if (axKeys.length) {
      swBox.hidden = false;
      swBox.innerHTML = `<strong>Sweep 笛卡尔积预览：${axKeys.map((k) => `${esc(k)}(${axes[k].length})`).join(" × ")} = ${count} 个任务</strong>` +
        `<div class="comboList">${combos.slice(0, 8).map((c, i) => `<div class="mono fs12">#${i + 1} ${esc(JSON.stringify(c))}</div>`).join("")}${count > 8 ? `<small class="muted">… 其余 ${count - 8} 组</small>` : ""}</div>`;
    } else {
      swBox.hidden = true;
    }

    const ref = fromRef();
    const startTxt = ref.from_run ? `热启动 ${ref.from_run.slice(0, 11)}/${ref.ckpt}` : "从头训练";
    const paramParts = [];
    if (ovList.length) paramParts.push(`${ovList.length} 项修改`);
    if (axKeys.length) paramParts.push(`${axKeys.length} 扫参轴`);
    const paramSummary = paramParts.length ? paramParts.join(" · ") : "默认参数";
    plan.innerHTML = `<span class="tag ${count > 1 ? "paused" : "running"}">${count} 任务</span>
      <b class="mono">${esc(exp.id)}</b>
      <span class="muted">· ${esc(startTxt)} · ${esc(paramSummary)}</span>`;
    $("submit").disabled = count > 64;
    $("submit").textContent = count > 1 ? `🚀 提交 Sweep (${count})` : "🚀 提交训练";
    $("smokeBtn").disabled = false;
  }

  function sortedModels(by = "score") {
    const arr = [...(S.state?.models || [])];
    if (by === "time") {
      arr.sort((a, b) => (b.updated_at || 0) - (a.updated_at || 0));
    } else {
      const ckptRank = (name) => (name === "model_best.pt" ? 3 : name === "model_final.pt" ? 2 : name === "model_stopped.pt" ? 1 : 0);
      arr.sort((a, b) => {
        const sa = num(a.eval_score) ? a.eval_score : -1e9;
        const sb = num(b.eval_score) ? b.eval_score : -1e9;
        if (sb !== sa) return sb - sa;
        if (a.run_id === b.run_id) {
          const rd = ckptRank(b.ckpt_name) - ckptRank(a.ckpt_name);
          if (rd !== 0) return rd;
        }
        return (b.updated_at || 0) - (a.updated_at || 0);
      });
    }
    return arr;
  }

  function renderInputSelect() {
    const models = sortedModels("score");
    if (!changed("inputs", models.map((m) => [m.run_id, m.ckpt_name, m.starred, m.eval_score]))) return;
    fillSelect($("input"), models.length
      ? models.map((m) => [`${m.run_id}::${m.ckpt_name}`, `${m.starred ? "★ " : ""}${num(m.eval_score) ? "[" + fmtNum(m.eval_score, 1) + "] " : ""}${m.ckpt_name} · ${m.run_id} (${m.exp_id})`])
      : [["", "暂无已登记模型"]]);
  }

  function colName(c) { return typeof c === "string" ? c : (c && (c.dst_col || c.src_col || c.name)) || JSON.stringify(c); }

  function transferHtml(rep) {
    if (!rep || typeof rep !== "object") return '<p class="muted">无迁移报告</p>';
    const groups = rep.groups && typeof rep.groups === "object" ? rep.groups : {};
    const pol = groups.policy || {};
    const copied = rep.copied || pol.copied || [];
    const added = rep.added || pol.added || [];
    const dropped = rep.dropped || pol.dropped || [];
    const cd = rep.copied_dims ?? pol.copied_dims ?? copied.length;
    const td = rep.total_dims ?? pol.total_dims ?? (copied.length + added.length);
    const grows = Object.entries(groups).map(([g, v]) => `<tr><td><b>${esc(g)}</b></td><td>${esc(v.src_dim ?? "—")} → ${esc(v.dst_dim ?? "—")}</td><td>${esc(v.copied_dims ?? (v.copied || []).length)}</td><td>${esc(v.added_dims ?? (v.added || []).length)}</td><td>${esc(v.dropped_dims ?? (v.dropped || []).length)}</td><td>${v.exact_order ? "是" : "否"}</td></tr>`).join("");
    const tags = (list, cls) => list.map((c) => `<span class="colTag ${cls}">${esc(colName(c))}</span>`).join("");
    return `${facts([["复用列", `${cd} / ${td}`], ["新增列 (0.01 初始化)", added.length], ["丢弃列", dropped.length], ["状态", rep.status || rep.mode || "—"]])}
      ${grows ? `<div class="metrics"><table class="evalTable"><thead><tr><th>观测组</th><th>维度 (源 → 目标)</th><th>复用</th><th>新增</th><th>丢弃</th><th>顺序一致</th></tr></thead><tbody>${grows}</tbody></table></div>` : ""}
      <details open><summary>逐列对齐明细</summary>
        ${copied.length ? `<small>按列名复用</small><div class="colWrap">${tags(copied, "cCopied")}</div>` : ""}
        ${added.length ? `<small>新增列（近零初始化）</small><div class="colWrap">${tags(added, "cAdded")}</div>` : ""}
        ${dropped.length ? `<small>已移除旧列</small><div class="colWrap">${tags(dropped, "cDropped")}</div>` : ""}
      </details>`;
  }

  async function previewTransfer() {
    const ref = fromRef();
    if (!S.entry) return fail("请先选择实验");
    if (!ref.from_run) return fail("请先选择源模型");
    const box = $("transferTable"), hint = $("migrationHint");
    if ($("transferBand")) $("transferBand").hidden = false;
    box.innerHTML = '<p class="muted">正在调用 research/cli.py preview-transfer 计算按列名自动对齐…</p>';
    try {
      const res = await api("/api/transfer_preview", {
        method: "POST",
        body: { exp_id: S.entry, from_run: ref.from_run, ckpt: ref.ckpt, overrides: collectLaunchParams().overrides },
      });
      const rep = res.report || {};
      box.innerHTML = transferHtml(rep);
      const pol = (rep.groups || {}).policy || {};
      hint.hidden = false;
      hint.textContent = `源模型 ${res.from_ckpt.split("/").slice(-3).join("/")}：按语义列名复用 ${rep.copied_dims ?? pol.copied_dims ?? "?"} / ${rep.total_dims ?? pol.total_dims ?? "?"} 维，新增列近零初始化。`;
    } catch (e) {
      box.innerHTML = `<p class="warnBox">${esc(e.message)}</p>`;
    }
  }

  async function submitLaunch(isSmoke) {
    const exp = S.expMap[S.entry];
    if (!exp) return fail("请先选择实验");
    const { overrides, axes } = collectLaunchParams();
    const ref = fromRef();
    const autoJump = $("autoJumpMonitor").checked;
    try {
      let first;
      if (isSmoke) {
        const res = await api("/api/smoke", {
          method: "POST",
          body: { exp_id: exp.id, overrides, ...ref, tag: $("tag").value.trim() },
        });
        notice(`已提交 30 秒冒烟体检：${res.run_id}`);
        first = res.run_id;
      } else if (Object.keys(axes).length) {
        const res = await api("/api/sweep", {
          method: "POST",
          body: {
            exp_id: exp.id, overrides, axes, ...ref,
            tag: $("tag").value.trim(), note: $("note").value.trim(),
            eval_after: $("auto").checked, record_video: $("recordVideo").checked,
          },
        });
        notice(`已提交 Sweep：${res.sweep_id}（${res.run_ids.length} 个任务）`);
        first = res.run_ids[0];
      } else {
        const res = await api("/api/run", {
          method: "POST",
          body: {
            exp_id: exp.id, overrides, ...ref,
            tag: $("tag").value.trim(), note: $("note").value.trim(),
            gui: $("gui").checked, eval_after: $("auto").checked, record_video: $("recordVideo").checked,
          },
        });
        notice(`已提交训练：${res.run_id}`);
        first = res.run_id;
      }
      S.sig = {};
      await refresh();
      if (autoJump && first) openRun(first);
    } catch (e) { fail("提交失败：" + e.message); }
  }

  function renderQueueInlineSlots(node) {
    const w = S.state?.worker || {};
    const mc = w.max_concurrency || 1;
    node.innerHTML = `<small class="muted"><b>GPU</b> ${w.active_slots ?? 0}/${mc} 槽位（并发可在总览调整）</small>`;
  }

  function renderQueue() {
    const s = S.state;
    if (!s) return;
    const runs = (s.runs || []).filter((r) => ACTIVE_PHASES.includes(r.phase));
    if (changed("queueSlots", s.worker)) renderQueueInlineSlots($("queueSlotCtrl"));
    const gate = gateText(s.worker?.gate_reason);
    $("queueGateHint").textContent = runs.length
      ? `${runs.length} 个任务活跃/排队${gate && gate !== "空闲" ? " · " + gate : ""}`
      : (gate && gate !== "空闲" ? `队列空闲 · ${gate}` : "队列空闲");
    const qEl = $("queue");
    qEl.hidden = runs.length === 0;
    if (!changed("queue", runs.map((r) => [r.id, r.phase, r.live?.iteration]))) return;
    qEl.innerHTML = runs.length ? runs.map((r) => `
      <div class="item">
        <div><b>${esc(modeText(r.mode))} · ${esc(r.exp_id)}</b><small class="mono">${esc(r.id)}${r.live && num(r.live.iteration) ? ` · iter ${r.live.iteration}/${r.live.total_iters ?? "—"}` : ""}</small></div>
        <div class="actions"><span class="tag ${tagCls(r.phase)}">${phaseText(r.phase)}</span>${controlsHtml(r)}</div>
      </div>`).join("") : "";
    bindControls(qEl);
  }

  function renderLaunchTab() {
    renderExpCards();
    renderInputSelect();
    renderQueue();
    renderPlan();
  }

  // ------------------------------------------------------------------ TAB 4: 训练监控 (jobs)
  function filteredRuns() {
    const jf = S.jobsFilter || "all";
    const q = ($("filter")?.value || "").trim().toLowerCase();
    let runs = S.state?.runs || [];
    if (jf === "active") runs = runs.filter((r) => ACTIVE_PHASES.includes(r.phase));
    else if (jf === "run" || jf === "smoke" || jf === "eval") runs = runs.filter((r) => r.mode === jf);
    if (q) runs = runs.filter((r) => `${r.id} ${r.exp_id} ${r.tag || ""} ${r.sweep_id || ""} ${phaseText(r.phase)} ${r.mode}`.toLowerCase().includes(q));
    return runs;
  }

  function updateJobsCompareBtn() {
    const btn = $("jobsGoCompare");
    if (btn) {
      btn.textContent = `已选 ${S.cmp.length} · 去对比所选`;
      btn.disabled = S.cmp.length < 1;
    }
    $("navCmpBadge").textContent = String(S.cmp.length);
    $("navCmpBadge").hidden = S.cmp.length === 0;
  }

  function renderJobsList() {
    const allRuns = S.state?.runs || [];
    const runs = filteredRuns();
    updateJobsCompareBtn();
    if ($("jobsCount")) {
      $("jobsCount").textContent = runs.length === allRuns.length ? `(${runs.length})` : `(${runs.length}/${allRuns.length})`;
    }
    const sig = [runs.map((r) => [r.id, r.phase, r.eval_score, r.live?.iteration]), S.selectedRun, S.cmp, S.jobsFilter];
    if (!changed("list", sig)) return;
    $("list").innerHTML = runs.length ? runs.map((r) => {
      const live = r.live || {};
      const prog = num(live.iteration) ? `iter ${live.iteration}/${live.total_iters ?? "—"}` : when(r.created_at);
      const canDel = !ACTIVE_PHASES.includes(r.phase);
      return `<div class="jobCard ${r.id === S.selectedRun ? "selected" : ""}" data-run="${esc(r.id)}" title="${esc(r.id)} · ${esc(r.exp_id)}">
        <div class="jobCardTop">
          <input type="checkbox" data-cmp="${esc(r.id)}" ${S.cmp.includes(r.id) ? "checked" : ""} aria-label="勾选对比">
          <span class="jobCardTitle">${esc(modeText(r.mode))} · ${esc(r.exp_id)}</span>
          <span class="tag ${tagCls(r.phase)}">${phaseText(r.phase)}</span>
          ${canDel ? `<button type="button" class="jobCardDel" data-del-run="${esc(r.id)}" title="删除该运行记录">✕</button>` : ""}
        </div>
        <div class="jobCardSub mono">${esc(r.id)} · ${esc(prog)}${num(r.eval_score) ? " · 评分 " + fmtNum(r.eval_score, 2) : ""}${r.tag ? " · " + esc(r.tag) : ""}</div>
      </div>`;
    }).join("") : '<p class="muted m0">没有匹配的运行</p>';

    $("list").querySelectorAll("[data-run]").forEach((el) => {
      el.onclick = (ev) => {
        if (ev.target.tagName === "INPUT" || ev.target.closest("[data-del-run]")) return;
        S.selectedRun = el.dataset.run;
        S.sig.list = null;
        renderJobsList();
        loadDetail(S.selectedRun, S.detailRunId !== S.selectedRun);
      };
    });
    $("list").querySelectorAll("[data-del-run]").forEach((btn) => {
      btn.onclick = (ev) => {
        ev.stopPropagation();
        deleteRun(btn.dataset.delRun);
      };
    });
    $("list").querySelectorAll("[data-cmp]").forEach((cb) => {
      cb.onchange = () => {
        if (cb.checked) addCompare(cb.dataset.cmp, true);
        else S.cmp = S.cmp.filter((x) => x !== cb.dataset.cmp);
        S.sig.list = null;
        updateJobsCompareBtn();
      };
    });

    if (!S.selectedRun && runs.length) {
      S.selectedRun = runs[0].id;
      loadDetail(S.selectedRun, true);
    }
  }

  async function deleteRun(runId) {
    if (!runId) return;
    if (!window.confirm(`确定删除运行记录 ${runId} 吗？\n\n将移除其日志、视频与该运行目录，操作不可恢复。`)) return;
    try {
      await api(`/api/runs/${encodeURIComponent(runId)}`, { method: "DELETE" });
      S.cmp = S.cmp.filter((x) => x !== runId);
      updateJobsCompareBtn();
      if (S.selectedRun === runId) {
        S.selectedRun = null;
        S.detailRunId = null;
        S.detail = null;
      }
      S.sig = {};
      await Promise.all([refresh(), loadCourses(false)]);
      if (S.tab === "jobs") {
        renderJobsList();
        if (!S.selectedRun) {
          $("detail").innerHTML = '<article class="jobsMainCard"><p class="muted m0">选择上方运行记录查看详情。</p></article>';
        }
      }
      notice(`已删除运行：${runId}`);
    } catch (e) {
      fail("删除运行失败：" + e.message);
    }
  }

  async function loadDetail(id, full) {
    try {
      const d = await api(`/api/runs/${encodeURIComponent(id)}?log_tail=32768`);
      if (S.selectedRun !== id) return;
      S.detail = d;
      // Only rebuild DOM + chart when switching to a different run or initial mount;
      // all live polls (including phase transitions & checkpoint saves) patch incrementally!
      const needMount = full || S.detailRunId !== d.run.id || !$("dChartMount") || !$("dConsole");
      if (needMount) {
        renderDetail(d);
      } else {
        updateDetailLive(d, false);
      }
    } catch (e) {
      $("detail").innerHTML = `<article class="jobsMainCard"><p class="warnBox m0">加载运行详情失败：${esc(e.message)}</p></article>`;
      S.detailRunId = null;
    }
  }

  function smokeHtml(rep) {
    const ok = String(rep.status || "").toUpperCase() === "PASS";
    const terms = Array.isArray(rep.reward_terms) ? rep.reward_terms : Object.entries(rep.reward_terms || {}).map(([name, v]) => ({ name, ...(typeof v === "object" ? v : { mean: v }) }));
    const warns = [...(rep.warnings || [])];
    for (const [g, list] of Object.entries(rep.obs_terms || {})) {
      for (const t of list || []) for (const w of t.warnings || []) warns.push(`${g}.${t.name}: ${w}`);
    }
    const maxShare = Math.max(1, ...terms.map((t) => Math.abs(t.abs_share_pct || 0)));
    return `<h3>30 秒冒烟体检报告</h3>
      ${facts([["结论", ok ? "PASS ✓" : (rep.status || "FAIL")], ["NaN / Inf", `${rep.nan_count ?? 0} / ${rep.inf_count ?? 0}`], ["Step-0 终止率", fmtNum(rep.step0_termination_pct, 2) + "%"], ["动作饱和率", fmtNum(rep.action_saturation_pct, 2) + "%"], ["耗时", num(rep.elapsed_s) ? rep.elapsed_s.toFixed(1) + "s" : "—"]])}
      ${terms.length ? `<div class="metrics"><table class="evalTable rewardTable"><thead><tr><th>奖励分项</th><th>权重</th><th>均值</th><th>绝对占比</th></tr></thead><tbody>${terms.map((t) => `<tr><td class="mono">${esc(t.name)}</td><td>${fmtNum(t.weight, 4)}</td><td class="${num(t.mean) && t.mean < 0 ? "neg" : "pos"}">${fmtNum(t.mean, 4)}</td><td><div class="rbar"><span style="width:${(100 * Math.abs(t.abs_share_pct || 0) / maxShare).toFixed(1)}%" class="${num(t.mean) && t.mean < 0 ? "neg" : ""}"></span></div><small>${fmtNum(t.abs_share_pct, 2)}%</small></td></tr>`).join("")}</tbody></table></div>` : ""}
      ${warns.length ? `<p class="warnBox">观测/健康警告：<br>${warns.map(esc).join("<br>")}</p>` : '<p class="okBox">观测范围与数值健康检查全部通过。</p>'}`;
  }

  function evalHtml(d) {
    const ev = d.eval || {};
    const m = ev.metrics || ev;
    const suites = Object.entries(ev.suites || {});
    const vids = d.videos || [];
    const summaryPairs = [];
    const scoreVal = ev.score ?? m.score;
    if (num(scoreVal)) summaryPairs.push(["物理评分", fmtNum(scoreVal, 2)]);
    if (num(m.survival_rate)) summaryPairs.push(["存活率", pct(m.survival_rate)]);
    for (const k of ["cart_pos_rmse_m", "pole_tilt_rms_rad", "vel_rmse", "tilt_rms_rad", "max_disp_m", "torque_rms"]) {
      if (num(m[k])) summaryPairs.push([metricLabel(k), fmtNum(m[k], 4)]);
    }
    const suiteCols = [];
    for (const [, sv] of suites) {
      for (const k of ["survival_rate", "cart_pos_rmse_m", "pole_tilt_rms_rad", "vel_rmse", "tilt_rms_rad", "max_disp_m", "torque_rms", "score"]) {
        if (num(sv?.[k]) && !suiteCols.includes(k)) suiteCols.push(k);
      }
    }
    return `<h3>物理评估与视频</h3>
      ${summaryPairs.length ? facts(summaryPairs) : ""}
      ${suites.length && suiteCols.length ? `<div class="metrics"><table class="evalTable"><thead><tr><th>评估套件</th>${suiteCols.map((k) => `<th>${esc(metricLabel(k))}</th>`).join("")}</tr></thead><tbody>${suites.map(([k, v]) => `<tr><td><b>${esc(k)}</b></td>${suiteCols.map((c) => `<td>${c === "score" ? `<b>${fmtNum(v[c], 2)}</b>` : c === "survival_rate" ? pct(v[c]) : fmtNum(v[c], 4)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>` : ""}
      ${vids.length ? `<div class="videoGrid">${vids.map((v) => `<div class="videoCard"><div class="row m0b"><small class="mono">${esc(v.name)}</small><small>${fmtBytes(v.size_bytes)}</small></div><video controls preload="metadata" playsinline src="${esc(v.url)}"></video></div>`).join("")}</div>` : ""}`;
  }

  function schemaHtml(schema, query = "", compact = false) {
    if (!schema || typeof schema !== "object") return '<p class="muted">该运行尚未生成 interface_schema.json</p>';
    const q = (query || "").trim().toLowerCase();
    const rows = [];
    const groups = schema.obs_groups || {};
    for (const [g, info] of Object.entries(groups)) {
      for (const t of info.terms || []) {
        const colsStr = (t.columns || []).join(" ");
        if (q && !`${g} ${t.name} ${colsStr} ${t.unit || ""}`.toLowerCase().includes(q)) continue;
        rows.push(`<tr><td><span class="tag running">${esc(g)}</span></td><td class="mono">[${t.start}:${t.stop}]</td><td class="mono" title="${esc((t.columns || []).join("\n"))}">${esc(t.name)}</td><td>${t.dim}</td><td>${t.history ?? 1}</td><td>${fmtNum(t.scale, 3)}</td><td>${esc(t.unit || "")}</td></tr>`);
      }
    }
    const act = schema.action || {};
    (act.columns || []).forEach((c, i) => {
      if (q && !`action ${c} ${act.mapper || ""}`.toLowerCase().includes(q)) return;
      rows.push(`<tr><td><span class="tag paused">action</span></td><td class="mono">[${i}]</td><td class="mono">${esc(c)}</td><td>1</td><td>—</td><td>—</td><td>${i === 0 ? esc(act.mapper || "") : ""}</td></tr>`);
    });
    const dims = Object.entries(groups).map(([g, v]) => [`${g} 维`, v.dim]);
    const headHtml = compact
      ? `<div class="schemaMetaStrip">${[...dims, ["动作维", act.dim ?? "—"], ["控制器", act.controller || "—"], ["Schema", schema.schema_version || "—"]].map(([k, v]) => `<span class="schemaMetaChip"><span>${esc(k)}</span><b>${esc(String(v))}</b></span>`).join("")}</div>`
      : facts([...dims, ["动作维", act.dim ?? "—"], ["控制器", act.controller || "—"], ["Schema", schema.schema_version || "—"]]);
    return `${headHtml}
      <div class="metrics schemaTable"><table class="evalTable"><thead><tr><th>组</th><th>切片</th><th>列 / 观测项</th><th>维</th><th>历史</th><th>缩放</th><th>单位 / 映射</th></tr></thead><tbody>${rows.length ? rows.join("") : '<tr><td colspan="7" class="muted">无匹配列</td></tr>'}</tbody></table></div>`;
  }

  function renderFilteredConsole() {
    const pre = $("dConsole");
    if (!pre) return;
    const prevTop = pre.scrollTop;
    const kw = ($("dLogSearch")?.value || "").trim().toLowerCase();
    const lines = (S.consoleRaw || "（等待进程输出…）").split("\n");
    const matched = kw ? lines.filter((l) => l.toLowerCase().includes(kw)) : lines;
    if ($("dLogCount")) {
      $("dLogCount").textContent = kw ? `匹配 ${matched.length} / ${lines.length} 行` : `${lines.length} 行`;
    }
    pre.textContent = matched.join("\n") || "（无匹配日志行）";
    if (S.consolePaused) pre.scrollTop = prevTop;
    else pre.scrollTop = pre.scrollHeight;
  }

  function renderDetail(d) {
    if (S.detailChart) { S.detailChart.destroy(); S.detailChart = null; }
    const r = d.run;
    const gc = d.git_commit;
    S.detailRunId = r.id;
    S.detailCtrlSig = "";
    S.detailSmokeSig = "";
    S.detailTransferSig = "";
    S.detailEvalSig = "";
    S.detailProvSig = "";
    S.lastConsoleRaw = null;
    S.consolePaused = false;
    $("detail").innerHTML = `
      <article class="jobsMainCard">
        <div class="jobsMainHead">
          <div class="jobsMainTitle">
            <div class="jobsMainTitleRow">
              <span id="dPhaseTag" class="tag ${tagCls(r.phase)}">${phaseText(r.phase)}</span>
              <h2 class="mono">${esc(r.id)}</h2>
              <small class="muted">${esc(modeText(r.mode))} · ${esc(r.exp_id)}</small>
            </div>
            <small id="dMetaSub"></small>
          </div>
          <div class="jobsMainControls" id="dControls"></div>
        </div>
        <p id="dErrorBox" class="warnBox" hidden></p>
        <div id="dFacts"></div><progress id="dProgress" hidden></progress>
        <div id="dSmoke"></div>
        <div id="dTransfer"></div>
        <h3 class="firstSec">训练曲线</h3>
        <div id="dChartMount"></div>
        <div id="dEval"></div>
      </article>

      <div class="jobsLowerGrid">
        <article class="jobsPanelCard jobsLogCard">
          <div class="jobsPanelHead">
            <h3>运行日志</h3>
            <span id="dLogCount" class="muted fs12 mono"></span>
          </div>
          <div class="logToolbar">
            <input id="dLogSearch" type="search" placeholder="过滤日志关键词…" aria-label="过滤日志">
            <label class="check m0 fs12"><input id="dPauseScroll" type="checkbox">暂停滚动</label>
            <button id="dToggleLogExpand" type="button" class="btnSm">展开</button>
            <button id="dRefreshLog" type="button" class="btnSm sideIconBtn" title="刷新日志">↻</button>
          </div>
          <pre id="dConsole" class="terminal"></pre>
        </article>

        <article class="jobsPanelCard jobsProvCard">
          <div class="jobsPanelHead">
            <h3>配置与版本</h3>
            <small id="dGitMeta" class="mono muted">${gc ? `commit ${esc(String(gc.commit || "").slice(0, 10))} · ${esc(gc.branch || "HEAD")} · ${gc.dirty ? "dirty" : "clean"}` : "无 Git 溯源"}</small>
          </div>
          <div class="segTabs" id="dProvTabs">${[["yaml", "config_resolved.yaml"], ["patch", "git_diff.patch"], ["schema", "interface_schema.json"], ["ckpt", "checkpoints"]].map(([k, t]) => `<button type="button" data-prov="${k}" class="${S.provTab === k ? "active" : ""}">${t}</button>`).join("")}</div>
          <div id="dProv"></div>
        </article>
      </div>`;

    if (window.RLCharts) {
      S.detailChart = window.RLCharts.mount($("dChartMount"), {
        mode: "single",
        allowGrid: true,
        defaultMetric: "ep_return_mean",
        defaultSmooth: 0.6,
        height: 255,
      });
    }

    $("dLogSearch").oninput = renderFilteredConsole;
    $("dPauseScroll").onchange = (e) => { S.consolePaused = e.target.checked; };
    $("dToggleLogExpand").onclick = () => {
      const on = $("dConsole").classList.toggle("expanded");
      $("dToggleLogExpand").textContent = on ? "收起" : "展开";
    };
    $("dRefreshLog").onclick = () => loadDetail(r.id, false);
    $("dProvTabs").querySelectorAll("[data-prov]").forEach((b) => {
      b.onclick = () => {
        S.provTab = b.dataset.prov;
        S.detailProvSig = "";
        $("dProvTabs").querySelectorAll("button").forEach((x) => x.classList.toggle("active", x === b));
        renderProv();
      };
    });

    updateDetailLive(d, true);
  }

  function updateDetailLive(d, first) {
    const r = d.run, live = r.live || {};
    if ($("dPhaseTag")) {
      $("dPhaseTag").className = `tag ${tagCls(r.phase)}`;
      $("dPhaseTag").textContent = phaseText(r.phase);
    }
    if ($("dMetaSub")) {
      $("dMetaSub").textContent = `创建 ${when(r.created_at)} · 更新 ${when(r.updated_at)}${r.sweep_id ? " · Sweep " + r.sweep_id : ""}${r.tag ? " · " + r.tag : ""}${r.from_run ? ` · 热启动 ${r.from_run} (${r.transfer_mode})` : ""}`;
    }
    if ($("dErrorBox")) {
      if (r.error) { $("dErrorBox").hidden = false; $("dErrorBox").textContent = r.error; }
      else $("dErrorBox").hidden = true;
    }

    $("dFacts").innerHTML = facts([
      ["迭代", num(live.iteration) ? `${live.iteration} / ${live.total_iters ?? "—"}` : "—"],
      ["回合回报", fmtNum(live.mean_return, 2)],
      ["吞吐 (步/秒)", num(live.fps) ? Math.round(live.fps).toLocaleString() : "—"],
      ["已用时", dur(live.elapsed_s)],
      ["物理评分", fmtNum(r.eval_score, 2)],
    ]);
    const pr = $("dProgress");
    if (num(live.progress)) { pr.hidden = false; pr.max = 1; pr.value = Math.min(1, live.progress); } else pr.hidden = true;

    // Signature-guard #dControls so hover/focus/clicks never break on 2.5s poll!
    const hasCkpt = (d.checkpoints || []).length > 0;
    const isActive = ACTIVE_PHASES.includes(r.phase);
    const inCmp = S.cmp.includes(r.id);
    const ctrlSig = JSON.stringify([r.id, r.phase, r.mode, hasCkpt, inCmp]);
    if (first || ctrlSig !== S.detailCtrlSig) {
      S.detailCtrlSig = ctrlSig;
      const ctr = $("dControls");
      ctr.innerHTML = controlsHtml(r)
        + (hasCkpt && !isActive ? `<button type="button" class="primary" id="dEvalBtn">📊 触发评测录视频</button><button type="button" id="dVncBtn">🎥 打开 VNC 3D</button>` : "")
        + `<button type="button" id="dCmpBtn">${inCmp ? "✓ 已在对比中" : "＋ 加入对比"}</button>`
        + `<a href="/tensorboard/" target="_blank" rel="noopener" class="btnSm">TensorBoard ↗</a>`
        + (!isActive ? `<button type="button" class="bad" id="dDelRunBtn" title="删除该运行记录">🗑 删除</button>` : "");
      bindControls(ctr);
      if ($("dEvalBtn")) $("dEvalBtn").onclick = () => submitEval(r.id);
      if ($("dVncBtn")) $("dVncBtn").onclick = () => openVncDrawer({ mode: "policy", run_id: r.id, exp_id: r.exp_id });
      if ($("dCmpBtn")) $("dCmpBtn").onclick = () => { addCompare(r.id); S.sig.list = null; renderJobsList(); updateDetailLive(d, false); };
      if ($("dDelRunBtn")) $("dDelRunBtn").onclick = () => deleteRun(r.id);
    }

    // Incrementally patch smoke / transfer / eval panels without touching chart or console!
    const smokeSig = d.smoke_report ? JSON.stringify([d.smoke_report.status, d.smoke_report.elapsed_s]) : "";
    if (first || smokeSig !== S.detailSmokeSig) {
      S.detailSmokeSig = smokeSig;
      $("dSmoke").innerHTML = d.smoke_report ? smokeHtml(d.smoke_report) : "";
    }
    const transSig = d.transfer_report ? JSON.stringify([d.transfer_report.status, d.transfer_report.copied_dims]) : "";
    if (first || transSig !== S.detailTransferSig) {
      S.detailTransferSig = transSig;
      $("dTransfer").innerHTML = d.transfer_report ? `<h3>按列名自动迁移报告</h3>${transferHtml(d.transfer_report)}` : "";
    }
    const evalSig = JSON.stringify([d.eval?.score ?? d.eval?.metrics?.score ?? null, (d.videos || []).map((v) => [v.name, v.size_bytes])]);
    if (first || evalSig !== S.detailEvalSig) {
      S.detailEvalSig = evalSig;
      $("dEval").innerHTML = d.eval || (d.videos || []).length ? evalHtml(d) : "";
    }

    if (S.detailChart) {
      S.detailChart.setData([{ id: r.id, label: `${r.id} (${r.exp_id})`, history: d.history || [] }]);
    }

    const gc = d.git_commit;
    if ($("dGitMeta") && gc) {
      $("dGitMeta").textContent = `commit ${String(gc.commit || "").slice(0, 10)} · ${gc.branch || "HEAD"} · ${gc.dirty ? "dirty" : "clean"}`;
    }
    const provSig = JSON.stringify([
      S.provTab, r.id,
      S.provTab === "ckpt" ? (d.checkpoints || []).map((c) => [c.name, c.size_bytes, c.mtime]) : null,
      S.provTab === "schema" ? !!d.interface_schema : null,
      S.provTab === "yaml" ? (d.config_resolved_yaml || "").length : null,
      S.provTab === "patch" ? (d.git_diff || "").length : null,
    ]);
    if (first || provSig !== S.detailProvSig) {
      S.detailProvSig = provSig;
      renderProv();
    }

    const nextConsole = d.console_tail || "（等待进程输出…）";
    if (first || nextConsole !== S.lastConsoleRaw) {
      S.consoleRaw = nextConsole;
      S.lastConsoleRaw = nextConsole;
      renderFilteredConsole();
    }
  }

  function renderProv() {
    const d = S.detail, node = $("dProv");
    if (!d || !node) return;
    if (S.provTab === "yaml") node.innerHTML = `<pre class="codeView">${esc(d.config_resolved_yaml || JSON.stringify(d.config_resolved || d.run.overrides || {}, null, 2))}</pre>`;
    else if (S.provTab === "patch") node.innerHTML = `<pre class="diffView">${diffHtml(d.git_diff)}</pre>`;
    else if (S.provTab === "schema") node.innerHTML = schemaHtml(d.interface_schema);
    else node.innerHTML = (d.checkpoints || []).length
      ? `<div class="metrics"><table class="evalTable"><thead><tr><th>检查点</th><th>大小</th><th>时间</th></tr></thead><tbody>${d.checkpoints.map((c) => `<tr><td class="mono">${esc(c.rel_path || c.name)}</td><td>${fmtBytes(c.size_bytes)}</td><td>${when(c.mtime)}</td></tr>`).join("")}</tbody></table></div>`
      : '<p class="muted">暂无检查点</p>';
  }

  // ------------------------------------------------------------------ TAB 5: 实验对比 (compare)
  function addCompare(id, quiet = false) {
    if (S.cmp.includes(id)) return;
    if (S.cmp.length >= 5) { fail("最多同时对比 5 个运行"); return; }
    S.cmp.push(id);
    updateJobsCompareBtn();
    if (!quiet) notice(`已加入实验对比：${id}`);
  }

  function shortRunId(id) {
    const s = String(id || "");
    if (s.length <= 20) return s;
    const tailMatch = /_(s\d+)$/.exec(s);
    return tailMatch ? `${s.slice(0, 11)}…_${tailMatch[1]}` : `${s.slice(0, 11)}…${s.slice(-4)}`;
  }

  function renderCmpPicker() {
    const allRuns = S.state?.runs || [];
    const incSmoke = !!$("cmpIncludeSmoke")?.checked;
    const filtered = incSmoke ? allRuns : allRuns.filter((r) => r.mode !== "smoke");
    const runs = filtered.length ? filtered : allRuns;
    if (changed("cmpPicker", [incSmoke, runs.map((r) => [r.id, r.phase, r.eval_score])])) {
      fillSelect($("cmpAdd"), runs.map((r) => [r.id, `${r.id} · ${modeText(r.mode)} ${r.exp_id} · ${phaseText(r.phase)}${num(r.eval_score) ? " · 评分 " + fmtNum(r.eval_score, 1) : ""}`]));
    }
  }

  function renderChips() {
    $("cmpChips").innerHTML = S.cmp.length
      ? S.cmp.map((id, i) => `<span class="compareChip on"><span class="compareDot" style="background:${COLORS[i % COLORS.length]}"></span>${esc(id)}${i === 0 ? ' <small class="muted">(基线)</small>' : ""}<button type="button" class="chipX" data-rm="${esc(id)}" aria-label="移除">✕</button></span>`).join("")
      : '<small class="muted">尚未选择运行</small>';
    $("cmpChips").querySelectorAll("[data-rm]").forEach((b) => {
      b.onclick = () => { S.cmp = S.cmp.filter((x) => x !== b.dataset.rm); S.sig.list = null; updateJobsCompareBtn(); loadCompare(); };
    });
  }

  async function loadCompare() {
    renderCmpPicker();
    renderChips();
    stopSync();
    if (S.cmpChart) { S.cmpChart.destroy(); S.cmpChart = null; }
    if (!S.cmp.length) {
      S.cmpData = null;
      $("report").innerHTML = '<p class="muted">请选择 2–5 个运行进行对比。</p>';
      return;
    }
    $("report").innerHTML = '<p class="muted">正在加载对比数据…</p>';
    try {
      const qs = new URLSearchParams({ runs: S.cmp.join(",") });
      if (S.diffA && S.cmp.includes(S.diffA)) qs.set("diff_a", S.diffA);
      if (S.diffB && S.cmp.includes(S.diffB) && S.diffB !== S.diffA) qs.set("diff_b", S.diffB);
      S.cmpData = await api(`/api/compare?${qs.toString()}`);
      if (S.cmpData.diff_pair) {
        S.diffA = S.cmpData.diff_pair.a;
        S.diffB = S.cmpData.diff_pair.b;
      } else {
        S.diffA = null;
        S.diffB = null;
      }
      S.diffSelectedFile = null;
      renderCompareBody();
    } catch (e) {
      $("report").innerHTML = `<p class="warnBox">加载对比失败：${esc(e.message)}</p>`;
    }
  }

  async function reloadComparePair(idA, idB) {
    if (!idA || !idB || !S.cmpData) return;
    if (idA === idB) {
      const alt = (S.cmpData.runs || []).find((r) => r.id !== idA);
      if (!alt) return;
      idB = alt.id;
    }
    S.diffA = idA;
    S.diffB = idB;
    S.diffSelectedFile = null;
    if ($("cmpDiff")) $("cmpDiff").innerHTML = '<p class="muted">正在计算文件级差异…</p>';
    try {
      const res = await api(`/api/runs/${encodeURIComponent(idA)}/diff?other=${encodeURIComponent(idB)}`);
      S.cmpData.diff_pair = res.diff_pair || { a: idA, b: idB };
      S.cmpData.file_diff = res.file_diff || null;
      renderCmpDiffHeader();
      renderCmpDiff(S.cmpData);
    } catch (e) {
      if ($("cmpDiff")) $("cmpDiff").innerHTML = `<p class="warnBox">加载文件差异失败：${esc(e.message)}</p>`;
    }
  }

  function metricLabel(k) {
    const base = k.includes(".") ? k.split(".").pop() : k;
    return ({
      score: "物理评分",
      survival_rate: "存活率",
      cart_pos_rmse_m: "小车位置 RMSE",
      pole_tilt_rms_rad: "摆杆倾角 RMS",
      vel_rmse: "速度 RMSE",
      tilt_rms_rad: "倾角 RMS (rad)",
      max_disp_m: "最大位移 (m)",
      torque_rms: "力矩 RMS",
      train_ep_return: "训练回合回报",
      train_ep_len: "训练回合长度",
      train_fps: "训练吞吐 (步/秒)",
    })[base] || k;
  }

  function renderCompareBody() {
    const data = S.cmpData;
    const totalFiles = data.file_diff?.file_summary?.total_files ?? (data.file_diff?.files || []).length;
    $("report").innerHTML = `
      <h3 title="★ 同项最优，括号为相对第 1 列基线的差值 Δ">物理指标</h3>
      <div id="cmpTable" class="metrics"></div>
      <h3>训练曲线</h3>
      <div id="cmpChartMount"></div>
      <h3>同步视频</h3>
      <div id="cmpVideos"></div>
      <h3>配置与代码差异</h3>
      <div class="cmpDiffHeader">
        <div class="segTabs m0" id="cmpDiffTabs">
          <button type="button" data-diff="files" class="${S.diffTab === "files" ? "active" : ""}">全部文件差异 (<span id="cmpDiffCount">${totalFiles}</span>)</button>
          <button type="button" data-diff="keys" class="${S.diffTab === "keys" ? "active" : ""}">参数差异表</button>
        </div>
        <div id="cmpPairBar" class="cmpPairBar"></div>
      </div>
      <div id="cmpDiff"></div>`;

    renderCmpTable(data);
    renderCmpChart(data);
    renderCmpVideos(data);
    renderCmpDiffHeader();
    renderCmpDiff(data);

    $("cmpDiffTabs").querySelectorAll("[data-diff]").forEach((b) => {
      b.onclick = () => {
        S.diffTab = b.dataset.diff;
        $("cmpDiffTabs").querySelectorAll("button").forEach((x) => x.classList.toggle("active", x === b));
        renderCmpDiff(S.cmpData);
      };
    });
  }

  function renderCmpDiffHeader() {
    const data = S.cmpData;
    const bar = $("cmpPairBar");
    if (!data || !bar) return;
    const runs = data.runs || [];
    const totalFiles = data.file_diff?.file_summary?.total_files ?? (data.file_diff?.files || []).length;
    if ($("cmpDiffCount")) $("cmpDiffCount").textContent = String(totalFiles);
    if (runs.length < 2) { bar.innerHTML = ""; return; }
    const aId = S.diffA || data.diff_pair?.a || runs[0].id;
    const bId = S.diffB || data.diff_pair?.b || runs[1].id;
    const opts = (selId) => runs.map((r) => `<option value="${esc(r.id)}" ${r.id === selId ? "selected" : ""}>${esc(r.id)}${r.tag ? " (" + esc(r.tag) + ")" : ""}</option>`).join("");
    bar.innerHTML = `
      <span class="cmpPairLbl">基准 A</span>
      <select id="cmpDiffA" aria-label="基准运行 A">${opts(aId)}</select>
      <button id="cmpSwapPair" type="button" class="btnSm cmpSwapBtn" title="交换基准 A 与对比 B">⇄</button>
      <span class="cmpPairLbl">对比 B</span>
      <select id="cmpDiffB" aria-label="对比运行 B">${opts(bId)}</select>`;
    $("cmpDiffA").onchange = () => reloadComparePair($("cmpDiffA").value, $("cmpDiffB").value);
    $("cmpDiffB").onchange = () => reloadComparePair($("cmpDiffA").value, $("cmpDiffB").value);
    $("cmpSwapPair").onclick = () => reloadComparePair($("cmpDiffB").value, $("cmpDiffA").value);
  }

  function renderCmpTable(data) {
    const runs = data.runs || [], best = data.best_by_metric || {};
    const keys = (data.metric_keys || []).filter((k) => runs.some((r) => num(r.metrics?.[k])));
    if (!runs.length || !keys.length) { $("cmpTable").innerHTML = '<p class="muted">所选运行尚未产生评估或训练指标</p>'; return; }
    const baseRun = runs[0];
    const main = keys.filter((k) => !k.includes(".")), suite = keys.filter((k) => k.includes("."));
    const fmtVal = (k, v) => (k === "survival_rate" || k.endsWith(".survival_rate") ? pct(v) : fmtNum(v, 4));

    const row = (k) => {
      const b = best[k];
      const lower = b && b.direction === "lower";
      const baseV = baseRun?.metrics?.[k];
      // Only award ★ when >= 2 runs have numeric values, and star ALL tied winners equally!
      const validVals = runs.map((r) => r.metrics?.[k]).filter(num);
      const bestVal = validVals.length >= 2 ? (lower ? Math.min(...validVals) : Math.max(...validVals)) : null;
      return `<tr><td><b>${esc(metricLabel(k))}</b><small class="mono">${esc(k)}</small></td><td><small>${b ? (lower ? "↓ 越低越好" : "↑ 越高越好") : ""}</small></td>${runs.map((r, ri) => {
        const v = r.metrics?.[k];
        const isBest = bestVal !== null && num(v) && Math.abs(v - bestVal) <= 1e-9 * Math.max(1, Math.abs(bestVal));
        let deltaHtml = "";
        if (ri > 0 && num(v) && num(baseV)) {
          const dv = v - baseV;
          const good = lower ? dv < 0 : dv > 0;
          const sign = dv > 0 ? "+" : "";
          const dvStr = k === "survival_rate" || k.endsWith(".survival_rate") ? `${sign}${(dv * 100).toFixed(1)}%` : `${sign}${fmtNum(dv, 3)}`;
          deltaHtml = ` <span class="deltaBadge ${Math.abs(dv) < 1e-9 ? "" : good ? "pos" : "neg"}">(${dvStr})</span>`;
        }
        return `<td class="${isBest ? "bestCell" : ""}">${num(v) ? (isBest ? "★ " : "") + fmtVal(k, v) + deltaHtml : "—"}</td>`;
      }).join("")}</tr>`;
    };
    const head = `<tr><th>指标</th><th>方向</th>${runs.map((r, i) => `<th title="${esc(r.id)} · ${esc(r.exp_id)}${r.tag ? " · " + esc(r.tag) : ""}"><span class="compareDot" style="background:${COLORS[i % COLORS.length]}"></span> <span class="cmpRunIdShort">${esc(shortRunId(r.id))}</span>${i === 0 ? ' <span class="tag queued">基线</span>' : ""}<small>${esc(modeText(r.mode))} · ${esc(r.tag || r.exp_id)}</small></th>`).join("")}</tr>`;
    $("cmpTable").innerHTML = `<table class="evalTable cmpTable"><thead>${head}</thead><tbody>${main.map(row).join("")}</tbody></table>
      ${suite.length ? `<details><summary>分评估套件指标 (${suite.length})</summary><table class="evalTable cmpTable"><thead>${head}</thead><tbody>${suite.map(row).join("")}</tbody></table></details>` : ""}`;
  }

  function renderCmpChart(data) {
    if (!window.RLCharts) return;
    S.cmpChart = window.RLCharts.mount($("cmpChartMount"), {
      mode: "compare",
      allowGrid: true,
      defaultMetric: "ep_return_mean",
      defaultSmooth: 0.6,
      height: 275,
    });
    const runs = (data.runs || []).map((r, i) => ({
      id: r.id,
      label: r.tag ? `${r.tag} (${r.id.slice(0, 11)})` : r.id,
      color: COLORS[i % COLORS.length],
      curves: r.curves,
    }));
    S.cmpChart.setData(runs);
  }

  function stopSync() {
    if (S.syncRaf) cancelAnimationFrame(S.syncRaf);
    S.syncRaf = 0;
    for (const v of S.syncVideos) { try { v.pause(); } catch (_e) { /* ignore */ } }
    S.syncVideos = [];
  }

  function renderCmpVideos(data) {
    stopSync();
    const runs = (data.runs || []).map((r, i) => ({ r, i })).filter(({ r }) => (r.videos || []).length);
    const node = $("cmpVideos");
    if (!runs.length) { node.innerHTML = '<p class="muted">暂无评估视频。</p>'; return; }
    node.innerHTML = `
      <div class="syncBar">
        <button type="button" class="primary btnSm" id="syncPlay">▶ 播放</button>
        <button type="button" class="btnSm" id="syncPause">⏸ 暂停</button>
        <button type="button" class="btnSm" id="syncReset">⏮ 归零</button>
        <button type="button" class="btnSm" id="syncPrevFrame" title="后退 1 帧 (-1/30s)">⏪ -1帧</button>
        <button type="button" class="btnSm" id="syncNextFrame" title="前进 1 帧 (+1/30s)">+1帧 ⏩</button>
        <label class="inlineMini">倍速
          <select id="syncRate">
            <option value="0.25">0.25x</option>
            <option value="0.5">0.5x</option>
            <option value="1" selected>1x</option>
            <option value="2">2x</option>
          </select>
        </label>
        <input id="syncSeek" type="range" min="0" max="1000" value="0" aria-label="同步进度条">
        <small id="syncTime" class="mono">0.00 / 0.00 s</small>
      </div>
      <div class="videoGrid">${runs.map(({ r, i }) => {
        const v = r.videos.find((x) => x.name === "eval.mp4") || r.videos[0];
        return `<div class="videoCard"><div class="row m0b"><small><span class="compareDot" style="background:${COLORS[i % COLORS.length]}"></span> <span class="mono">${esc(r.id)}</span></small><small>${esc(v.name)} · ${fmtBytes(v.size_bytes)}${num(r.metrics?.score) ? " · 评分 " + fmtNum(r.metrics.score, 1) : ""}</small></div><video class="syncVideo" muted playsinline preload="auto" src="${esc(v.url)}"></video></div>`;
      }).join("")}</div>`;

    S.syncVideos = [...node.querySelectorAll("video.syncVideo")];
    const maxDur = () => Math.max(0, ...S.syncVideos.map((v) => (Number.isFinite(v.duration) ? v.duration : 0)));
    const stepFrame = (delta) => {
      const step = delta / 30.0;
      const lead = S.syncVideos[0];
      if (!lead) return;
      const target = Math.max(0, Math.min(maxDur() || 1e6, (lead.currentTime || 0) + step));
      for (const v of S.syncVideos) {
        v.pause();
        if (Number.isFinite(v.duration)) v.currentTime = Math.min(v.duration, target);
        else v.currentTime = target;
      }
    };

    $("syncPlay").onclick = () => { const rate = Number($("syncRate").value); for (const v of S.syncVideos) { v.playbackRate = rate; v.play().catch(() => {}); } };
    $("syncPause").onclick = () => { for (const v of S.syncVideos) v.pause(); };
    $("syncReset").onclick = () => { for (const v of S.syncVideos) { v.pause(); v.currentTime = 0; } };
    $("syncPrevFrame").onclick = () => stepFrame(-1);
    $("syncNextFrame").onclick = () => stepFrame(1);
    $("syncRate").onchange = () => { for (const v of S.syncVideos) v.playbackRate = Number($("syncRate").value); };
    $("syncSeek").oninput = () => {
      const t = (maxDur() * Number($("syncSeek").value)) / 1000;
      for (const v of S.syncVideos) if (Number.isFinite(v.duration)) v.currentTime = Math.min(v.duration, t);
    };
    const tick = () => {
      const lead = S.syncVideos[0];
      const d = maxDur();
      if (lead && d > 0 && $("syncTime")) {
        const cur = lead.currentTime || 0;
        $("syncTime").textContent = `${cur.toFixed(2)} / ${d.toFixed(2)} s`;
        if (document.activeElement !== $("syncSeek")) $("syncSeek").value = String(Math.round((cur / d) * 1000));
        if (!lead.paused) {
          for (const v of S.syncVideos.slice(1)) {
            if (Number.isFinite(v.duration) && cur < v.duration && Math.abs(v.currentTime - cur) > 0.12) v.currentTime = cur;
          }
        }
      }
      S.syncRaf = requestAnimationFrame(tick);
    };
    S.syncRaf = requestAnimationFrame(tick);
  }

  function statusBadgeMeta(st) {
    if (st === "added") return { ch: "A", cls: "added", label: "新增" };
    if (st === "deleted") return { ch: "D", cls: "deleted", label: "删除" };
    return { ch: "M", cls: "modified", label: "修改" };
  }

  function splitFilePath(p) {
    const s = String(p || "");
    const i = s.lastIndexOf("/");
    return i >= 0 ? { dir: s.slice(0, i + 1), name: s.slice(i + 1) } : { dir: "", name: s };
  }

  function isCodeFileEntry(f) {
    return !["config", "schema"].includes(String(f?.category || ""));
  }

  function renderNumberedDiffHtml(diffText, onlyChanges = false) {
    if (!diffText || !String(diffText).trim()) return '<p class="muted" style="padding:12px">（无文本差异）</p>';
    const lines = String(diffText).split("\n");
    const rows = [];
    let oldLn = 0, newLn = 0;
    const hunkRe = /^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@/;
    for (const line of lines) {
      if (line.startsWith("diff ") || line.startsWith("index ") || line.startsWith("new file ") || line.startsWith("deleted file ") || line.startsWith("--- ") || line.startsWith("+++ ")) {
        continue;
      }
      const hm = hunkRe.exec(line);
      if (hm) {
        oldLn = parseInt(hm[1], 10);
        newLn = parseInt(hm[2], 10);
        rows.push(`<tr class="dRowHunk"><td class="dLn">…</td><td class="dLn">…</td><td class="dSign"></td><td class="dCode">${esc(line)}</td></tr>`);
        continue;
      }
      if (line.startsWith("+")) {
        rows.push(`<tr class="dRowAdd"><td class="dLn"></td><td class="dLn">${newLn || ""}</td><td class="dSign">+</td><td class="dCode">${esc(line.slice(1))}</td></tr>`);
        if (newLn) newLn++;
      } else if (line.startsWith("-")) {
        rows.push(`<tr class="dRowDel"><td class="dLn">${oldLn || ""}</td><td class="dLn"></td><td class="dSign">-</td><td class="dCode">${esc(line.slice(1))}</td></tr>`);
        if (oldLn) oldLn++;
      } else if (line.startsWith("\\")) {
        if (!onlyChanges) rows.push(`<tr class="dRowMeta"><td class="dLn"></td><td class="dLn"></td><td class="dSign"></td><td class="dCode">${esc(line)}</td></tr>`);
      } else {
        const content = line.startsWith(" ") ? line.slice(1) : line;
        if (!onlyChanges) {
          rows.push(`<tr><td class="dLn">${oldLn || ""}</td><td class="dLn">${newLn || ""}</td><td class="dSign"> </td><td class="dCode">${esc(content)}</td></tr>`);
        }
        if (oldLn) oldLn++;
        if (newLn) newLn++;
      }
    }
    if (!rows.length) return '<p class="muted" style="padding:12px">（无差异行）</p>';
    return `<table class="diffCodeTable"><tbody>${rows.join("")}</tbody></table>`;
  }

  function canOpenRepoFile(f) {
    if (!isCodeFileEntry(f) || f.status === "deleted") return false;
    const p = String(f.path || "");
    if (!p || p.split("/").some((s) => s.startsWith("."))) return false;
    return /\.(py|ya?ml|json|md|txt|toml|xml|urdf|usda|cfg)$/i.test(p);
  }

  function renderFileDiffCard(f) {
    const bm = statusBadgeMeta(f.status);
    const canOpenInCode = canOpenRepoFile(f);
    return `<div class="diffFileCard" data-diff-card="${esc(f.path)}">
      <div class="diffFileHeader">
        <div class="diffFileHeaderLeft">
          <span class="diffStBadge ${bm.cls}" title="${bm.label}">${bm.ch}</span>
          <span class="diffFilePath" title="${esc(f.path)}">${esc(f.path)}</span>
          <span class="diffFileStats"><span class="diffStatAdd">+${f.additions ?? 0}</span><span class="diffStatDel">-${f.deletions ?? 0}</span></span>
        </div>
        ${canOpenInCode ? `<button type="button" class="btnSm codeCompactBtn" data-open-code="${esc(f.path)}">在代码开发打开 ↗</button>` : ""}
      </div>
      ${renderNumberedDiffHtml(f.diff, S.diffOnlyChanges)}
    </div>`;
  }

  function renderCmpDiff(data) {
    const node = $("cmpDiff");
    if (!node || !data) return;
    const runs = data.runs || [], cfg = data.config_diff || {};
    if (runs.length < 2) { node.innerHTML = '<p class="muted">至少选择 2 个运行才能查看差异。</p>'; return; }

    if (S.diffTab === "keys") {
      const ch = cfg.changed_keys || [];
      node.innerHTML = ch.length
        ? `<div class="metrics cmpKeysWrap"><table class="evalTable"><thead><tr><th>参数路径</th>${runs.map((r, i) => `<th><span class="compareDot" style="background:${COLORS[i % COLORS.length]}"></span> <span class="mono">${esc(r.id)}</span></th>`).join("")}</tr></thead><tbody>${ch.map((c) => `<tr><td class="mono"><b>${esc(c.path)}</b></td>${runs.map((r) => `<td class="mono">${esc(JSON.stringify(c.values?.[r.id]))}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`
        : '<p class="okBox">所选运行的解析配置完全一致。</p>';
      return;
    }

    const fd = data.file_diff || {};
    if (fd.error && !(fd.files || []).length) {
      node.innerHTML = `<p class="warnBox">文件差异计算失败：${esc(fd.error)}</p>`;
      return;
    }
    const allFiles = fd.files || [];
    const sum = fd.file_summary || {
      total_files: allFiles.length,
      total_additions: allFiles.reduce((a, f) => a + (f.additions || 0), 0),
      total_deletions: allFiles.reduce((a, f) => a + (f.deletions || 0), 0),
    };
    const commitA = String(fd.git_a?.commit || "").slice(0, 8);
    const commitB = String(fd.git_b?.commit || "").slice(0, 8);
    const commitBadge = commitA || commitB
      ? `<span class="tag ${fd.same_commit ? "queued" : "paused"} mono">${fd.same_commit ? `同一提交 ${esc(commitA || commitB)}` : `${esc(commitA || "?")} → ${esc(commitB || "?")}`}</span>`
      : "";

    const q = (S.diffFileSearch || "").trim().toLowerCase();
    const filtered = allFiles.filter((f) => {
      if (S.diffCat === "code" && !isCodeFileEntry(f)) return false;
      if (S.diffCat === "config" && isCodeFileEntry(f)) return false;
      if (q && !String(f.path || "").toLowerCase().includes(q)) return false;
      return true;
    });

    if (!S.diffSelectedFile || !filtered.some((f) => f.path === S.diffSelectedFile)) {
      const firstCode = filtered.find(canOpenRepoFile) || filtered.find(isCodeFileEntry);
      S.diffSelectedFile = (firstCode || filtered[0])?.path || null;
    }

    const codeCount = allFiles.filter(isCodeFileEntry).length;
    const cfgCount = allFiles.length - codeCount;

    const filterBarHtml = `<div class="diffFilterBar">
      <div class="diffFilterLeft">
        <span class="diffSummaryPill">共 ${sum.total_files ?? allFiles.length} 个差异文件 · <span class="diffStatAdd">+${sum.total_additions ?? 0}</span> / <span class="diffStatDel">-${sum.total_deletions ?? 0}</span></span>
        ${commitBadge}
        <div class="diffCatPills" role="tablist">
          ${[["all", `全部 (${allFiles.length})`], ["code", `代码 (${codeCount})`], ["config", `配置与契约 (${cfgCount})`]].map(([k, t]) => `<button type="button" class="diffCatBtn ${S.diffCat === k ? "active" : ""}" data-dcat="${k}">${t}</button>`).join("")}
        </div>
      </div>
      <div class="diffFilterRight">
        <input id="cmpFileSearch" type="search" value="${esc(S.diffFileSearch)}" placeholder="筛选文件…" aria-label="筛选差异文件">
        <label class="check m0 fs12"><input id="cmpDiffOnly" type="checkbox" ${S.diffOnlyChanges ? "checked" : ""}>仅显示差异行</label>
        <label class="check m0 fs12"><input id="cmpExpandAll" type="checkbox" ${S.diffExpandAll ? "checked" : ""}>展开全部</label>
      </div>
    </div>`;

    if (!allFiles.length) {
      node.innerHTML = `${filterBarHtml}<div class="diffExplorer"><p class="okBox" style="margin:14px;width:100%">基准 A 与对比 B 的全部代码文件与配置产物完全一致。</p></div>`;
      bindDiffExplorerControls();
      return;
    }

    const listHtml = filtered.length ? filtered.map((f) => {
      const bm = statusBadgeMeta(f.status);
      const sp = splitFilePath(f.path);
      const act = f.path === S.diffSelectedFile;
      return `<button type="button" class="diffFileItem ${act ? "active" : ""}" data-dfile="${esc(f.path)}" title="${esc(f.path)}">
        <span class="diffStBadge ${bm.cls}" title="${bm.label}">${bm.ch}</span>
        <span class="diffFileInfo"><b>${esc(sp.name)}</b><small class="mono">${esc(sp.dir || f.category || "")}</small></span>
        <span class="diffFileStats"><span class="diffStatAdd">+${f.additions ?? 0}</span><span class="diffStatDel">-${f.deletions ?? 0}</span></span>
      </button>`;
    }).join("") : '<p class="muted" style="padding:12px">无匹配差异文件</p>';

    const selectedEntry = filtered.find((f) => f.path === S.diffSelectedFile) || filtered[0] || null;
    const viewerHtml = S.diffExpandAll
      ? (filtered.length ? filtered.map(renderFileDiffCard).join("") : '<p class="muted" style="padding:14px">无匹配差异文件</p>')
      : (selectedEntry ? renderFileDiffCard(selectedEntry) : '<p class="muted" style="padding:14px">选择左侧文件查看差异</p>');

    node.innerHTML = `${filterBarHtml}
      <div class="diffExplorer">
        <div class="diffFileList" id="cmpDiffFileList">${listHtml}</div>
        <div class="diffViewerPane" id="cmpDiffViewer">${viewerHtml}</div>
      </div>`;

    bindDiffExplorerControls();
  }

  function bindDiffExplorerControls() {
    const node = $("cmpDiff");
    if (!node) return;
    node.querySelectorAll("[data-dcat]").forEach((b) => {
      b.onclick = () => { S.diffCat = b.dataset.dcat; S.diffSelectedFile = null; renderCmpDiff(S.cmpData); };
    });
    if ($("cmpFileSearch")) {
      $("cmpFileSearch").oninput = (e) => {
        S.diffFileSearch = e.target.value;
        const pos = e.target.selectionStart;
        renderCmpDiff(S.cmpData);
        const inp = $("cmpFileSearch");
        if (inp) { inp.focus(); try { inp.setSelectionRange(pos, pos); } catch (_err) { /* ignore */ } }
      };
    }
    if ($("cmpDiffOnly")) {
      $("cmpDiffOnly").onchange = (e) => { S.diffOnlyChanges = e.target.checked; renderCmpDiff(S.cmpData); };
    }
    if ($("cmpExpandAll")) {
      $("cmpExpandAll").onchange = (e) => { S.diffExpandAll = e.target.checked; renderCmpDiff(S.cmpData); };
    }
    node.querySelectorAll("[data-dfile]").forEach((b) => {
      b.onclick = () => {
        S.diffSelectedFile = b.dataset.dfile;
        if (S.diffExpandAll) {
          node.querySelectorAll("[data-dfile]").forEach((x) => x.classList.toggle("active", x === b));
          const card = node.querySelector(`[data-diff-card="${CSS.escape(S.diffSelectedFile)}"]`);
          if (card) card.scrollIntoView({ behavior: "smooth", block: "start" });
        } else {
          renderCmpDiff(S.cmpData);
        }
      };
    });
    node.querySelectorAll("[data-open-code]").forEach((b) => {
      b.onclick = () => {
        jumpToCodeFile(b.dataset.openCode);
      };
    });
  }

  // ------------------------------------------------------------------ TAB 6: 模型与导出 (models)
  function modelKey(m) { return `${m.run_id}::${m.ckpt_name}`; }

  function findModelByKey(k) {
    return (S.state?.models || []).find((m) => modelKey(m) === k) || null;
  }

  function getArtifactsState(m) {
    const k = modelKey(m);
    const cached = S.modelArtifacts[k] || {};
    return {
      sim2sim: cached.sim2sim !== undefined ? cached.sim2sim : (m.cached_sim2sim || null),
      exports: cached.exports !== undefined ? cached.exports : (m.cached_exports || {}),
      loaded: !!cached.loaded,
    };
  }

  function renderModelsTab() {
    const s = S.state;
    if (!s) return;
    const sortBy = $("modelSort").value;
    const onlyStar = $("starOnly").checked;
    const all = sortedModels(sortBy);
    const allByScore = sortedModels("score");
    const scored = allByScore.filter((m) => num(m.eval_score));
    const best = scored[0] || allByScore.find((m) => m.starred) || allByScore[0] || null;
    const shown = onlyStar ? all.filter((m) => m.starred) : all;

    // Auto-select best model on entry or if current selection disappeared
    if (!S.selectedModel || !all.some((m) => modelKey(m) === S.selectedModel)) {
      const def = (shown.length && best && shown.some((m) => modelKey(m) === modelKey(best)))
        ? best
        : (shown[0] || best || null);
      S.selectedModel = def ? modelKey(def) : null;
    }

    const sig = [
      all.map((m) => [
        m.run_id, m.ckpt_name, m.starred, m.label, m.eval_score,
        m.cached_sim2sim?.created_at || 0,
        Object.keys(m.cached_exports || {}).sort().join(","),
      ]),
      sortBy,
      onlyStar,
      S.selectedModel,
    ];
    if (!changed("models", sig)) return;

    // Left Bottom: 模型库 selectable vertical list
    $("modelsCount").textContent = shown.length ? `(${shown.length})` : "";
    $("modelsList").innerHTML = shown.length ? shown.map((m) => {
      const k = modelKey(m);
      const ek = esc(k);
      const isBest = best && k === modelKey(best);
      const isSel = k === S.selectedModel;
      const art = getArtifactsState(m);
      const expFormats = Object.keys(art.exports || {}).sort();
      return `<div class="mItem ${isSel ? "selected" : ""} ${isBest ? "isBest" : ""}" data-mk="${ek}" tabindex="0" role="button" aria-pressed="${isSel ? "true" : "false"}">
        <div class="mItemHead">
          <div class="mItemTitle">
            <span>${esc(m.ckpt_name)}</span>
            ${isBest ? '<span class="bestPill">🏆 最佳</span>' : ""}
            ${m.label ? `<span class="tag">${esc(m.label)}</span>` : ""}
          </div>
          <div class="mItemHeadBtns">
            <button type="button" class="starIconBtn ${m.starred ? "on" : ""}" data-star-k="${ek}" title="${m.starred ? "取消星标" : "设为星标"}" aria-label="${m.starred ? "取消星标" : "设为星标"}">${m.starred ? "★" : "☆"}</button>
            <button type="button" class="mDelIconBtn" data-del-k="${ek}" title="删除该模型文件" aria-label="删除模型">✕</button>
          </div>
        </div>
        <div class="mItemSub mono" title="${esc(m.run_id)} · ${esc(m.exp_id)}">${esc(m.run_id)} · ${esc(m.exp_id)}</div>
        <div class="mItemMeta">
          <span>评分 <b>${fmtNum(m.eval_score, 2)}</b></span>
          <span>Obs ${m.obs_dim ?? "—"} / Act ${m.action_dim ?? "—"}</span>
          <span>${fmtBytes(m.size_bytes)}</span>
          <span>${when(m.updated_at)}</span>
          ${art.sim2sim ? '<span class="mStatusPill">✓ Sim2Sim</span>' : ""}
          ${expFormats.map((f) => `<span class="mStatusPill exp">✓ ${esc(f.toUpperCase())}</span>`).join("")}
        </div>
      </div>`;
    }).join("") : '<p class="muted m0">暂无匹配模型。</p>';

    $("modelsList").querySelectorAll(".mItem").forEach((el) => {
      el.onclick = () => selectModel(el.dataset.mk);
      el.onkeydown = (e) => {
        if (e.key === "Enter" || e.key === " ") { e.preventDefault(); selectModel(el.dataset.mk); }
      };
    });
    $("modelsList").querySelectorAll("[data-star-k]").forEach((btn) => {
      btn.onclick = (e) => {
        e.stopPropagation();
        const m = findModelByKey(btn.dataset.starK);
        if (m) toggleModelStar(m);
      };
    });
    $("modelsList").querySelectorAll("[data-del-k]").forEach((btn) => {
      btn.onclick = (e) => {
        e.stopPropagation();
        const m = findModelByKey(btn.dataset.delK);
        if (m) deleteModel(m);
      };
    });

    renderModelInspector(best);
  }

  function selectModel(k) {
    if (!k) return;
    const changedSel = S.selectedModel !== k;
    S.selectedModel = k;
    S.sig.models = null;
    if (changedSel) {
      S.sig.simBox = null;
      S.sig.expBox = null;
      S.sig.schemaBox = null;
    }
    renderModelsTab();
  }

  async function toggleModelStar(m) {
    try {
      await api("/api/models/star", { method: "POST", body: { run_id: m.run_id, ckpt_name: m.ckpt_name, starred: !m.starred } });
      S.sig.models = null;
      await refresh();
    } catch (e) { fail("更新星标失败：" + e.message); }
  }

  async function editModelLabel(m) {
    try {
      const label = await ask("设置模型标签", m.label || "", "标签");
      if (label === null) return;
      await api("/api/models/star", { method: "POST", body: { run_id: m.run_id, ckpt_name: m.ckpt_name, label } });
      S.sig.models = null;
      await refresh();
    } catch (e) { fail("更新标签失败：" + e.message); }
  }

  async function deleteModel(m) {
    const scoreHint = num(m.eval_score) ? `（物理评分 ${fmtNum(m.eval_score, 2)}）` : "";
    const ok = window.confirm(
      `确定永久删除模型「${m.ckpt_name}」${scoreHint}？\n所属运行：${m.run_id}\n将同时删除磁盘上的 .pt 权重及关联导出/Sim2Sim 缓存，不可恢复。`
    );
    if (!ok) return;
    try {
      await api(`/api/models/${encodeURIComponent(m.run_id)}/${encodeURIComponent(m.ckpt_name)}`, { method: "DELETE" });
      const k = modelKey(m);
      delete S.modelArtifacts[k];
      if (S.selectedModel === k) S.selectedModel = null;
      S.sig.models = null;
      S.sig.inputs = null;
      S.sig.simBox = null;
      S.sig.expBox = null;
      S.sig.schemaBox = null;
      notice(`已删除模型：${m.ckpt_name} (${m.run_id})`);
      await refresh();
    } catch (e) { fail("删除模型失败：" + e.message); }
  }

  function renderModelInspector(bestModel) {
    const m = S.selectedModel ? findModelByKey(S.selectedModel) : null;
    if (!m) {
      $("inspectorEmpty").hidden = false;
      $("inspectorBody").hidden = true;
      return;
    }
    $("inspectorEmpty").hidden = true;
    $("inspectorBody").hidden = false;

    const k = modelKey(m);
    const isBest = Boolean(bestModel && k === modelKey(bestModel));
    const card = $("modelInspector");
    if (card) {
      card.classList.toggle("modelHeroGold", isBest);
      card.classList.toggle("modelHeroSelected", !isBest);
    }

    $("insName").textContent = m.ckpt_name;
    $("insBadges").innerHTML =
      `${isBest ? '<span class="bestPill">🏆 最佳模型</span>' : '<span class="selModelPill">当前选中</span>'}` +
      `${m.starred ? '<span class="pinPill">★ 星标</span>' : ""}` +
      `${m.label ? `<span class="tag">${esc(m.label)}</span>` : ""}`;

    const jumpBtn = $("insJumpBestBtn");
    if (jumpBtn) {
      if (!isBest && bestModel) {
        const bScore = num(bestModel.eval_score) ? ` · ${fmtNum(bestModel.eval_score, 2)}` : "";
        jumpBtn.textContent = `🏆 当前最佳：${bestModel.ckpt_name}${bScore} ↩`;
        jumpBtn.title = `最佳模型保持不变（${bestModel.run_id} / ${bestModel.ckpt_name}），点击切换回最佳模型`;
        jumpBtn.hidden = false;
        jumpBtn.onclick = () => selectModel(modelKey(bestModel));
      } else {
        jumpBtn.hidden = true;
      }
    }

    if ($("insScorePill")) {
      if (num(m.eval_score)) {
        $("insScorePill").hidden = false;
        $("insScorePill").innerHTML = `物理评分 <b>${fmtNum(m.eval_score, 2)}</b>`;
      } else {
        $("insScorePill").hidden = true;
      }
    }
    $("insSub").textContent = `${m.run_id} · ${m.exp_id} · Obs ${m.obs_dim ?? "—"} / Act ${m.action_dim ?? "—"} · ${fmtBytes(m.size_bytes)} · ${when(m.updated_at)}`;

    $("insStarBtn").textContent = m.starred ? "取消星标" : "★ 星标";
    $("insStarBtn").onclick = () => toggleModelStar(m);
    $("insLabelBtn").onclick = () => editModelLabel(m);
    if ($("insDeleteBtn")) $("insDeleteBtn").onclick = () => deleteModel(m);
    $("insRunBtn").onclick = () => openRun(m.run_id);

    $("insContinueBtn").onclick = () => continueFromModel(m);
    $("insVncBtn").onclick = () => openVncDrawer({ mode: "policy", run_id: m.run_id, ckpt_name: m.ckpt_name, exp_id: m.exp_id });

    syncInspectorActionState(m);
    renderInspectorResults(m);
    ensureModelArtifactsLoaded(m);
    ensureModelSchemaLoaded(m);
  }

  function syncInspectorActionState(m) {
    const k = modelKey(m);
    const art = getArtifactsState(m);
    const simOp = `sim2sim::${k}`;
    const simBusy = S.inflightOps.has(simOp);
    const hasSim = !!art.sim2sim;
    const simBtn = $("insSim2SimBtn");
    simBtn.disabled = simBusy;
    if (simBusy) {
      const sec = Math.max(0, Math.floor((Date.now() - (S.opStartedAt[simOp] || Date.now())) / 1000));
      simBtn.textContent = `验证中 ${sec}s…`;
    } else {
      simBtn.textContent = hasSim ? "↻ 重新验证 Sim2Sim" : "MuJoCo Sim2Sim 验证";
    }
    simBtn.onclick = () => runSim2Sim(m, hasSim);

    const fmt = $("insExportFmt").value || "bundle";
    const expOp = `export::${k}::${fmt}`;
    const expBusy = S.inflightOps.has(expOp);
    const cachedFmt = (art.exports || {})[fmt] || null;
    const expBtn = $("insExportBtn");
    expBtn.disabled = expBusy;
    if (expBusy) {
      const sec = Math.max(0, Math.floor((Date.now() - (S.opStartedAt[expOp] || Date.now())) / 1000));
      expBtn.textContent = `导出中 ${sec}s…`;
    } else {
      expBtn.textContent = cachedFmt ? "↻ 重新导出" : "导出";
    }
    expBtn.onclick = () => exportModel(m, fmt, !!cachedFmt);

    const quick = $("insExportQuick");
    if (quick) quick.innerHTML = "";
  }

  function sdkPillBadge(path) {
    const p = String(path || "");
    if (p.endsWith(".py")) return { label: "PY", cls: "py" };
    if (p.endsWith(".hpp") || p.endsWith(".cpp") || p.endsWith(".h")) return { label: "C++", cls: "cpp" };
    if (p.endsWith("CMakeLists.txt") || p.endsWith(".cmake")) return { label: "CMake", cls: "cpp" };
    if (p.endsWith(".md")) return { label: "MD", cls: "doc" };
    if (p.endsWith(".json")) return { label: "JSON", cls: "doc" };
    if (p.endsWith(".onnx")) return { label: "ONNX", cls: "bin" };
    if (p.endsWith(".ts")) return { label: "TS", cls: "bin" };
    return { label: "FILE", cls: "" };
  }

  async function toggleSdkFilePreview(m, fmt, cur, sf) {
    const k = modelKey(m);
    const slotKey = `${k}::${fmt}`;
    const prev = S.sdkPreview[slotKey];
    if (prev && prev.path === sf.path) {
      delete S.sdkPreview[slotKey];
      S.sig.expBox = null;
      renderInspectorResults(m);
      return;
    }
    const cacheKey = `${sf.preview_url}|${Math.round(cur.created_at || 0)}`;
    if (S.sdkTextCache[cacheKey] !== undefined) {
      S.sdkPreview[slotKey] = {
        path: sf.path,
        previewUrl: sf.preview_url,
        downloadUrl: sf.url,
        sizeBytes: sf.size_bytes,
        loading: false,
        text: S.sdkTextCache[cacheKey],
        error: "",
      };
      S.sig.expBox = null;
      renderInspectorResults(m);
      return;
    }
    S.sdkPreview[slotKey] = {
      path: sf.path,
      previewUrl: sf.preview_url,
      downloadUrl: sf.url,
      sizeBytes: sf.size_bytes,
      loading: true,
      text: "",
      error: "",
    };
    S.sig.expBox = null;
    renderInspectorResults(m);
    try {
      const resp = await fetch(sf.preview_url, { cache: "no-store" });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const text = await resp.text();
      S.sdkTextCache[cacheKey] = text;
      if (S.sdkPreview[slotKey]?.path === sf.path) {
        S.sdkPreview[slotKey] = { ...S.sdkPreview[slotKey], loading: false, text, error: "" };
        if (S.selectedModel === k) {
          S.sig.expBox = null;
          renderInspectorResults(m);
        }
      }
    } catch (e) {
      if (S.sdkPreview[slotKey]?.path === sf.path) {
        S.sdkPreview[slotKey] = { ...S.sdkPreview[slotKey], loading: false, error: e.message || String(e) };
        if (S.selectedModel === k) {
          S.sig.expBox = null;
          renderInspectorResults(m);
        }
      }
    }
  }

  function renderInspectorResults(m) {
    const k = modelKey(m);
    const art = getArtifactsState(m);
    const fmt = $("insExportFmt").value || "bundle";
    const simOp = `sim2sim::${k}`;
    const expOp = `export::${k}::${fmt}`;
    const simBusy = S.inflightOps.has(simOp);
    const expBusy = S.inflightOps.has(expOp);
    const simErr = S.opErrors[simOp] || "";
    const expErr = S.opErrors[expOp] || "";
    if ($("exportFor")) $("exportFor").textContent = `${m.run_id} / ${m.ckpt_name}`;

    // Left 50%: Sim2Sim card body (signature-guarded so <video> never resets on 2.5s poll!)
    const sim = art.sim2sim;
    const simSig = [k, simBusy, simErr, sim?.created_at || 0, sim?.video_url || "", !!sim?.cached, !!sim?.reused_bundle];
    if (changed("simBox", simSig)) {
      const box = $("sim2simBox");
      const simHead = $("simHeadBadges");
      if (simBusy) {
        if (simHead) simHead.innerHTML = '<span class="mStatusPill exp">运行中</span>';
        const sec = Math.max(0, Math.floor((Date.now() - (S.opStartedAt[simOp] || Date.now())) / 1000));
        box.innerHTML = `<p class="muted mt8">MuJoCo Sim2Sim 验证中 <span id="simElapsed">${sec}</span>s…</p>`;
      } else if (simErr) {
        if (simHead) simHead.innerHTML = "";
        box.innerHTML = `<p class="warnBox mt8">MuJoCo Sim2Sim 失败：${esc(simErr)}</p>`;
      } else if (sim) {
        const rep = sim.report || sim;
        const ok = sim.ok !== false && rep.ok !== false;
        const errVal = rep.parity_max_abs_err;
        const tiltVal = rep.mean_tilt_rad;
        const vUrl = sim.video_url
          ? `${sim.video_url}${sim.created_at ? `?v=${Math.round(sim.created_at)}` : ""}`
          : null;
        if (simHead) {
          simHead.innerHTML = [
            sim.cached ? '<span class="mStatusPill">已缓存</span>' : "",
            sim.reused_bundle ? '<span class="mStatusPill exp">复用 ONNX Bundle</span>' : "",
            sim.coalesced ? '<span class="mStatusPill exp">并发合并</span>' : "",
          ].filter(Boolean).join("");
        }
        box.innerHTML = `
          <p class="${ok ? "okBox" : "warnBox"} mt8">
            <b>${ok ? "✓ MuJoCo Sim2Sim 验证通过" : "✗ MuJoCo Sim2Sim 未通过"}</b>
            ${num(errVal) ? ` · ONNX 误差 ${fmtNum(errVal, 3)}` : ""}
            ${rep.error ? ` · ${esc(rep.error)}` : ""}
          </p>
          ${facts([
            ["ONNX 误差", fmtNum(errVal, 3)],
            ["存活率", pct(rep.survival_rate)],
            ["平均倾角 (rad)", fmtNum(tiltVal, 4)],
            ["步数 / 时长", `${rep.steps ?? "—"} 步 · ${num(rep.duration_s) ? rep.duration_s.toFixed(1) + "s" : "—"}`],
          ])}
          ${vUrl ? `<div class="videoCard mt8"><div class="row m0b"><small class="mono">${esc(sim.video_name || "sim2sim.mp4")}</small><a class="btnSm" href="${esc(sim.video_url)}" download>⬇ 下载视频</a></div><video controls playsinline preload="auto" src="${esc(vUrl)}"></video></div>` : ""}`;
      } else {
        if (simHead) simHead.innerHTML = "";
        box.innerHTML = `<div class="mt8">
          <p class="muted m0">该模型尚未执行 MuJoCo Sim2Sim 闭环验证。</p>
          <div class="actions mt8"><button type="button" id="simEmptyRunBtn" class="btnSm primary">▶ 立即运行 MuJoCo Sim2Sim 验证</button></div>
        </div>`;
        if ($("simEmptyRunBtn")) $("simEmptyRunBtn").onclick = () => runSim2Sim(m, false);
      }
    }

    // Left Top: Compact Export card body (zero SDK file pill wall)
    const exps = art.exports || {};
    const expKeys = Object.keys(exps).sort();
    const activeCur = expKeys.length ? (exps[fmt] || exps[expKeys[0]]) : null;
    const activeFmt = activeCur ? (activeCur.format || fmt) : fmt;
    const expSig = [
      k, fmt, activeFmt, expBusy, expErr,
      expKeys.map((fk) => [fk, exps[fk]?.created_at || 0, !!exps[fk]?.cached, exps[fk]?.sdk_version || 0]),
    ];
    if (changed("expBox", expSig)) {
      const box = $("exportBox");
      const expHead = $("expHeadBadges");
      if (expBusy) {
        if (expHead) expHead.innerHTML = '<span class="mStatusPill exp">导出中</span>';
        const sec = Math.max(0, Math.floor((Date.now() - (S.opStartedAt[expOp] || Date.now())) / 1000));
        box.innerHTML = `<p class="muted mt8 m0">正在导出 ${esc(fmt)} 并校验数值误差 <span id="expElapsed">${sec}</span>s…</p>`;
      } else if (expErr) {
        if (expHead) expHead.innerHTML = "";
        box.innerHTML = `<p class="warnBox mt8 m0">导出失败：${esc(expErr)}</p>`;
      } else if (expKeys.length) {
        const cur = exps[fmt] || exps[expKeys[0]];
        const curFmt = cur.format || fmt;
        const rep = cur.report || {}, ver = rep.verification || {};
        const ok = ver.verified !== false && cur.verified !== false;
        const files = cur.files || [];
        const sdkVer = Number(cur.sdk_version || rep.sdk_version || 0);
        if (expHead) {
          expHead.innerHTML = [
            sdkVer >= 2 && curFmt === "bundle" ? `<span class="mStatusPill">SDK v${sdkVer} · Python + C++17</span>` : "",
            cur.cached ? '<span class="mStatusPill exp">已缓存</span>' : "",
          ].filter(Boolean).join("");
        }

        const metaBits = [
          rep.arch ? String(rep.arch) : "",
          (rep.actor_dim !== undefined || rep.action_dim !== undefined) ? `Obs ${rep.actor_dim ?? "—"} / Act ${rep.action_dim ?? "—"}` : "",
          rep.opset_version !== undefined ? `opset ${rep.opset_version}` : "",
          ver.onnx_checker_ok !== undefined ? `ONNX ${ver.onnx_checker_ok ? "✓" : "✗"}` : "",
        ].filter(Boolean).join(" · ");

        const dlLabel = (f) => (f.name === "bundle.zip"
          ? `⬇ 下载 Bundle ZIP (${fmtBytes(f.size_bytes)})`
          : `⬇ ${f.name} (${fmtBytes(f.size_bytes)})`);
        const keepNames = curFmt === "bundle"
          ? new Set([cur.primary_file, "bundle.zip", "export_report.json"])
          : new Set([cur.primary_file, "policy.onnx", "policy.ts", "export_report.json"]);
        const dlFiles = [...files]
          .filter((f) => keepNames.has(f.name))
          .sort((a, b) => (b.name === cur.primary_file ? 1 : 0) - (a.name === cur.primary_file ? 1 : 0));

        box.innerHTML = `
          <div class="expStatusStrip ${ok ? "ok" : "warn"}">
            <span><b>${ok ? "✓ 数值一致性校验通过" : "✗ 校验未通过"}</b>${num(ver.onnx_max_abs_err) ? ` · ONNX ${fmtNum(ver.onnx_max_abs_err, 3)}` : ""}${num(ver.torchscript_max_abs_err) ? ` · TS ${fmtNum(ver.torchscript_max_abs_err, 3)}` : ""}</span>
            ${metaBits ? `<span class="expMetaInline">${esc(metaBits)}</span>` : ""}
          </div>
          <div class="actions mt8">${dlFiles.map((f) => `<a class="btnSm ${f.name === cur.primary_file ? "primary" : ""}" href="${esc(f.url)}" download>${esc(dlLabel(f))}</a>`).join("")}</div>
          ${curFmt === "bundle" && sdkVer >= 2 ? '<p class="expBundleCaption">含 policy.onnx · python/ · cpp/ · 自检脚本</p>' : ""}`;
      } else {
        if (expHead) expHead.innerHTML = "";
        box.innerHTML = '<p class="muted mt8 m0">尚未导出，选择格式并点击「导出」即可生成并自动缓存。</p>';
      }
    }
  }

  async function ensureModelArtifactsLoaded(m) {
    const k = modelKey(m);
    const cur = S.modelArtifacts[k];
    if (cur && (cur.loaded || cur.loading)) return;
    S.modelArtifacts[k] = { ...(cur || {}), loading: true };
    try {
      const res = await api(`/api/models/artifacts?run_id=${encodeURIComponent(m.run_id)}&ckpt_name=${encodeURIComponent(m.ckpt_name)}`);
      S.modelArtifacts[k] = {
        sim2sim: res.sim2sim ? { ...res.sim2sim, cached: true } : null,
        exports: Object.fromEntries(Object.entries(res.exports || {}).map(([fk, fv]) => [fk, { ...fv, cached: true }])),
        loaded: true,
        loading: false,
      };
      if (S.selectedModel === k) {
        syncInspectorActionState(m);
        renderInspectorResults(m);
      }
    } catch (_e) {
      S.modelArtifacts[k] = { ...(S.modelArtifacts[k] || {}), loading: false };
    }
  }

  async function ensureModelSchemaLoaded(m) {
    const k = modelKey(m);
    const sig = [k, m.run_id];
    if (!changed("schemaBox", sig)) return;
    S.schemaFor = `${m.run_id} / ${m.ckpt_name}`;
    $("schemaFor").textContent = S.schemaFor;
    $("schemaSearch").hidden = false;

    const cached = S.modelSchemas[m.run_id];
    if (cached) {
      applyModelSchemaData(cached);
      return;
    }
    $("schemaBox").innerHTML = '<p class="muted">正在读取 interface_schema.json …</p>';
    try {
      const d = await api(`/api/runs/${encodeURIComponent(m.run_id)}?log_tail=256`);
      const entry = { interface_schema: d.interface_schema, git_commit: d.git_commit, git_diff: d.git_diff };
      S.modelSchemas[m.run_id] = entry;
      if (S.selectedModel === k) applyModelSchemaData(entry);
    } catch (e) {
      if (S.selectedModel === k) $("schemaBox").innerHTML = `<p class="warnBox">${esc(e.message)}</p>`;
    }
  }

  function renderModelSchemaBox() {
    const schema = S.schemaData;
    const box = $("schemaBox");
    const chips = $("schemaSummaryChips");
    if (!box) return;
    if (!schema || typeof schema !== "object") {
      if (chips) chips.innerHTML = "";
      box.innerHTML = '<p class="muted m0">该运行尚未生成 interface_schema.json</p>';
      return;
    }

    const q = ($("schemaSearch")?.value || "").trim().toLowerCase();
    const groups = schema.obs_groups || {};
    const groupNames = Object.keys(groups);
    if (S.schemaObsGroup !== "all" && !groupNames.includes(S.schemaObsGroup)) {
      S.schemaObsGroup = "all";
    }
    const act = schema.action || {};
    const ctrlSpec = schema.control_spec || {};
    const ctrlGroups = Array.isArray(ctrlSpec.groups) ? ctrlSpec.groups : [];
    const actDetailByIdx = {};
    for (const cg of ctrlGroups) {
      const aIdxs = Array.isArray(cg.action_indices) ? cg.action_indices : [];
      const jNames = Array.isArray(cg.joint_names) ? cg.joint_names : [];
      aIdxs.forEach((ai, pos) => {
        actDetailByIdx[ai] = {
          group: cg.name || "",
          joint: jNames[pos] || "",
          mapper: cg.mapper_type || "",
          mode: cg.control_mode || "",
        };
      });
    }

    if (chips) {
      const summaryPairs = [
        ...groupNames.map((g) => [`${g} 维`, groups[g]?.dim ?? "—"]),
        ["动作维", act.dim ?? "—"],
        ["控制器", act.controller || "—"],
        ["Schema", schema.schema_version || "—"],
      ];
      chips.innerHTML = summaryPairs.map(([k, v]) => `<span class="schemaMetaChip"><span>${esc(k)}</span><b>${esc(String(v))}</b></span>`).join("");
    }

    // Left sub-pane: Inputs (Observations)
    const obsRows = [];
    let totalObsTerms = 0;
    for (const [g, info] of Object.entries(groups)) {
      if (S.schemaObsGroup !== "all" && S.schemaObsGroup !== g) continue;
      for (const t of info.terms || []) {
        totalObsTerms += 1;
        const colsStr = (t.columns || []).join(" ");
        if (q && !`${g} ${t.name} ${colsStr} ${t.unit || ""}`.toLowerCase().includes(q)) continue;
        obsRows.push(`<tr>
          <td><span class="tag running">${esc(g)}</span></td>
          <td class="mono">[${t.start}:${t.stop}]</td>
          <td class="mono colName" title="${esc((t.columns || []).join("\n"))}">${esc(t.name)}</td>
          <td class="colNum">${t.dim}</td>
          <td class="colNum">${t.history ?? 1}</td>
          <td class="colNum">${fmtNum(t.scale, 3)}</td>
          <td>${esc(t.unit || "—")}</td>
        </tr>`);
      }
    }

    // Right sub-pane: Outputs (Actions)
    const actCols = Array.isArray(act.columns) ? act.columns : [];
    const actRows = [];
    actCols.forEach((c, i) => {
      const det = actDetailByIdx[i];
      const mapText = det
        ? [det.mapper || act.mapper, det.mode].filter(Boolean).join(" / ")
        : [act.mapper, act.controller].filter(Boolean).join(" / ");
      if (q && !`action ${c} ${mapText} ${det?.joint || ""}`.toLowerCase().includes(q)) return;
      actRows.push(`<tr>
        <td class="mono">[${i}]</td>
        <td class="mono colName">${esc(c)}</td>
        <td class="colNum">1</td>
        <td class="colName">${esc(mapText || "—")}</td>
      </tr>`);
    });

    const obsDimLabel = S.schemaObsGroup === "all"
      ? groupNames.map((g) => `${g}:${groups[g]?.dim ?? 0}`).join(" · ")
      : `${S.schemaObsGroup}: ${groups[S.schemaObsGroup]?.dim ?? 0} 维`;
    const grpPillsHtml = groupNames.length > 1
      ? `<div class="schemaGrpPills" id="schemaGrpPills">
          <button type="button" class="schemaGrpBtn ${S.schemaObsGroup === "all" ? "active" : ""}" data-sg="all">全部</button>
          ${groupNames.map((g) => `<button type="button" class="schemaGrpBtn ${S.schemaObsGroup === g ? "active" : ""}" data-sg="${esc(g)}">${esc(g)}</button>`).join("")}
        </div>`
      : "";

    box.innerHTML = `<div class="schemaSplitGrid">
      <div class="schemaPane schemaPaneObs">
        <div class="schemaPaneHead">
          <span class="schemaPaneTitle">输入维度 · 观测 <small class="mono muted">(${esc(obsDimLabel || totalObsTerms + " 项")})</small></span>
          ${grpPillsHtml}
        </div>
        <div class="schemaPaneBody">
          <table class="schemaSplitTable">
            <thead><tr><th>组</th><th>切片</th><th>列 / 观测项</th><th class="colNum">维</th><th class="colNum">历史</th><th class="colNum">缩放</th><th>单位</th></tr></thead>
            <tbody>${obsRows.length ? obsRows.join("") : '<tr><td colspan="7" class="muted">无匹配观测列</td></tr>'}</tbody>
          </table>
        </div>
      </div>

      <div class="schemaPane schemaPaneAct">
        <div class="schemaPaneHead">
          <span class="schemaPaneTitle">输出维度 · 动作 <small class="mono muted">(${esc(String(act.dim ?? actCols.length))} 维)</small></span>
          ${act.controller ? `<span class="schemaMetaChip">${esc(act.controller)}</span>` : ""}
        </div>
        <div class="schemaPaneBody">
          <table class="schemaSplitTable">
            <thead><tr><th>索引</th><th>动作项</th><th class="colNum">维</th><th>映射 / 控制器</th></tr></thead>
            <tbody>${actRows.length ? actRows.join("") : '<tr><td colspan="4" class="muted">无匹配动作列</td></tr>'}</tbody>
          </table>
        </div>
      </div>
    </div>`;

    if ($("schemaGrpPills")) {
      $("schemaGrpPills").querySelectorAll("[data-sg]").forEach((btn) => {
        btn.onclick = () => {
          S.schemaObsGroup = btn.dataset.sg;
          renderModelSchemaBox();
        };
      });
    }
  }

  function applyModelSchemaData(entry) {
    S.schemaData = entry.interface_schema;
    const groups = S.schemaData?.obs_groups || {};
    S.schemaObsGroup = groups.policy ? "policy" : (Object.keys(groups)[0] || "all");
    renderModelSchemaBox();
    const gc = entry.git_commit;
    S.modelGitHtml = gc
      ? `<h3>该模型训练时的 Git 版本</h3>${facts([["提交", String(gc.commit || "").slice(0, 10)], ["分支", gc.branch || "HEAD"], ["工作区", gc.dirty ? "dirty" : "clean"]])}${entry.git_diff ? `<details><summary>训练时 git_diff.patch</summary><pre class="diffView">${diffHtml(entry.git_diff)}</pre></details>` : ""}`
      : "";
    renderGitPanels();
  }

  function continueFromModel(m) {
    if (S.expMap[m.exp_id]) selectEntry(m.exp_id);
    else if (S.exps.length) selectEntry(S.exps[0].id);
    $("mode").value = "transfer";
    onModeChange();
    const val = modelKey(m);
    if ([...$("input").options].some((o) => o.value === val)) $("input").value = val;
    renderPlan();
    show("launch");
    notice(`已预填热启动源模型：${m.run_id} / ${m.ckpt_name}`);
  }

  function startOpTicker(opKey, onTick) {
    S.opStartedAt[opKey] = Date.now();
    if (S.opTimers[opKey]) clearInterval(S.opTimers[opKey]);
    S.opTimers[opKey] = setInterval(() => {
      const sec = Math.max(0, Math.floor((Date.now() - S.opStartedAt[opKey]) / 1000));
      onTick(sec);
    }, 1000);
  }

  function stopOpTicker(opKey) {
    if (S.opTimers[opKey]) {
      clearInterval(S.opTimers[opKey]);
      delete S.opTimers[opKey];
    }
    delete S.opStartedAt[opKey];
  }

  async function exportModel(m, fmt, force = false) {
    const k = modelKey(m);
    const opKey = `export::${k}::${fmt}`;
    if (S.inflightOps.has(opKey)) return;
    S.inflightOps.add(opKey);
    delete S.opErrors[opKey];

    // Synchronous UI lock before any await
    if (S.selectedModel === k) {
      $("insExportBtn").disabled = true;
      $("insExportBtn").textContent = "导出中 0s…";
      S.sig.expBox = null;
      renderInspectorResults(m);
    }
    startOpTicker(opKey, (sec) => {
      if (S.selectedModel === k && ($("insExportFmt").value || "bundle") === fmt) {
        $("insExportBtn").textContent = `导出中 ${sec}s…`;
        if ($("expElapsed")) $("expElapsed").textContent = String(sec);
      }
    });

    try {
      const res = await api("/api/export", {
        method: "POST",
        body: { run_id: m.run_id, ckpt_name: m.ckpt_name, format: fmt, verify: true, force },
      });
      const prev = S.modelArtifacts[k] || { sim2sim: m.cached_sim2sim || null, exports: { ...(m.cached_exports || {}) }, loaded: true };
      prev.exports = { ...(prev.exports || {}), [fmt]: res };
      S.modelArtifacts[k] = prev;
      if (force) delete S.sdkPreview[`${k}::${fmt}`];
      notice(res.cached ? `已复用缓存产物：${res.primary_file || fmt}` : `导出完成：${res.primary_file || fmt}`);
      S.sig.models = null;
      refresh();
    } catch (e) {
      S.opErrors[opKey] = e.message;
    } finally {
      S.inflightOps.delete(opKey);
      stopOpTicker(opKey);
      if (S.selectedModel === k) {
        const latest = findModelByKey(k) || m;
        S.sig.expBox = null;
        syncInspectorActionState(latest);
        renderInspectorResults(latest);
      }
    }
  }

  async function runSim2Sim(m, force = false) {
    const k = modelKey(m);
    const opKey = `sim2sim::${k}`;
    if (S.inflightOps.has(opKey)) return;
    S.inflightOps.add(opKey);
    delete S.opErrors[opKey];

    // Synchronous UI lock before any await
    if (S.selectedModel === k) {
      $("insSim2SimBtn").disabled = true;
      $("insSim2SimBtn").textContent = "验证中 0s…";
      S.sig.simBox = null;
      renderInspectorResults(m);
      $("sim2simBox").scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
    startOpTicker(opKey, (sec) => {
      if (S.selectedModel === k) {
        $("insSim2SimBtn").textContent = `验证中 ${sec}s…`;
        if ($("simElapsed")) $("simElapsed").textContent = String(sec);
      }
    });

    try {
      const res = await api("/api/sim2sim", {
        method: "POST",
        body: { run_id: m.run_id, ckpt_name: m.ckpt_name, duration: 4.0, force },
      });
      const prev = S.modelArtifacts[k] || { sim2sim: null, exports: { ...(m.cached_exports || {}) }, loaded: true };
      prev.sim2sim = res;
      S.modelArtifacts[k] = prev;
      notice(res.cached ? "MuJoCo Sim2Sim 已命中缓存" : (res.reused_bundle ? "MuJoCo Sim2Sim 完成（已复用 ONNX Bundle）" : "MuJoCo Sim2Sim 验证完成"));
      S.sig.models = null;
      refresh();
    } catch (e) {
      S.opErrors[opKey] = e.message;
    } finally {
      S.inflightOps.delete(opKey);
      stopOpTicker(opKey);
      if (S.selectedModel === k) {
        const latest = findModelByKey(k) || m;
        S.sig.simBox = null;
        syncInspectorActionState(latest);
        renderInspectorResults(latest);
      }
    }
  }

  // ------------------------------------------------------------------ Global VNC 3D Drawer
  function openVncDrawer(preset = null) {
    $("vncBackdrop").hidden = false;
    $("vncDrawer").hidden = false;
    renderVncDrawerState();
    if (preset) {
      if (preset.mode) $("viewerMode").value = preset.mode;
      $("viewerModelWrap").hidden = $("viewerMode").value !== "policy";
      if (preset.exp_id && [...$("viewerExp").options].some((o) => o.value === preset.exp_id)) {
        $("viewerExp").value = preset.exp_id;
      }
      if (preset.run_id) {
        const key = `${preset.run_id}::${preset.ckpt_name || "model_best.pt"}`;
        const match = [...$("viewerModel").options].find((o) => o.value === key || o.value.startsWith(preset.run_id + "::"));
        if (match) $("viewerModel").value = match.value;
      }
    }
  }

  function closeVncDrawer() {
    $("vncBackdrop").hidden = true;
    $("vncDrawer").hidden = true;
  }

  function renderVncDrawerState() {
    const s = S.state;
    if (!s) return;
    const v = s.viewer || {};
    const isActive = Boolean(v.active && v.state && v.state !== "off");
    const map = { off: "未启动", starting: "启动中", ready: "运行中", job_gui: "训练任务画面" };
    $("viewerState").textContent = (map[v.state] || "未启动") + (v.exp_id ? " · " + v.exp_id : "") + (num(v.fps) ? ` · ${v.fps} FPS` : "");
    $("viewerState").className = "tag " + (isActive ? "running" : "queued");
    if ($("viewerStop")) $("viewerStop").disabled = !isActive;

    const ph = $("vncPlaceholder");
    const fr = $("vncDrawerFrame");
    if (ph && fr) {
      ph.hidden = isActive;
      fr.hidden = !isActive;
      if (isActive && !S.vncLoaded && !$("vncDrawer").hidden) {
        fr.src = VNC_URL;
        S.vncLoaded = true;
      } else if (!isActive && S.vncLoaded) {
        fr.src = "about:blank";
        S.vncLoaded = false;
      }
    }

    const err = $("viewerError");
    if (v.last_error) { err.hidden = false; err.textContent = v.last_error; } else err.hidden = true;
    if (changed("vncOpts", [S.exps.map((e) => e.id), (s.models || []).map((m) => modelKey(m))])) {
      fillSelect($("viewerExp"), S.exps.map((e) => [e.id, `${e.title || e.id} (${e.id})`]));
      const ms = sortedModels("score");
      fillSelect($("viewerModel"), ms.map((m) => [modelKey(m), `${m.starred ? "★ " : ""}${m.ckpt_name} · ${m.run_id}${num(m.eval_score) ? " · " + fmtNum(m.eval_score, 1) : ""}`]));
    }
    $("viewerModelWrap").hidden = $("viewerMode").value !== "policy";
  }

  async function startViewer(body) {
    try {
      await api("/api/viewer", { method: "POST", body: { action: "start", ...body } });
      notice("正在启动独立 3D 视图（DISPLAY=:99）…");
      refresh();
    } catch (e) { fail("启动 3D 视图失败：" + e.message); }
  }

  async function stopViewer() {
    try {
      await api("/api/viewer", { method: "POST", body: { action: "stop" } });
      notice("已停止 3D 视图并释放 GPU");
      refresh();
    } catch (e) { fail("停止 3D 视图失败：" + e.message); }
  }

  async function submitEval(runId) {
    try {
      const res = await api(`/api/runs/${encodeURIComponent(runId)}/eval`, { method: "POST", body: { record_video: true } });
      notice(`已提交物理评估与 MP4 录屏：${res.run_id}`);
      S.sig = {};
      refresh();
    } catch (e) { fail("提交评估失败：" + e.message); }
  }

  // ------------------------------------------------------------------ 4-Step Robot Onboarding Wizard
  function obSetError(msg) {
    const el = $("obError");
    if (!msg) { el.hidden = true; el.textContent = ""; return; }
    el.hidden = false;
    el.textContent = msg;
  }

  async function loadOnboardStatus() {
    try {
      const st = await api("/api/onboard/status");
      S.obStatus = st;
      renderObSwitcher();
      return st;
    } catch (_e) {
      return null;
    }
  }

  function renderObSwitcher() {
    const st = S.obStatus;
    const list = st?.available_robots || [];
    const wrap = $("obSwitchWrap");
    if (!list.length) { wrap.hidden = true; return; }
    wrap.hidden = false;
    fillSelect(
      $("obSwitchSelect"),
      list.map((r) => [r.id || r.name, `${r.id || r.name}${num(r.dof) ? ` (${r.dof}-DOF)` : ""}${r.id === st.active_robot ? " · 当前" : ""}`]),
      st.active_robot || ""
    );
  }

  async function openOnboardModal(startStep = 1) {
    S.obOpen = true;
    obSetError("");
    $("obBackdrop").hidden = false;
    $("onboardModal").hidden = false;
    setObStep(startStep);
    await loadOnboardStatus();
  }

  function closeOnboardModal() {
    S.obOpen = false;
    $("obBackdrop").hidden = true;
    $("onboardModal").hidden = true;
    if (location.hash === "#onboard") {
      try { history.replaceState(null, "", "#" + S.tab); } catch (_e) { /* ignore */ }
    }
  }

  function setObStep(step) {
    S.obStep = Math.max(1, Math.min(4, Number(step)));
    obSetError("");
    for (let i = 1; i <= 4; i++) {
      $(`obStep${i}`).hidden = i !== S.obStep;
    }
    document.querySelectorAll("#obSteps .obStepBtn").forEach((b) => {
      const n = Number(b.dataset.step);
      b.classList.toggle("active", n === S.obStep);
      b.classList.toggle("done", n < S.obStep);
    });
    $("obPrevBtn").hidden = S.obStep === 1 || S.obStep === 4;
    const nextBtn = $("obNextBtn");
    nextBtn.hidden = S.obStep === 4;
    if (S.obStep === 1) {
      nextBtn.disabled = !S.obInspect;
      nextBtn.textContent = "下一步 →";
    } else if (S.obStep === 2) {
      renderObStep2();
      nextBtn.disabled = S.obJoints.length === 0;
      nextBtn.textContent = "下一步 →";
    } else if (S.obStep === 3) {
      nextBtn.disabled = !S.obGen;
      nextBtn.textContent = "下一步 →";
    }
  }

  function applyInspectionData(ins) {
    S.obInspect = ins;
    S.obGen = null;
    $("obGenResult").hidden = true;
    obSetError("");

    // Normalize suggested_groups (supports {g: {name, control_mode, kp, kd, kv, ki, joints:[]}} or {g: [jointNames]})
    const jointToGroup = {};
    const sg = ins.suggested_groups || {};
    S.obGroupCtrl = {};
    if (Array.isArray(sg)) {
      for (const g of sg) {
        const gname = g.name || "joints";
        for (const jn of (g.joint_names || g.joints || [])) jointToGroup[jn] = gname;
        S.obGroupCtrl[gname] = {
          control_mode: g.control_mode || "position_pd",
          kp: num(g.kp) ? g.kp : 40.0,
          kd: num(g.kd) ? g.kd : 2.0,
          kv: num(g.kv) ? g.kv : 2.0,
          ki: num(g.ki) ? g.ki : 0.05,
        };
      }
    } else if (sg && typeof sg === "object") {
      for (const [k, v] of Object.entries(sg)) {
        if (Array.isArray(v)) {
          for (const jn of v) jointToGroup[jn] = k;
        } else if (v && typeof v === "object") {
          const gname = v.name || k;
          for (const jn of (v.joints || v.joint_names || [])) jointToGroup[jn] = gname;
          S.obGroupCtrl[gname] = {
            control_mode: v.control_mode || (gname.toLowerCase().includes("wheel") ? "velocity_pi" : "position_pd"),
            kp: num(v.kp) ? v.kp : 40.0,
            kd: num(v.kd) ? v.kd : 2.0,
            kv: num(v.kv) ? v.kv : 2.0,
            ki: num(v.ki) ? v.ki : 0.05,
          };
        } else if (typeof v === "string") {
          jointToGroup[k] = v;
        }
      }
    }

    const joints = ins.joints || [];
    S.obJoints = joints.map((j) => {
      const name = typeof j === "string" ? j : (j.name || "");
      let grp = j.suggested_group || jointToGroup[name];
      if (!grp) {
        const low = name.toLowerCase();
        if (low.includes("wheel")) grp = "wheels";
        else if (low.includes("leg") || low.includes("hip") || low.includes("knee")) grp = "legs";
        else if (low.includes("pole") || low.includes("pendulum") || low.includes("passive") || low.includes("free") || (num(j.effort) && j.effort <= 0)) grp = "passive";
        else if (low.includes("arm") || low.includes("turret") || low.includes("gimbal")) grp = "arm";
        else grp = "joints";
      }
      const isWheel = grp === "wheels" || name.toLowerCase().includes("wheel") || j.type === "continuous" || !!j.unlimited;
      const isPassive = grp === "passive" || grp === "pole" || grp === "poles" || (num(j.effort) && j.effort <= 0);
      const lo = num(j.lower) ? j.lower : (isWheel ? -1e6 : -1.5);
      const hi = num(j.upper) ? j.upper : (isWheel ? 1e6 : 1.5);
      const defPos = num(j.default_pos) ? j.default_pos : (lo <= 0 && hi >= 0 ? 0.0 : Number(((lo + hi) / 2).toFixed(3)));
      const effortVal = num(j.effort) ? j.effort : (num(j.max_torque) ? j.max_torque : (isPassive ? 0.0 : (isWheel ? 25.0 : 60.0)));
      return {
        name,
        group: grp,
        offset: num(j.offset) ? j.offset : 0.0,
        default_pos: defPos,
        lower: lo,
        upper: hi,
        max_vel: num(j.velocity) && j.velocity > 0 ? j.velocity : (num(j.max_vel) && j.max_vel > 0 ? j.max_vel : (isWheel ? 30.0 : 15.0)),
        max_torque: effortVal,
      };
    });

    ensureObGroupCtrls();

    if (num(ins.suggested_spawn_z)) {
      $("obSpawnZ").value = String(ins.suggested_spawn_z);
    }
    const isFix = Boolean(ins.suggested_fix_root_link);
    $("obFixRoot").checked = isFix;
    const ss = ins.suggested_sensors;
    if (ss && typeof ss === "object") {
      $("obSensImu").checked = Boolean(ss.imu);
      $("obSensEnc").checked = ss.encoder !== undefined ? Boolean(ss.encoder) : true;
      $("obSensContact").checked = Boolean(ss.contact);
      $("obSensRay").checked = Boolean(ss.raycaster);
    } else {
      $("obSensImu").checked = !isFix;
      $("obSensEnc").checked = true;
      $("obSensContact").checked = !isFix;
      $("obSensRay").checked = false;
    }

    // Normalize suggested_contacts
    const sc = ins.suggested_contacts || {};
    let sup = [], ill = [];
    if (Array.isArray(sc)) {
      for (const c of sc) {
        if (c.illegal) ill.push(...(c.body_patterns || c.links || []));
        else sup.push(...(c.body_patterns || c.links || []));
      }
    } else if (sc && typeof sc === "object") {
      sup = Array.isArray(sc.support) ? sc.support : [];
      ill = Array.isArray(sc.illegal) ? sc.illegal : [];
    }
    S.obSupport = new Set(sup);
    S.obIllegal = new Set(ill);

    // Pre-fill Step 3 robot ID / title from inspect heuristics
    const srcName = (ins.robot_name || ins.filename || (ins.asset_path || "").split("/").pop() || "custom_robot").replace(/\.[^.]+$/, "");
    let slug = (ins.suggested_robot_id || srcName).toLowerCase().replace(/[^a-z0-9_]+/g, "_").replace(/^_+|_+$/g, "");
    if (!/^[a-z]/.test(slug)) slug = "r_" + slug;
    slug = slug.slice(0, 32);
    $("obRobotId").value = slug;
    $("obRobotTitle").value = `${srcName} (${S.obJoints.length}-DOF)`;
    $("obRobotDesc").value = "";

    // Render Step 1 inspection summary
    const warns = ins.warnings || [];
    const resBox = $("obInspectResult");
    resBox.hidden = false;
    resBox.innerHTML = facts([
      ["模型格式", ins.asset_type || "—"],
      ["识别关节数", S.obJoints.length],
      ["刚体数", (ins.links || []).length],
      ["MJCF", ins.mjcf_path ? "已检测到" : "无"],
    ]) + `<small class="mono muted">${esc(ins.asset_path || "")}</small>`
      + (warns.length ? `<p class="warnBox">${warns.map(esc).join("\n")}</p>` : "");

    $("obNextBtn").disabled = S.obJoints.length === 0;
  }

  function ensureObGroupCtrls() {
    const groups = [...new Set(S.obJoints.map((j) => j.group || "joints"))];
    for (const g of groups) {
      if (!S.obGroupCtrl[g]) {
        const gl = g.toLowerCase();
        const grpJoints = S.obJoints.filter((j) => (j.group || "joints") === g);
        const allZeroEffort = grpJoints.length > 0 && grpJoints.every((j) => num(j.max_torque) && j.max_torque <= 0);
        const isPassive = allZeroEffort || /pole|pendulum|passive|free/.test(gl);
        const isW = gl.includes("wheel");
        const mode = isPassive ? "passive" : (isW ? "velocity_pi" : "position_pd");
        S.obGroupCtrl[g] = { control_mode: mode, kp: 40.0, kd: 2.0, kv: 2.0, ki: 0.05 };
      }
    }
    for (const k of Object.keys(S.obGroupCtrl)) {
      if (!groups.includes(k)) delete S.obGroupCtrl[k];
    }
    return groups;
  }

  function renderObStep2() {
    $("obJointCount").textContent = `共 ${S.obJoints.length} 个活动关节`;
    $("obJointsTbody").innerHTML = S.obJoints.map((j, i) => `
      <tr data-jidx="${i}">
        <td class="mono"><b>${esc(j.name)}</b></td>
        <td><input type="text" data-jf="group" value="${esc(j.group)}" style="width:96px"></td>
        <td><input type="number" step="0.01" data-jf="offset" value="${esc(j.offset)}"></td>
        <td><input type="number" step="0.01" data-jf="default_pos" value="${esc(j.default_pos)}"></td>
        <td><input type="number" step="0.05" data-jf="lower" value="${esc(j.lower)}"></td>
        <td><input type="number" step="0.05" data-jf="upper" value="${esc(j.upper)}"></td>
        <td><input type="number" step="1" data-jf="max_vel" value="${esc(j.max_vel)}"></td>
        <td><input type="number" step="1" data-jf="max_torque" value="${esc(j.max_torque)}"></td>
      </tr>`).join("");

    $("obJointsTbody").querySelectorAll("input[data-jf]").forEach((inp) => {
      inp.oninput = () => {
        const i = Number(inp.closest("tr").dataset.jidx);
        const f = inp.dataset.jf;
        if (f === "group") {
          S.obJoints[i].group = inp.value.trim() || "joints";
          renderObGroupsTable();
        } else {
          const v = Number(inp.value);
          if (Number.isFinite(v)) S.obJoints[i][f] = v;
        }
      };
    });

    renderObGroupsTable();
    renderObLinks();
  }

  function renderObGroupsTable() {
    const groups = ensureObGroupCtrls();
    $("obGroupsTbody").innerHTML = groups.map((g) => {
      const cnt = S.obJoints.filter((j) => (j.group || "joints") === g).length;
      const c = S.obGroupCtrl[g];
      const gainHtml = c.control_mode === "position_pd"
        ? `<span class="obGainRow"><small>kp</small><input type="number" step="1" data-gk="kp" value="${c.kp}"><small>kd</small><input type="number" step="0.1" data-gk="kd" value="${c.kd}"></span>`
        : c.control_mode === "velocity_pi"
          ? `<span class="obGainRow"><small>kv</small><input type="number" step="0.1" data-gk="kv" value="${c.kv}"><small>ki</small><input type="number" step="0.01" data-gk="ki" value="${c.ki}"></span>`
          : '<small class="muted">—</small>';
      return `
        <tr data-gname="${esc(g)}">
          <td class="mono"><b>${esc(g)}</b></td>
          <td>${cnt}</td>
          <td>
            <select data-gmode>
              <option value="position_pd" ${c.control_mode === "position_pd" ? "selected" : ""}>位置 PD</option>
              <option value="velocity_pi" ${c.control_mode === "velocity_pi" ? "selected" : ""}>速度 PI</option>
              <option value="direct_torque" ${c.control_mode === "direct_torque" ? "selected" : ""}>直接力矩</option>
              <option value="passive" ${c.control_mode === "passive" ? "selected" : ""}>被动 / 无驱动</option>
            </select>
          </td>
          <td>${gainHtml}</td>
        </tr>`;
    }).join("");

    $("obGroupsTbody").querySelectorAll("tr[data-gname]").forEach((tr) => {
      const g = tr.dataset.gname;
      tr.querySelector("[data-gmode]").onchange = (e) => {
        S.obGroupCtrl[g].control_mode = e.target.value;
        renderObGroupsTable();
      };
      tr.querySelectorAll("[data-gk]").forEach((inp) => {
        inp.oninput = () => {
          const v = Number(inp.value);
          if (Number.isFinite(v)) S.obGroupCtrl[g][inp.dataset.gk] = v;
        };
      });
    });
  }

  function renderObLinks() {
    const links = S.obInspect?.links || [];
    const build = (container, setObj) => {
      container.innerHTML = links.length
        ? links.map((lk) => {
            const name = typeof lk === "string" ? lk : (lk.name || "");
            return `<label class="obLinkChip"><input type="checkbox" value="${esc(name)}" ${setObj.has(name) ? "checked" : ""}>${esc(name)}</label>`;
          }).join("")
        : '<small class="muted">无刚体</small>';
      container.querySelectorAll("input[type=checkbox]").forEach((cb) => {
        cb.onchange = () => { if (cb.checked) setObj.add(cb.value); else setObj.delete(cb.value); };
      });
    };
    build($("obSupportLinks"), S.obSupport);
    build($("obIllegalLinks"), S.obIllegal);
  }

  async function uploadOnboardFile(file) {
    if (!file) return;
    obSetError("");
    const resBox = $("obInspectResult");
    resBox.hidden = false;
    resBox.innerHTML = `<p class="muted">正在上传并解析 ${esc(file.name)} (${fmtBytes(file.size)})…</p>`;
    try {
      const resp = await fetch(`/api/onboard/upload?filename=${encodeURIComponent(file.name)}`, {
        method: "POST",
        headers: { "Content-Type": "application/octet-stream", "X-Filename": encodeURIComponent(file.name) },
        body: file,
      });
      const text = await resp.text();
      const data = text ? JSON.parse(text) : {};
      if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
      applyInspectionData(data);
    } catch (e) {
      resBox.hidden = true;
      obSetError("上传解析失败：" + e.message);
    }
  }

  async function inspectOnboardPath() {
    const path = $("obPathInput").value.trim();
    if (!path) return obSetError("请输入模型文件路径");
    obSetError("");
    const resBox = $("obInspectResult");
    resBox.hidden = false;
    resBox.innerHTML = `<p class="muted">正在解析 ${esc(path)}…</p>`;
    try {
      const data = await api("/api/onboard/inspect_path", { method: "POST", body: { path } });
      applyInspectionData(data);
    } catch (e) {
      resBox.hidden = true;
      obSetError("解析失败：" + e.message);
    }
  }

  async function generateOnboardScaffold() {
    if (!S.obInspect) return obSetError("请先在第 1 步解析模型");
    const robot_id = $("obRobotId").value.trim();
    if (!/^[a-z][a-z0-9_]{1,31}$/.test(robot_id)) {
      return obSetError("机器人 ID 须以小写字母开头，仅含小写字母/数字/下划线（2–32 字符）");
    }
    obSetError("");
    const groups = ensureObGroupCtrls();
    const joint_groups = groups.map((g) => {
      const c = S.obGroupCtrl[g];
      return {
        name: g,
        control_mode: c.control_mode,
        kp: c.kp,
        kd: c.kd,
        kv: c.kv,
        ki: c.ki,
        joints: S.obJoints.filter((j) => (j.group || "joints") === g).map((j) => ({
          name: j.name,
          offset: j.offset,
          default_pos: j.default_pos,
          lower: j.lower,
          upper: j.upper,
          max_vel: j.max_vel,
          max_torque: j.max_torque,
        })),
      };
    });

    const payload = {
      robot_id,
      title: $("obRobotTitle").value.trim() || robot_id,
      description: $("obRobotDesc").value.trim(),
      asset_path: S.obInspect.asset_path,
      mjcf_path: S.obInspect.mjcf_path || null,
      base_body_name: S.obInspect.base_body_name || null,
      fix_root_link: $("obFixRoot").checked,
      sim_dt: Number($("obSimDt").value || 0.002),
      decimation: Math.max(1, Math.round(Number($("obDecimation").value || 10))),
      spawn_z: Number($("obSpawnZ").value || 0.55),
      joint_groups,
      contact_groups: { support: [...S.obSupport], illegal: [...S.obIllegal] },
      sensors: {
        imu: $("obSensImu").checked,
        encoder: $("obSensEnc").checked,
        contact: $("obSensContact").checked,
        raycaster: $("obSensRay").checked,
      },
      activate: $("obActivateCheck").checked,
    };

    const btn = $("obGenerateBtn");
    btn.disabled = true;
    $("obGenStatus").textContent = "正在生成 spec.py / baseline 实验（URDF 将自动转 PhysX USD）…";
    try {
      const res = await api("/api/onboard/generate", { method: "POST", body: payload });
      S.obGen = res;
      $("obGenStatus").textContent = "";
      $("obNextBtn").disabled = false;
      renderObGenResult(res);
      // Immediately refresh switcher dropdown right inside generate handler (no poll delay)
      await loadOnboardStatus();
      S.sig = {};
      S.tree = null;
      await Promise.all([refresh(), loadExperiments(true)]);
    } catch (e) {
      $("obGenStatus").textContent = "";
      obSetError("生成配置失败：" + e.message);
    } finally {
      btn.disabled = false;
    }
  }

  function renderObGenResult(res) {
    const box = $("obGenResult");
    box.hidden = false;
    box.innerHTML = `
      <p class="okBox">✓ 已生成 <b>${esc(res.robot_id)}</b>${res.activated ? " 并设为当前平台机器人" : "（草稿）"}</p>
      ${facts([["spec.py", (res.spec_path || "").split("/").slice(-3).join("/")], ["基线实验", res.experiment_id || "—"], ["USD 资产", (res.usd_path || "").split("/").pop() || "—"]])}
      <div class="actions">
        <button id="obViewSpecBtn" type="button" class="btnSm">查看 spec.py</button>
        <button id="obPoseVncBtn" type="button" class="btnSm">3D 零位预览</button>
        <button id="obRunSmokeBtn" type="button" class="btnSm primary">⚡ 30 秒冒烟体检</button>
      </div>
      <div id="obSmokeBox" class="mt8" hidden></div>`;

    $("obViewSpecBtn").onclick = () => {
      const rel = normalizeResearchRel(res.spec_path || "");
      closeOnboardModal();
      jumpToCodeFile(rel);
    };
    $("obPoseVncBtn").onclick = () => {
      closeOnboardModal();
      openVncDrawer({ mode: "pose", exp_id: res.experiment_id });
    };
    $("obRunSmokeBtn").onclick = () => runOnboardSmoke(res.experiment_id);

    // Populate Step 4 summary
    $("obDoneSummary").innerHTML = `
      <p class="okBox">机器人 <b>${esc(res.robot_id)}</b> 已就绪。</p>
      ${facts([["机器人 ID", res.robot_id], ["自由度", S.obJoints.length], ["基线实验", res.experiment_id || "—"], ["当前激活", res.activated ? "是" : "否"]])}`;
  }

  async function runOnboardSmoke(expId) {
    const box = $("obSmokeBox");
    if (!box) return;
    box.hidden = false;
    const t0 = Date.now();
    let lastPhase = "queued";
    let runId = null;
    const renderTicker = () => {
      const sec = Math.floor((Date.now() - t0) / 1000);
      box.innerHTML = `<p class="muted"><span class="tag ${tagCls(lastPhase)}">${phaseText(lastPhase)}</span> 冒烟执行中 ${sec}s…${runId ? ` <span class="mono fs12">${esc(runId)}</span>` : ""}</p>`;
    };
    renderTicker();
    const ticker = setInterval(renderTicker, 1000);
    try {
      const res = await api("/api/smoke", { method: "POST", body: { exp_id: expId, tag: "onboard-smoke" } });
      runId = res.run_id;
      S.obSmokeRunId = runId;
      renderTicker();
      for (let i = 0; i < 60; i++) {
        if (S.obSmokeRunId !== runId) { clearInterval(ticker); return; }
        await new Promise((r) => setTimeout(r, 2000));
        const d = await api(`/api/runs/${encodeURIComponent(runId)}?log_tail=1024`);
        const ph = d.run.phase;
        lastPhase = ph;
        if (ACTIVE_PHASES.includes(ph)) {
          renderTicker();
          continue;
        }
        clearInterval(ticker);
        const sm = d.smoke_report;
        if (sm) {
          const ok = String(sm.status || "").toUpperCase() === "PASS";
          box.innerHTML = `<p class="${ok ? "okBox" : "warnBox"}"><b>${ok ? "PASS ✓" : esc(sm.status || "FAIL")}</b> · NaN=${sm.nan_count ?? 0} · 饱和=${fmtNum(sm.action_saturation_pct, 1)}% · 奖励均值=${fmtNum(sm.reward_total_mean, 3)} (${num(sm.elapsed_s) ? sm.elapsed_s.toFixed(1) + "s" : ""})</p>`;
        } else {
          box.innerHTML = `<p class="warnBox">${phaseText(ph)}：${esc(d.run.error || "")}</p>`;
        }
        return;
      }
      clearInterval(ticker);
    } catch (e) {
      clearInterval(ticker);
      box.innerHTML = `<p class="warnBox">${esc(e.message)}</p>`;
    }
  }

  async function activateExistingRobot() {
    const rid = $("obSwitchSelect").value;
    if (!rid) return;
    obSetError("");
    $("obSwitchBtn").disabled = true;
    try {
      await api("/api/onboard/activate", { method: "POST", body: { robot_id: rid } });
      S.sig = {};
      S.tree = null;
      S.entry = null;
      await Promise.all([refresh(), loadExperiments(true), loadOnboardStatus()]);
      notice(`已切换当前机器人为 ${rid}`);
      closeOnboardModal();
    } catch (e) {
      obSetError("切换失败：" + e.message);
    } finally {
      $("obSwitchBtn").disabled = false;
    }
  }

  // ------------------------------------------------------------------ Refresh & Boot
  async function loadExperiments(force) {
    try {
      const prevEntry = S.entry && S.expMap[S.entry] ? S.expMap[S.entry] : null;
      const prevSnap = prevEntry ? JSON.stringify({ d: prevEntry.defaults, s: prevEntry.schema }) : "";
      const prevOverrides = {};
      if (prevEntry) {
        for (const f of editableFields(prevEntry)) {
          if (String(S.values[f.path]) !== String(f.default)) prevOverrides[f.path] = S.values[f.path];
        }
      }
      const d = await api(`/api/experiments${force ? "?refresh=1" : ""}`);
      S.exps = d.experiments || [];
      S.expMap = {};
      for (const e of S.exps) S.expMap[e.id] = e;
      if (d.robot) S.robot = d.robot;
      if (d.error) fail("实验扫描提示：" + d.error);
      S.sig.expCards = null;
      S.sig.ovHero = null;
      S.sig.codeSmokeSel = null;
      if ($("codeSmokeExp")) {
        fillSelect($("codeSmokeExp"), S.exps.map((e) => [e.id, `${e.id} · ${e.title || ""}`]));
      }
      if ((!S.entry || !S.expMap[S.entry]) && S.exps.length) {
        selectEntry(S.exps[0].id);
      } else if (S.entry && S.expMap[S.entry]) {
        const nextSnap = JSON.stringify({ d: S.expMap[S.entry].defaults, s: S.expMap[S.entry].schema });
        if (nextSnap !== prevSnap) {
          selectEntry(S.entry);
          // Re-apply any intentional in-progress user edits whose field still exists
          for (const [k, v] of Object.entries(prevOverrides)) {
            if (Object.prototype.hasOwnProperty.call(S.values, k)) {
              S.values[k] = v;
              const inp = document.querySelector(`[data-prow="${CSS.escape(k)}"] [data-val-inp]`);
              if (inp) {
                if (inp.type === "checkbox") inp.checked = Boolean(v);
                else inp.value = String(v);
              }
            }
          }
          renderPlan();
        } else {
          renderExpCards();
        }
      } else {
        renderExpCards();
      }
      renderAll();
      if (force) notice(`已刷新课程列表（${S.exps.length} 项）`);
    } catch (e) { fail("读取课程列表失败：" + e.message); }
  }

  function renderAll() {
    renderTopbar();
    renderVncDrawerState();
    if (S.state?.code_workspace) {
      S.codeWorkspace = { ...S.codeWorkspace, ...S.state.code_workspace };
      renderCodeQuickJump();
    } else if ($("ideNewTab") && S.state?.instance) {
      $("ideNewTab").href = codeWorkspaceUrl();
    }
    if (S.tab === "overview") renderOverviewTab();
    if (S.tab === "launch") { renderInputSelect(); renderQueue(); }
    if (S.tab === "jobs") renderJobsList();
    if (S.tab === "compare") renderCmpPicker();
    if (S.tab === "models") renderModelsTab();
  }

  async function refresh() {
    const e = ++S.epoch;
    try {
      const s = await api("/api/state");
      if (e !== S.epoch) return;
      S.state = s;
      if (s.robot) S.robot = s.robot;
      renderAll();
      renderInputSelect();
      if (S.tab === "jobs" && S.selectedRun) {
        const cur = (s.runs || []).find((r) => r.id === S.selectedRun);
        if (cur && (ACTIVE_PHASES.includes(cur.phase) || (S.detail && S.detail.run.phase !== cur.phase))) {
          loadDetail(S.selectedRun, false);
        }
      }
    } catch (_err) {
      $("health").textContent = "● 断开";
      $("health").className = "hBad";
    }
  }

  function onModeChange() {
    const t = $("mode").value === "transfer";
    $("inputWrap").hidden = !t;
    $("transferWrap").hidden = !t;
    if (!t) {
      $("transferTable").innerHTML = "";
      $("migrationHint").hidden = true;
      if ($("transferBand")) $("transferBand").hidden = true;
    }
    renderInputSelect();
    renderPlan();
  }

  function bindEvents() {
    for (const b of document.querySelectorAll("#mainNav button")) {
      b.onclick = () => show(b.dataset.tab);
    }
    initHeaderColorPicker();
    $("refresh").onclick = () => { S.sig = {}; refresh(); loadExperiments(false); loadGit(true); };
    $("hdrGitPill").onclick = () => {
      if (S.tab === "code" && S.codeTopDrawer === "git") {
        setCodeTopDrawer(null);
        return;
      }
      show("code");
      setCodeTopDrawer("git");
      if ($("codeGitDiffPre")) $("codeGitDiffPre").hidden = false;
      if ($("codeGitDiffToggle")) $("codeGitDiffToggle").textContent = "工作区 Diff ▴";
      loadGit(true);
    };
    $("hdrLiveJump").onclick = (e) => { if (e.target.dataset.rid) openRun(e.target.dataset.rid); };
    $("hdrLivePause").onclick = (e) => { if (e.target.dataset.rid) sendControl(e.target.dataset.rid, e.target.dataset.act); };
    $("hdrLiveStop").onclick = (e) => { if (e.target.dataset.rid) sendControl(e.target.dataset.rid, e.target.dataset.act); };

    // VNC Drawer
    $("openVncDrawerBtn").onclick = () => openVncDrawer();
    $("closeVncDrawerBtn").onclick = closeVncDrawer;
    $("vncBackdrop").onclick = closeVncDrawer;
    window.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape") {
        if (S.codeDropOpen) closeCodeDropMenus();
        else if (S.cmOpen) closeCourseModal();
        else if (S.obOpen) closeOnboardModal();
        else if (!$("vncDrawer").hidden) closeVncDrawer();
        else if ($("code").classList.contains("codeFullscreen")) {
          $("code").classList.remove("codeFullscreen");
          $("codeFullscreenBtn").textContent = "⛶ 全屏";
          syncCodeWorkspaceLayout();
        }
      }
    });
    document.addEventListener("click", (ev) => {
      if (S.codeDropOpen && !ev.target.closest?.(".codeDropWrap")) {
        closeCodeDropMenus();
      }
    });
    window.addEventListener("blur", () => {
      if (S.codeDropOpen) closeCodeDropMenus();
    });

    // Course Management Drawer & Modal events
    if ($("codeCoursesDrawerBtn")) {
      $("codeCoursesDrawerBtn").onclick = () => setCodeTopDrawer(S.codeTopDrawer === "courses" ? null : "courses");
    }
    if ($("codeCoursesDrawerClose")) $("codeCoursesDrawerClose").onclick = () => setCodeTopDrawer(null);
    if ($("codeCoursesRefresh")) $("codeCoursesRefresh").onclick = () => loadCourses(true);
    if ($("codeNewCourseBtn")) $("codeNewCourseBtn").onclick = () => openCourseModal();
    if ($("launchNewCourseBtn")) $("launchNewCourseBtn").onclick = () => openCourseModal();
    if ($("cmCloseBtn")) $("cmCloseBtn").onclick = closeCourseModal;
    if ($("cmCancelBtn")) $("cmCancelBtn").onclick = closeCourseModal;
    if ($("courseBackdrop")) $("courseBackdrop").onclick = closeCourseModal;
    if ($("cmModeTabs")) {
      $("cmModeTabs").querySelectorAll("[data-cmode]").forEach((b) => {
        b.onclick = () => setCourseModalMode(b.dataset.cmode);
      });
    }
    if ($("cmCourseId")) {
      $("cmCourseId").oninput = validateCourseIdInput;
      $("cmCourseId").addEventListener("keydown", (ev) => {
        if (ev.key === "Enter") { ev.preventDefault(); submitCreateCourse("edit"); }
      });
    }
    if ($("cmSubmitEdit")) $("cmSubmitEdit").onclick = () => submitCreateCourse("edit");
    if ($("cmSubmitLaunch")) $("cmSubmitLaunch").onclick = () => submitCreateCourse("launch");

    // Onboarding Wizard events
    if ($("codeOnboardBtn")) $("codeOnboardBtn").onclick = () => openOnboardModal();
    $("obCloseBtn").onclick = closeOnboardModal;
    $("obBackdrop").onclick = closeOnboardModal;
    $("obSwitchBtn").onclick = activateExistingRobot;
    document.querySelectorAll("#obSteps .obStepBtn").forEach((b) => {
      b.onclick = () => {
        const target = Number(b.dataset.step);
        if (target === 1 || (target === 2 && S.obInspect) || (target === 3 && S.obInspect) || (target === 4 && S.obGen)) {
          setObStep(target);
        }
      };
    });
    const dz = $("obDropzone"), fi = $("obFileInput");
    dz.onclick = () => fi.click();
    dz.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fi.click(); } });
    dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
    dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
    dz.addEventListener("drop", (e) => {
      e.preventDefault();
      dz.classList.remove("dragover");
      if (e.dataTransfer?.files?.[0]) uploadOnboardFile(e.dataTransfer.files[0]);
    });
    fi.onchange = () => { if (fi.files?.[0]) uploadOnboardFile(fi.files[0]); fi.value = ""; };
    $("obInspectPathBtn").onclick = inspectOnboardPath;
    $("obPathInput").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); inspectOnboardPath(); } });
    $("obGenerateBtn").onclick = generateOnboardScaffold;
    $("obPrevBtn").onclick = () => setObStep(S.obStep - 1);
    $("obNextBtn").onclick = () => setObStep(S.obStep + 1);
    $("obDoneOverview").onclick = () => { closeOnboardModal(); show("overview"); };
    $("obDoneCode").onclick = () => { closeOnboardModal(); show("code"); };
    $("obDoneLaunch").onclick = () => { closeOnboardModal(); show("launch"); };
    $("viewerMode").onchange = () => { $("viewerModelWrap").hidden = $("viewerMode").value !== "policy"; };
    $("viewerStart").onclick = () => {
      const body = { mode: $("viewerMode").value, exp_id: $("viewerExp").value, num_envs: Number($("viewerEnvs").value || 2) };
      if (body.mode === "policy") {
        const v = $("viewerModel").value;
        if (!v) return fail("请先选择回放模型");
        const [run_id, ckpt_name] = v.split("::");
        Object.assign(body, { run_id, ckpt_name });
      }
      startViewer(body);
    };
    $("viewerStop").onclick = stopViewer;

    $("allRuns").onclick = () => show("jobs");
    $("focusDetail").onclick = () => { if (S.focusRun) openRun(S.focusRun); };

    // Code Dev tab
    $("codeSidebarToggle").onclick = () => setCodeSidebar(!S.codeSidebarOpen);
    $("codeSidebarRefresh").onclick = () => loadTree(true);
    if ($("codeTreeRefresh")) $("codeTreeRefresh").onclick = () => loadTree(true);
    if ($("codeGitDrawerBtn")) $("codeGitDrawerBtn").onclick = () => setCodeTopDrawer(S.codeTopDrawer === "git" ? null : "git");
    $("codeGitDrawerClose").onclick = () => setCodeTopDrawer(null);
    $("codeToolsDrawerBtn").onclick = () => setCodeTopDrawer(S.codeTopDrawer === "tools" ? null : "tools");
    $("codeGitRefresh").onclick = () => loadGit(true);
    if ($("codeGitDiffToggle")) {
      $("codeGitDiffToggle").onclick = () => {
        const pre = $("codeGitDiffPre");
        pre.hidden = !pre.hidden;
        $("codeGitDiffToggle").textContent = pre.hidden ? "工作区 Diff ▾" : "工作区 Diff ▴";
      };
    }
    $("modeQuickBtn").onclick = () => setCodeMode("quick");
    $("modeVscodeBtn").onclick = () => setCodeMode("vscode");
    document.querySelectorAll("[data-qj-robot-file]").forEach((btn) => {
      btn.onclick = () => {
        closeCodeDropMenus();
        const r = S.robot?.name || S.state?.robot?.name || S.codeWorkspace?.robot;
        if (!r) return fail("尚未激活机器人");
        openFileInVsCode(`robots/${r}/${btn.dataset.qjRobotFile}`);
      };
    });
    if ($("qjCourseBtn")) {
      $("qjCourseBtn").onclick = (e) => {
        e.stopPropagation();
        setCodeDropMenu("course");
      };
    }
    if ($("qjTaskBtn")) {
      $("qjTaskBtn").onclick = (e) => {
        e.stopPropagation();
        setCodeDropMenu("task");
      };
    }
    if ($("qjCoreBtn")) {
      $("qjCoreBtn").onclick = (e) => {
        e.stopPropagation();
        setCodeDropMenu("core");
      };
    }
    $("quickReloadBtn").onclick = () => { if (S.codeFile) { S.codeDirty = false; openSourceFile(S.codeFile); } };
    $("quickSaveBtn").onclick = saveQuickSource;
    $("quickEditorArea").addEventListener("input", () => {
      S.codeDirty = $("quickEditorArea").value !== S.codeOriginal;
      syncQuickDirtyUi();
      updateQuickEditorMeta();
    });
    $("quickEditorArea").addEventListener("scroll", () => {
      if ($("quickLineNums")) $("quickLineNums").scrollTop = $("quickEditorArea").scrollTop;
    });
    $("quickEditorArea").addEventListener("keyup", updateQuickCursorPos);
    $("quickEditorArea").addEventListener("click", updateQuickCursorPos);
    $("quickEditorArea").addEventListener("select", updateQuickCursorPos);
    window.addEventListener("beforeunload", (ev) => {
      if (S.codeDirty) {
        ev.preventDefault();
        ev.returnValue = "";
      }
    });
    $("quickEditorArea").addEventListener("keydown", (ev) => {
      if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "s") {
        ev.preventDefault();
        if (S.codeFile && !$("quickSaveBtn").disabled) saveQuickSource();
      } else if (ev.key === "Tab") {
        ev.preventDefault();
        const ta = ev.target;
        const start = ta.selectionStart, end = ta.selectionEnd;
        ta.value = ta.value.slice(0, start) + "    " + ta.value.slice(end);
        ta.selectionStart = ta.selectionEnd = start + 4;
        ta.dispatchEvent(new Event("input"));
      }
    });
    $("codeFullscreenBtn").onclick = () => {
      const sec = $("code");
      const on = sec.classList.toggle("codeFullscreen");
      $("codeFullscreenBtn").textContent = on ? "✕ 退出全屏" : "⛶ 全屏";
      syncCodeWorkspaceLayout();
    };
    if ($("vscodeFrame")) {
      $("vscodeFrame").addEventListener("load", () => {
        syncCodeWorkspaceLayout();
        setTimeout(syncCodeWorkspaceLayout, 800);
      });
    }
    window.addEventListener("resize", () => {
      if (S.tab === "code") syncCodeWorkspaceLayout();
    });
    $("codeSmokeBtn").onclick = runInlineDevSmoke;
    $("copyGitClone").onclick = () => {
      const inst = instanceMeta();
      copyText(`git clone ${inst.ssh_host}:${inst.host_research_dir}`, "git clone 命令");
    };
    $("copyRemoteSsh").onclick = () => {
      const inst = instanceMeta();
      const dir = inst.host_research_dir.startsWith("/") ? inst.host_research_dir : `/${inst.host_research_dir}`;
      copyText(`vscode://vscode-remote/ssh-remote+${inst.ssh_host}${dir}`, "Remote SSH URI");
    };

    // Launch tab
    $("launchRefresh").onclick = () => { loadExperiments(true); loadCourses(true); };
    $("launchResetBtn").onclick = () => selectEntry(S.entry);
    $("launchParamSearch").oninput = filterLaunchParams;
    $("launchModOnly").onchange = filterLaunchParams;
    $("mode").onchange = onModeChange;
    $("input").onchange = () => {
      $("transferTable").innerHTML = "";
      $("migrationHint").hidden = true;
      if ($("transferBand")) $("transferBand").hidden = true;
      renderPlan();
    };
    if ($("transferBandClose")) $("transferBandClose").onclick = () => { $("transferBand").hidden = true; };
    $("transferMode").onchange = renderPlan;
    $("transferPreviewBtn").onclick = previewTransfer;
    $("smokeBtn").onclick = () => submitLaunch(true);
    $("submit").onclick = () => submitLaunch(false);
    if ($("launchQuickSubmit")) $("launchQuickSubmit").onclick = () => submitLaunch(false);

    // Jobs tab
    if ($("jobsFilterChips")) {
      $("jobsFilterChips").querySelectorAll("[data-jf]").forEach((b) => {
        b.onclick = () => setJobsFilter(b.dataset.jf);
      });
    }
    $("filter").oninput = () => { S.sig.list = null; renderJobsList(); };
    $("jobsGoCompare").onclick = () => { if (S.cmp.length) show("compare"); };
    if ($("jobsRefreshBtn")) {
      $("jobsRefreshBtn").onclick = () => { S.sig.list = null; refresh(); if (S.selectedRun) loadDetail(S.selectedRun, false); };
    }

    // Compare presets
    $("cmpRecent3").onclick = () => {
      const runs = (S.state?.runs || []).filter((r) => r.mode === "run");
      S.cmp = (runs.length ? runs : S.state?.runs || []).slice(0, 3).map((r) => r.id);
      updateJobsCompareBtn();
      loadCompare();
    };
    $("cmpSameSweep").onclick = () => {
      const sw = (S.state?.sweeps || [])[0];
      if (!sw || !(sw.run_ids || []).length) return fail("暂无 Sweep 批次");
      S.cmp = sw.run_ids.slice(0, 5);
      updateJobsCompareBtn();
      loadCompare();
    };
    $("cmpStarred").onclick = () => {
      const ids = [...new Set((S.state?.models || []).filter((m) => m.starred).map((m) => m.run_id))].slice(0, 5);
      if (!ids.length) return fail("暂无已标星模型，请先在「模型与导出」标星");
      S.cmp = ids;
      updateJobsCompareBtn();
      loadCompare();
    };
    $("cmpAddBtn").onclick = () => { const id = $("cmpAdd").value; if (id) { addCompare(id, true); loadCompare(); } };
    if ($("cmpIncludeSmoke")) $("cmpIncludeSmoke").onchange = () => { S.sig.cmpPicker = null; renderCmpPicker(); };
    $("cmpReload").onclick = loadCompare;
    $("cmpClear").onclick = () => { S.cmp = []; S.sig.list = null; updateJobsCompareBtn(); loadCompare(); };
    $("export").onclick = () => {
      if (!S.cmpData) return fail("请先加载对比数据");
      const a = document.createElement("a");
      a.href = URL.createObjectURL(new Blob([JSON.stringify(S.cmpData, null, 2)], { type: "application/json" }));
      a.download = `${S.robot?.name || "rl-lab-v3"}-compare.json`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 5000);
    };

    // Models tab
    $("modelSort").onchange = () => { S.sig.models = null; renderModelsTab(); };
    $("starOnly").onchange = () => { S.sig.models = null; renderModelsTab(); };
    $("insExportFmt").onchange = () => {
      const m = S.selectedModel ? findModelByKey(S.selectedModel) : null;
      if (m) {
        S.sig.expBox = null;
        syncInspectorActionState(m);
        renderInspectorResults(m);
      }
    };
    $("schemaSearch").oninput = () => { if (S.schemaData) renderModelSchemaBox(); };
    $("modelsJumpCode").onclick = (e) => { e.preventDefault(); e.stopPropagation(); show("code"); };
  }

  function applyHashRoute(opts = {}) {
    if (opts.fromHistory && location.hash === S._lastHandledHash) return;
    S._lastHandledHash = location.hash;
    const rawHash = decodeURIComponent(location.hash.slice(1));
    const eqIdx = rawHash.indexOf("=");
    const htab = eqIdx >= 0 ? rawHash.slice(0, eqIdx) : rawHash;
    const harg = eqIdx >= 0 ? rawHash.slice(eqIdx + 1) : "";
    if (htab === "onboard") {
      openOnboardModal(1);
      return;
    }
    if (S.obOpen) closeOnboardModal();
    const targetTab = TABS.includes(htab) ? htab : "overview";
    if (targetTab === "jobs" && harg) S.selectedRun = harg;
    if (targetTab === "compare" && harg) {
      S.cmp = harg.split(",").filter(Boolean).slice(0, 5);
      updateJobsCompareBtn();
    }
    if (targetTab === "code" && harg) {
      const rel = normalizeResearchRel(harg);
      S.codeFile = rel;
      show("code", { fromHistory: !!opts.fromHistory, deferVsCodeLoad: S.codeMode === "vscode" && !S.vscodeLoaded });
      if (S.codeMode === "vscode") openFileInVsCode(rel, { silent: true });
      else openSourceFile(rel);
      return;
    }
    show(targetTab, { fromHistory: !!opts.fromHistory });
  }

  async function init() {
    bindEvents();
    syncCodeModeDom();
    window.addEventListener("popstate", () => applyHashRoute({ fromHistory: true }));
    window.addEventListener("hashchange", () => applyHashRoute({ fromHistory: true }));
    const rawHash = decodeURIComponent(location.hash.slice(1));
    const eqIdx = rawHash.indexOf("=");
    const htab = eqIdx >= 0 ? rawHash.slice(0, eqIdx) : rawHash;
    const harg = eqIdx >= 0 ? rawHash.slice(eqIdx + 1) : "";
    const startTab = TABS.includes(htab) ? htab : "overview";
    if (startTab === "jobs" && harg) S.selectedRun = harg;
    if (startTab === "compare" && harg) S.cmp = harg.split(",").filter(Boolean).slice(0, 5);
    if (startTab === "code" && harg) S.codeFile = normalizeResearchRel(harg);

    show(startTab, { replace: true, fromInit: true, deferVsCodeLoad: startTab === "code" && !!harg && S.codeMode === "vscode" && !S.vscodeLoaded });
    await Promise.all([refresh(), loadExperiments(false)]);
    if (!S._userNavigated && startTab === "code" && harg) {
      if (S.codeMode === "vscode") openFileInVsCode(S.codeFile, { silent: true });
      else openSourceFile(S.codeFile);
    }
    loadCourses(false);
    setInterval(refresh, 2500);

    // Auto-open onboarding wizard ONLY on #onboard or uninitialized container
    if (htab === "onboard") {
      openOnboardModal(1);
    } else {
      loadOnboardStatus().then((st) => {
        if (st && st.initialized === false) openOnboardModal(1);
      });
    }
  }

  // Expose light debugging/testing handle (zero side effects)
  window.__RLStudio = {
    getTab: () => S.tab,
    getCharts: () => ({ overview: S.ovChart, jobs: S.detailChart, compare: S.cmpChart }),
    show,
    openVncDrawer,
    openOnboardModal,
    closeOnboardModal,
  };

  document.addEventListener("DOMContentLoaded", init);
})();
