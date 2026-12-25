/* RL-Lab v3 · Interactive High-DPI HTML5 Canvas Chart Engine (Zero Dependencies)
 * Features:
 * - Drag-to-zoom (X horizontal or 2D box), Mouse wheel zoom (X around cursor; Shift+wheel Y)
 * - Drag pan (Shift+drag or middle-mouse drag), double-click or Reset button
 * - EMA smoothing slider (0.00–0.95) rendering faint raw + solid smoothed curve
 * - Outlier clip toggle (去极值 P2~P98), Manual Y min/max inputs, Log Y toggle
 * - 2x2 multi-metric grid mode (each pane independently zoomable & switchable)
 * - Crosshair vertical guide + floating sorted hover tooltip, clickable series legend
 * - Export PNG (crisp HiDPI) & Export CSV
 */
(() => {
  "use strict";

  const PALETTE = ["#1165bc", "#137875", "#c46723", "#7b4fc9", "#c92d20", "#0f7c72"];
  const PRIORITY_METRICS = [
    "ep_return_mean",
    "mean_reward",
    "rollout/fps",
    "loss/value",
    "loss/surrogate",
    "ep_len_mean",
    "train/kl",
    "loss/entropy",
    "train/lr",
  ];

  function isNum(v) {
    return typeof v === "number" && Number.isFinite(v);
  }

  function fmtNum(v, digits = 3) {
    if (!isNum(v)) return "—";
    const a = Math.abs(v);
    if (a >= 1e5 || (a > 0 && a < 1e-3)) return v.toExponential(2);
    return String(Number(v.toFixed(digits)));
  }

  function esc(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function emaSmooth(points, alpha) {
    if (!alpha || alpha <= 0 || points.length < 2) return points;
    const a = Math.min(0.98, Math.max(0, alpha));
    let s = points[0].y;
    const out = new Array(points.length);
    for (let i = 0; i < points.length; i++) {
      s = a * s + (1 - a) * points[i].y;
      out[i] = { x: points[i].x, y: s };
    }
    return out;
  }

  function percentile(sorted, p) {
    if (!sorted.length) return 0;
    const idx = Math.max(0, Math.min(sorted.length - 1, (sorted.length - 1) * p));
    const lo = Math.floor(idx), hi = Math.ceil(idx);
    if (lo === hi) return sorted[lo];
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
  }

  function extractSeriesForMetric(runsData, metric) {
    // runsData: [{ id, label, color?, history?: [...], curves?: { iterations, series } }]
    const out = [];
    runsData.forEach((r, idx) => {
      const pts = [];
      if (r.curves && r.curves.iterations && r.curves.series) {
        const xs = r.curves.iterations;
        const ys = r.curves.series[metric] || [];
        const n = Math.min(xs.length, ys.length);
        for (let i = 0; i < n; i++) {
          if (isNum(ys[i]) && isNum(xs[i])) pts.push({ x: xs[i], y: ys[i] });
        }
      } else if (Array.isArray(r.history)) {
        for (let i = 0; i < r.history.length; i++) {
          const row = r.history[i];
          const y = row[metric];
          if (!isNum(y)) continue;
          const x = isNum(row.iteration) ? row.iteration : isNum(row.iter) ? row.iter : isNum(row.step) ? row.step : i;
          pts.push({ x, y });
        }
      }
      out.push({
        id: r.id,
        label: r.label || r.id,
        color: r.color || PALETTE[idx % PALETTE.length],
        raw: pts,
      });
    });
    return out;
  }

  function collectAllMetrics(runsData) {
    const set = new Set();
    for (const r of runsData || []) {
      if (r.curves && r.curves.series) {
        for (const k of Object.keys(r.curves.series)) set.add(k);
      } else if (Array.isArray(r.history)) {
        for (const row of r.history) {
          for (const [k, v] of Object.entries(row)) {
            if (["iteration", "iter", "step", "ts", "time", "elapsed_s"].includes(k)) continue;
            if (isNum(v)) set.add(k);
          }
        }
      }
    }
    const all = Array.from(set);
    return [
      ...PRIORITY_METRICS.filter((k) => set.has(k)),
      ...all.filter((k) => !PRIORITY_METRICS.includes(k)).sort(),
    ];
  }

  // Single interactive high-DPI canvas plot pane
  class PlotPane {
    constructor(hostEl, cfg) {
      this.host = hostEl;
      this.cfg = cfg;
      this.series = []; // [{ id, label, color, raw: [{x,y}] }]
      this.hidden = cfg.hiddenMap || {};
      this.xDomain = null; // [min, max] or null (auto)
      this.yDomain = null; // [min, max] or null (auto)
      this.drag = null; // { mode: 'zoom'|'pan', x0, y0, x1, y1, startXDom, startYDom }
      this.hoverX = null; // data x or null
      this.hoverPx = null; // { x, y }
      this.pad = { l: 58, r: 16, t: 14, b: 28 };
      this.lastLayout = { x0: 0, x1: 1, y0: 0, y1: 1, w: 600, h: 240 };

      this.host.innerHTML = `
        <div class="rlc-stage" style="height:${cfg.height || 250}px" title="拖拽框选缩放 · 滚轮 X 缩放 / Shift+滚轮 Y 缩放 · Shift+拖拽平移 · 双击重置">
          <canvas class="rlc-canvas"></canvas>
          <div class="rlc-tip" hidden></div>
        </div>
      `;
      this.stage = this.host.querySelector(".rlc-stage");
      this.canvas = this.host.querySelector(".rlc-canvas");
      this.tip = this.host.querySelector(".rlc-tip");
      this.ctx = this.canvas.getContext("2d");

      this._bindEvents();
      this._ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver(() => this.draw()) : null;
      if (this._ro) this._ro.observe(this.stage);
    }

    setSeries(series) {
      this.series = series || [];
      this.draw();
    }

    isZoomed() {
      return !!(this.xDomain || this.yDomain);
    }

    resetZoom() {
      this.xDomain = null;
      this.yDomain = null;
      this.draw();
      if (this.cfg.onZoomChange) this.cfg.onZoomChange();
    }

    _toPlotY(v) {
      if (this.cfg.getLogY()) {
        if (!isNum(v) || v <= 0) return null;
        return Math.log10(v);
      }
      return isNum(v) ? v : null;
    }

    _fromPlotY(pv) {
      return this.cfg.getLogY() ? Math.pow(10, pv) : pv;
    }

    _visibleSeries() {
      const alpha = this.cfg.getSmooth();
      const out = [];
      for (const s of this.series) {
        if (this.hidden[s.id]) continue;
        const smoothed = emaSmooth(s.raw, alpha);
        out.push({ ...s, smoothed });
      }
      return out;
    }

    _computeDomains(vis) {
      let x0 = Infinity, x1 = -Infinity;
      for (const s of vis) {
        for (const p of s.raw) {
          if (p.x < x0) x0 = p.x;
          if (p.x > x1) x1 = p.x;
        }
      }
      if (!Number.isFinite(x0)) {
        return { empty: true, x0: 0, x1: 1, y0: 0, y1: 1 };
      }
      if (this.xDomain) {
        [x0, x1] = this.xDomain;
      }
      if (x0 === x1) { x0 -= 1; x1 += 1; }

      const manMin = this.cfg.getManualYMin();
      const manMax = this.cfg.getManualYMax();
      const logY = this.cfg.getLogY();

      let y0, y1;
      if (this.yDomain) {
        [y0, y1] = this.yDomain;
      } else {
        const ys = [];
        for (const s of vis) {
          const pts = this.cfg.getSmooth() > 0 ? s.smoothed : s.raw;
          for (const p of pts) {
            if (p.x < x0 || p.x > x1) continue;
            const py = this._toPlotY(p.y);
            if (py !== null) ys.push(py);
          }
          // Also include raw if not clipping outliers
          if (!this.cfg.getClip() && this.cfg.getSmooth() > 0) {
            for (const p of s.raw) {
              if (p.x < x0 || p.x > x1) continue;
              const py = this._toPlotY(p.y);
              if (py !== null) ys.push(py);
            }
          }
        }
        if (!ys.length) {
          y0 = 0; y1 = 1;
        } else {
          ys.sort((a, b) => a - b);
          if (this.cfg.getClip() && ys.length >= 8) {
            y0 = percentile(ys, 0.02);
            y1 = percentile(ys, 0.98);
          } else {
            y0 = ys[0];
            y1 = ys[ys.length - 1];
          }
          if (y0 === y1) {
            const d = Math.abs(y0) * 0.1 || 1;
            y0 -= d; y1 += d;
          }
          const pad = (y1 - y0) * 0.08;
          y0 -= pad; y1 += pad;
        }
      }

      if (isNum(manMin)) {
        const pm = logY ? (manMin > 0 ? Math.log10(manMin) : y0) : manMin;
        y0 = pm;
      }
      if (isNum(manMax)) {
        const pm = logY ? (manMax > 0 ? Math.log10(manMax) : y1) : manMax;
        y1 = pm;
      }
      if (y1 <= y0) y1 = y0 + 1;

      return { empty: false, x0, x1, y0, y1 };
    }

    draw() {
      const rect = this.stage.getBoundingClientRect();
      const w = Math.max(240, Math.round(rect.width || this.stage.clientWidth || 560));
      const h = Math.max(150, Math.round(rect.height || this.stage.clientHeight || 240));
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      if (this.canvas.width !== Math.round(w * dpr) || this.canvas.height !== Math.round(h * dpr)) {
        this.canvas.width = Math.round(w * dpr);
        this.canvas.height = Math.round(h * dpr);
        this.canvas.style.width = w + "px";
        this.canvas.style.height = h + "px";
      }

      const ctx = this.ctx;
      ctx.save();
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      // Clean light background
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, w, h);

      const vis = this._visibleSeries();
      const dom = this._computeDomains(vis);
      const { l, r, t, b } = this.pad;
      const iw = Math.max(10, w - l - r);
      const ih = Math.max(10, h - t - b);
      this.lastLayout = { ...dom, w, h, l, r, t, b, iw, ih };

      this.stage.dataset.zoomed = this.isZoomed() ? "true" : "false";
      this.stage.dataset.xrange = dom.empty ? "" : `${dom.x0.toFixed(2)},${dom.x1.toFixed(2)}`;
      this.stage.dataset.yrange = dom.empty ? "" : `${this._fromPlotY(dom.y0).toFixed(4)},${this._fromPlotY(dom.y1).toFixed(4)}`;

      if (dom.empty) {
        ctx.fillStyle = "#617789";
        ctx.font = '13px "Segoe UI", "Microsoft YaHei", sans-serif';
        ctx.textAlign = "center";
        ctx.fillText(this.cfg.emptyText || "暂无可绘制曲线数据", w / 2, h / 2);
        ctx.restore();
        return;
      }

      const sx = (x) => l + ((x - dom.x0) / (dom.x1 - dom.x0)) * iw;
      const sy = (py) => t + ih - ((py - dom.y0) / (dom.y1 - dom.y0)) * ih;

      // Subtle plot frame gradient
      const grad = ctx.createLinearGradient(0, t, 0, t + ih);
      grad.addColorStop(0, "#ffffff");
      grad.addColorStop(1, "#f4fafb");
      ctx.fillStyle = grad;
      ctx.fillRect(l, t, iw, ih);

      // Grid lines & ticks
      ctx.strokeStyle = "#e2ebf2";
      ctx.lineWidth = 1;
      ctx.fillStyle = "#617789";
      ctx.font = "11px Consolas, monospace";

      const yTicks = 5;
      for (let i = 0; i <= yTicks; i++) {
        const py = dom.y0 + ((dom.y1 - dom.y0) * i) / yTicks;
        const y = Math.round(sy(py)) + 0.5;
        ctx.beginPath();
        ctx.moveTo(l, y);
        ctx.lineTo(l + iw, y);
        ctx.stroke();
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        const disp = this._fromPlotY(py);
        ctx.fillText(fmtNum(disp, 2), l - 6, y);
      }

      const xTicks = Math.min(6, Math.max(3, Math.floor(iw / 95)));
      for (let i = 0; i <= xTicks; i++) {
        const xv = dom.x0 + ((dom.x1 - dom.x0) * i) / xTicks;
        const x = Math.round(sx(xv)) + 0.5;
        ctx.beginPath();
        ctx.moveTo(x, t);
        ctx.lineTo(x, t + ih);
        ctx.stroke();
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        ctx.fillText(String(Math.round(xv)), x, t + ih + 6);
      }

      // Plot border
      ctx.strokeStyle = "#cedce8";
      ctx.strokeRect(l + 0.5, t + 0.5, iw - 1, ih - 1);

      // Clip curves inside plot area
      ctx.save();
      ctx.beginPath();
      ctx.rect(l, t, iw, ih);
      ctx.clip();

      const alpha = this.cfg.getSmooth();
      const drawLine = (pts, color, lineWidth, opacity) => {
        if (!pts.length) return;
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = lineWidth;
        ctx.globalAlpha = opacity;
        ctx.lineJoin = "round";
        ctx.lineCap = "round";
        ctx.beginPath();
        let started = false;
        for (let i = 0; i < pts.length; i++) {
          const p = pts[i];
          const py = this._toPlotY(p.y);
          if (py === null) { started = false; continue; }
          const px = sx(p.x), cy = sy(py);
          if (!started) { ctx.moveTo(px, cy); started = true; }
          else ctx.lineTo(px, cy);
        }
        ctx.stroke();
        if (pts.length === 1) {
          const py = this._toPlotY(pts[0].y);
          if (py !== null) {
            ctx.fillStyle = color;
            ctx.beginPath();
            ctx.arc(sx(pts[0].x), sy(py), 4, 0, Math.PI * 2);
            ctx.fill();
          }
        }
        ctx.restore();
      };

      for (const s of vis) {
        if (alpha > 0) {
          drawLine(s.raw, s.color, 1.15, 0.22);
          drawLine(s.smoothed, s.color, 2.25, 1.0);
        } else {
          drawLine(s.raw, s.color, 2.2, 1.0);
        }
      }

      // Drag zoom selection box
      if (this.drag && this.drag.mode === "zoom") {
        const bx = Math.min(this.drag.x0, this.drag.x1);
        const bw = Math.abs(this.drag.x1 - this.drag.x0);
        const is2D = Math.abs(this.drag.y1 - this.drag.y0) > 26 && bw > 12;
        const by = is2D ? Math.min(this.drag.y0, this.drag.y1) : t;
        const bh = is2D ? Math.abs(this.drag.y1 - this.drag.y0) : ih;
        ctx.fillStyle = "rgba(17, 101, 188, 0.14)";
        ctx.fillRect(bx, by, bw, bh);
        ctx.strokeStyle = "#1165bc";
        ctx.lineWidth = 1.25;
        ctx.setLineDash([4, 3]);
        ctx.strokeRect(bx + 0.5, by + 0.5, bw, bh);
        ctx.setLineDash([]);
      }

      // Hover crosshair + dots
      if (this.hoverX !== null && !this.drag) {
        const hx = sx(this.hoverX);
        if (hx >= l && hx <= l + iw) {
          ctx.strokeStyle = "#85a7c4";
          ctx.lineWidth = 1;
          ctx.setLineDash([4, 3]);
          ctx.beginPath();
          ctx.moveTo(hx, t);
          ctx.lineTo(hx, t + ih);
          ctx.stroke();
          ctx.setLineDash([]);

          for (const s of vis) {
            const pts = alpha > 0 ? s.smoothed : s.raw;
            if (!pts.length) continue;
            const best = this._nearest(pts, this.hoverX);
            const py = this._toPlotY(best.y);
            if (py === null) continue;
            const cx = sx(best.x), cy = sy(py);
            if (cx >= l - 4 && cx <= l + iw + 4 && cy >= t - 4 && cy <= t + ih + 4) {
              ctx.fillStyle = "#ffffff";
              ctx.beginPath();
              ctx.arc(cx, cy, 4.5, 0, Math.PI * 2);
              ctx.fill();
              ctx.strokeStyle = s.color;
              ctx.lineWidth = 2;
              ctx.stroke();
            }
          }
        }
      }

      ctx.restore(); // end clip
      ctx.restore(); // end dpr transform
    }

    _nearest(pts, targetX) {
      let lo = 0, hi = pts.length - 1;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (pts[mid].x < targetX) lo = mid + 1;
        else hi = mid;
      }
      if (lo > 0 && Math.abs(pts[lo - 1].x - targetX) < Math.abs(pts[lo].x - targetX)) {
        return pts[lo - 1];
      }
      return pts[lo];
    }

    _pxToData(px, py) {
      const { l, t, iw, ih, x0, x1, y0, y1 } = this.lastLayout;
      const dx = x0 + ((px - l) / iw) * (x1 - x0);
      const dy = y1 - ((py - t) / ih) * (y1 - y0);
      return { dx, dy };
    }

    _updateTooltip(px, py) {
      const L = this.lastLayout;
      if (L.empty || px < L.l || px > L.l + L.iw || py < L.t || py > L.t + L.ih) {
        this.hoverX = null;
        this.tip.hidden = true;
        this.draw();
        return;
      }
      const { dx } = this._pxToData(px, py);
      this.hoverX = dx;
      const alpha = this.cfg.getSmooth();
      const vis = this._visibleSeries();
      const rows = [];
      for (const s of vis) {
        if (!s.raw.length) continue;
        const smPt = alpha > 0 ? this._nearest(s.smoothed, dx) : this._nearest(s.raw, dx);
        const rawPt = this._nearest(s.raw, dx);
        rows.push({ label: s.label, color: s.color, val: smPt.y, raw: rawPt.y, iter: smPt.x });
      }
      rows.sort((a, b) => b.val - a.val);
      if (!rows.length) {
        this.tip.hidden = true;
        this.draw();
        return;
      }
      this.tip.innerHTML =
        `<div class="rlc-tip-head">iter ≈ ${Math.round(dx)}</div>` +
        rows
          .map(
            (r) =>
              `<div class="rlc-tip-row"><span class="rlc-dot" style="background:${r.color}"></span>` +
              `<span class="rlc-tip-name">${esc(r.label)}</span>` +
              `<b>${esc(fmtNum(r.val, 4))}</b>` +
              (alpha > 0 ? `<span class="rlc-tip-raw">(${esc(fmtNum(r.raw, 3))})</span>` : "") +
              `</div>`
          )
          .join("");
      this.tip.hidden = false;
      const left = px + 14;
      const clamped = left + this.tip.offsetWidth > L.w - 6 ? Math.max(6, px - this.tip.offsetWidth - 14) : left;
      this.tip.style.left = clamped + "px";
      this.tip.style.top = Math.max(6, Math.min(L.h - this.tip.offsetHeight - 6, py - 12)) + "px";
      this.draw();
    }

    _bindEvents() {
      const c = this.canvas;
      const rel = (ev) => {
        const r = c.getBoundingClientRect();
        return { x: ev.clientX - r.left, y: ev.clientY - r.top };
      };

      c.addEventListener("mousedown", (ev) => {
        if (this.lastLayout.empty) return;
        const p = rel(ev);
        const L = this.lastLayout;
        if (p.x < L.l || p.x > L.l + L.iw || p.y < L.t || p.y > L.t + L.ih) return;
        const isPan = ev.button === 1 || (ev.button === 0 && ev.shiftKey);
        if (ev.button !== 0 && ev.button !== 1) return;
        ev.preventDefault();
        this.tip.hidden = true;
        this.drag = {
          mode: isPan ? "pan" : "zoom",
          x0: p.x, y0: p.y, x1: p.x, y1: p.y,
          startXDom: [L.x0, L.x1],
          startYDom: [L.y0, L.y1],
        };
        c.style.cursor = isPan ? "grabbing" : "crosshair";
      });

      window.addEventListener("mousemove", (ev) => {
        if (!this.drag) return;
        const p = rel(ev);
        const L = this.lastLayout;
        this.drag.x1 = Math.max(L.l, Math.min(L.l + L.iw, p.x));
        this.drag.y1 = Math.max(L.t, Math.min(L.t + L.ih, p.y));
        if (this.drag.mode === "pan") {
          const dxPx = this.drag.x1 - this.drag.x0;
          const dyPx = this.drag.y1 - this.drag.y0;
          const [sx0, sx1] = this.drag.startXDom;
          const [sy0, sy1] = this.drag.startYDom;
          const dxVal = (dxPx / L.iw) * (sx1 - sx0);
          const dyVal = (dyPx / L.ih) * (sy1 - sy0);
          this.xDomain = [sx0 - dxVal, sx1 - dxVal];
          this.yDomain = [sy0 + dyVal, sy1 + dyVal];
          if (this.cfg.onZoomChange) this.cfg.onZoomChange();
        }
        this.draw();
      });

      window.addEventListener("mouseup", () => {
        if (!this.drag) return;
        const d = this.drag;
        this.drag = null;
        c.style.cursor = "crosshair";
        if (d.mode === "zoom") {
          const dx = Math.abs(d.x1 - d.x0);
          const dy = Math.abs(d.y1 - d.y0);
          if (dx >= 10) {
            const a = this._pxToData(Math.min(d.x0, d.x1), Math.min(d.y0, d.y1));
            const b = this._pxToData(Math.max(d.x0, d.x1), Math.max(d.y0, d.y1));
            if (b.dx > a.dx) this.xDomain = [a.dx, b.dx];
            if (dy > 26 && a.dy > b.dy) {
              this.yDomain = [b.dy, a.dy];
            } else {
              this.yDomain = null;
            }
            if (this.cfg.onZoomChange) this.cfg.onZoomChange();
          }
        }
        this.draw();
      });

      c.addEventListener("mousemove", (ev) => {
        if (this.drag) return;
        const p = rel(ev);
        this._updateTooltip(p.x, p.y);
      });

      c.addEventListener("mouseleave", () => {
        if (!this.drag) {
          this.hoverX = null;
          this.tip.hidden = true;
          this.draw();
        }
      });

      c.addEventListener("dblclick", () => {
        this.resetZoom();
      });

      c.addEventListener(
        "wheel",
        (ev) => {
          if (this.lastLayout.empty) return;
          const p = rel(ev);
          const L = this.lastLayout;
          if (p.x < L.l || p.x > L.l + L.iw || p.y < L.t || p.y > L.t + L.ih) return;
          ev.preventDefault();
          const factor = ev.deltaY > 0 ? 1.2 : 1 / 1.2;
          const { dx, dy } = this._pxToData(p.x, p.y);
          if (ev.shiftKey) {
            const ny0 = dy - (dy - L.y0) * factor;
            const ny1 = dy + (L.y1 - dy) * factor;
            if (ny1 > ny0) this.yDomain = [ny0, ny1];
          } else {
            const nx0 = dx - (dx - L.x0) * factor;
            const nx1 = dx + (L.x1 - dx) * factor;
            if (nx1 - nx0 > 0.5) this.xDomain = [nx0, nx1];
          }
          if (this.cfg.onZoomChange) this.cfg.onZoomChange();
          this.draw();
        },
        { passive: false }
      );
    }

    toPngDataUrl() {
      return this.canvas.toDataURL("image/png");
    }

    destroy() {
      if (this._ro) this._ro.disconnect();
    }
  }

  // Full chart widget with toolbar, legend, single / 2x2 grid mode, PNG & CSV export
  function mount(container, opts = {}) {
    const state = {
      runs: [],
      metrics: [],
      metric: opts.defaultMetric || "ep_return_mean",
      gridMetrics: [],
      smooth: opts.defaultSmooth !== undefined ? opts.defaultSmooth : 0.6,
      clip: !!opts.defaultClip,
      logY: false,
      yMin: null,
      yMax: null,
      grid: false,
      hidden: {},
      panes: [],
    };

    const allowGrid = !!opts.allowGrid;
    const isCompare = opts.mode === "compare";

    container.innerHTML = `
      <div class="rlc-root">
        <div class="rlc-toolbar">
          <label class="rlc-ctl rlc-metric-wrap"><span>指标</span><select data-chart-metric></select></label>
          <label class="rlc-ctl"><span>平滑</span><input type="range" min="0" max="0.95" step="0.05" value="${state.smooth}" data-chart-smooth><code data-chart-smooth-val>${state.smooth.toFixed(2)}</code></label>
          <label class="rlc-check" title="裁剪 P2~P98 极值，防止初期尖峰压缩主体曲线"><input type="checkbox" data-chart-clip ${state.clip ? "checked" : ""}>去极值 (P2~P98)</label>
          <label class="rlc-check"><input type="checkbox" data-chart-logy>Log Y</label>
          <label class="rlc-ctl"><span>Y</span><input type="number" step="any" placeholder="min" class="rlc-yinp" data-chart-ymin><span>~</span><input type="number" step="any" placeholder="max" class="rlc-yinp" data-chart-ymax></label>
          <span class="rlc-spacer"></span>
          ${allowGrid ? '<button type="button" class="btnSm" data-chart-grid>2×2 网格</button>' : ""}
          <button type="button" class="btnSm" data-chart-reset title="拖拽框选缩放 · 滚轮缩放 · Shift+拖拽平移 · 双击重置">重置视角</button>
          <button type="button" class="btnSm" data-chart-png title="导出高分 PNG">PNG</button>
          <button type="button" class="btnSm" data-chart-csv title="导出 CSV 数据">CSV</button>
        </div>
        <div class="rlc-legend" data-chart-legend ${isCompare ? "" : "hidden"}></div>
        <div class="rlc-body" data-chart-body></div>
        <div class="rlc-foot">
          <small data-chart-summary></small>
        </div>
      </div>
    `;

    const root = container.querySelector(".rlc-root");
    const elMetric = root.querySelector("[data-chart-metric]");
    const elMetricWrap = root.querySelector(".rlc-metric-wrap");
    const elSmooth = root.querySelector("[data-chart-smooth]");
    const elSmoothVal = root.querySelector("[data-chart-smooth-val]");
    const elClip = root.querySelector("[data-chart-clip]");
    const elLogY = root.querySelector("[data-chart-logy]");
    const elYMin = root.querySelector("[data-chart-ymin]");
    const elYMax = root.querySelector("[data-chart-ymax]");
    const elGrid = root.querySelector("[data-chart-grid]");
    const elReset = root.querySelector("[data-chart-reset]");
    const elPng = root.querySelector("[data-chart-png]");
    const elCsv = root.querySelector("[data-chart-csv]");
    const elLegend = root.querySelector("[data-chart-legend]");
    const elBody = root.querySelector("[data-chart-body]");
    const elSummary = root.querySelector("[data-chart-summary]");

    function updateResetBadge() {
      const anyZoom = state.panes.some((p) => p.isZoomed()) || isNum(state.yMin) || isNum(state.yMax);
      elReset.classList.toggle("primary", anyZoom);
      root.dataset.zoomed = anyZoom ? "true" : "false";
    }

    function paneCfg(height, emptyText) {
      return {
        height,
        emptyText,
        hiddenMap: state.hidden,
        getSmooth: () => state.smooth,
        getClip: () => state.clip,
        getLogY: () => state.logY,
        getManualYMin: () => state.yMin,
        getManualYMax: () => state.yMax,
        onZoomChange: updateResetBadge,
      };
    }

    function clearPanes() {
      for (const p of state.panes) p.destroy();
      state.panes = [];
    }

    function buildPanes() {
      clearPanes();
      elMetricWrap.hidden = state.grid;
      if (state.grid) {
        elBody.className = "rlc-body rlc-grid-2x2";
        const defaults = [0, 1, 2, 3].map((i) => state.gridMetrics[i] || state.metrics[i] || state.metrics[0] || "");
        state.gridMetrics = defaults;
        elBody.innerHTML = defaults
          .map(
            (m, i) => `
          <div class="rlc-cell">
            <div class="rlc-cell-head">
              <select data-cell-metric="${i}">${state.metrics.map((k) => `<option value="${esc(k)}" ${k === m ? "selected" : ""}>${esc(k)}</option>`).join("")}</select>
            </div>
            <div class="rlc-cell-host" data-cell-host="${i}"></div>
          </div>`
          )
          .join("");
        defaults.forEach((m, i) => {
          const host = elBody.querySelector(`[data-cell-host="${i}"]`);
          const pane = new PlotPane(host, paneCfg(195, "无数据"));
          pane.metric = m;
          state.panes.push(pane);
          const sel = elBody.querySelector(`[data-cell-metric="${i}"]`);
          sel.onchange = () => {
            state.gridMetrics[i] = sel.value;
            pane.metric = sel.value;
            pane.resetZoom();
            pane.setSeries(extractSeriesForMetric(state.runs, sel.value));
          };
        });
      } else {
        elBody.className = "rlc-body";
        elBody.innerHTML = '<div class="rlc-single-host"></div>';
        const pane = new PlotPane(elBody.querySelector(".rlc-single-host"), paneCfg(opts.height || 245, opts.emptyText || "尚无 history.jsonl 曲线数据"));
        pane.metric = state.metric;
        state.panes.push(pane);
      }
      refreshSeries();
    }

    function renderLegend() {
      if (!isCompare && state.runs.length <= 1) {
        elLegend.hidden = true;
        return;
      }
      elLegend.hidden = false;
      elLegend.innerHTML = state.runs
        .map((r, i) => {
          const c = r.color || PALETTE[i % PALETTE.length];
          const off = !!state.hidden[r.id];
          return `<button type="button" class="compareChip ${off ? "" : "on"}" data-rlc-series="${esc(r.id)}"><span class="compareDot" style="background:${c}"></span>${esc(r.label || r.id)}</button>`;
        })
        .join("");
      elLegend.querySelectorAll("[data-rlc-series]").forEach((b) => {
        b.onclick = () => {
          const id = b.dataset.rlcSeries;
          state.hidden[id] = !state.hidden[id];
          renderLegend();
          for (const p of state.panes) p.draw();
        };
      });
    }

    function refreshSeries() {
      if (state.grid) {
        state.panes.forEach((p, i) => {
          const m = state.gridMetrics[i] || state.metrics[i] || state.metrics[0] || "";
          p.metric = m;
          p.setSeries(m ? extractSeriesForMetric(state.runs, m) : []);
        });
        elSummary.textContent = `2×2 网格模式 · ${state.runs.length} 条序列`;
      } else if (state.panes[0]) {
        const ser = state.metric ? extractSeriesForMetric(state.runs, state.metric) : [];
        state.panes[0].metric = state.metric;
        state.panes[0].setSeries(ser);
        const first = ser.find((s) => !state.hidden[s.id] && s.raw.length);
        if (first) {
          const ys = first.raw.map((p) => p.y);
          elSummary.textContent = `${state.metric} · ${first.raw.length} 点 · 最低 ${fmtNum(Math.min(...ys), 4)} · 最高 ${fmtNum(Math.max(...ys), 4)} · 最新 ${fmtNum(ys[ys.length - 1], 4)}`;
        } else {
          elSummary.textContent = state.metric ? `${state.metric} · 暂无数据` : "";
        }
      }
      updateResetBadge();
    }

    // Bind toolbar controls
    elMetric.onchange = () => {
      state.metric = elMetric.value;
      for (const p of state.panes) p.resetZoom();
      refreshSeries();
      if (opts.onMetricChange) opts.onMetricChange(state.metric);
    };

    elSmooth.oninput = () => {
      state.smooth = Number(elSmooth.value);
      elSmoothVal.textContent = state.smooth.toFixed(2);
      for (const p of state.panes) p.draw();
    };

    elClip.onchange = () => {
      state.clip = elClip.checked;
      for (const p of state.panes) { p.yDomain = null; p.draw(); }
      updateResetBadge();
    };

    elLogY.onchange = () => {
      state.logY = elLogY.checked;
      for (const p of state.panes) { p.yDomain = null; p.draw(); }
      updateResetBadge();
    };

    const onManualY = () => {
      const lo = elYMin.value.trim() === "" ? null : Number(elYMin.value);
      const hi = elYMax.value.trim() === "" ? null : Number(elYMax.value);
      state.yMin = Number.isFinite(lo) ? lo : null;
      state.yMax = Number.isFinite(hi) ? hi : null;
      for (const p of state.panes) { p.yDomain = null; p.draw(); }
      updateResetBadge();
    };
    elYMin.oninput = onManualY;
    elYMax.oninput = onManualY;

    if (elGrid) {
      elGrid.onclick = () => {
        state.grid = !state.grid;
        elGrid.classList.toggle("primary", state.grid);
        elGrid.textContent = state.grid ? "单图视图" : "2×2 网格";
        buildPanes();
      };
    }

    elReset.onclick = () => {
      state.yMin = null;
      state.yMax = null;
      elYMin.value = "";
      elYMax.value = "";
      for (const p of state.panes) p.resetZoom();
      updateResetBadge();
    };

    elPng.onclick = () => {
      const p = state.panes[0];
      if (!p) return;
      const a = document.createElement("a");
      a.href = p.toPngDataUrl();
      a.download = `${(state.metric || "chart").replace(/[^A-Za-z0-9_-]+/g, "_")}.png`;
      a.click();
    };

    elCsv.onclick = () => {
      const m = state.metric;
      if (!m) return;
      const ser = extractSeriesForMetric(state.runs, m).filter((s) => !state.hidden[s.id]);
      const xSet = new Set();
      const maps = ser.map((s) => {
        const mp = new Map();
        for (const pt of s.raw) { xSet.add(pt.x); mp.set(pt.x, pt.y); }
        return mp;
      });
      const xs = Array.from(xSet).sort((a, b) => a - b);
      const header = ["iter", ...ser.map((s) => `"${String(s.label).replace(/"/g, '""')}"`)].join(",");
      const rows = xs.map((x) => [x, ...maps.map((mp) => (mp.has(x) ? mp.get(x) : ""))].join(","));
      const blob = new Blob([[header, ...rows].join("\n") + "\n"], { type: "text/csv;charset=utf-8" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `${m.replace(/[^A-Za-z0-9_-]+/g, "_")}.csv`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 5000);
    };

    buildPanes();

    return {
      setData(runsData, preferMetric) {
        state.runs = runsData || [];
        const metrics = collectAllMetrics(state.runs);
        const metricsChanged = JSON.stringify(metrics) !== JSON.stringify(state.metrics);
        state.metrics = metrics;
        const wanted = preferMetric || state.metric;
        if (metrics.includes(wanted)) state.metric = wanted;
        else if (metrics.length) state.metric = metrics[0];
        else state.metric = "";

        if (metricsChanged || elMetric.options.length !== Math.max(1, metrics.length)) {
          if (metrics.length) {
            elMetric.disabled = false;
            elMetric.innerHTML = metrics.map((k) => `<option value="${esc(k)}" ${k === state.metric ? "selected" : ""}>${esc(k)}</option>`).join("");
          } else {
            elMetric.innerHTML = '<option value="" disabled selected>暂无指标</option>';
            elMetric.disabled = true;
          }
        }
        if (metrics.length) {
          elMetric.disabled = false;
          elMetric.value = state.metric;
        }
        renderLegend();
        if (state.grid && metricsChanged) buildPanes();
        else refreshSeries();
      },
      setMetric(m) {
        if (state.metrics.includes(m)) {
          state.metric = m;
          elMetric.value = m;
          refreshSeries();
        }
      },
      resetZoom() {
        elReset.click();
      },
      redraw() {
        for (const p of state.panes) p.draw();
      },
      getState() {
        const p = state.panes[0];
        return {
          metric: state.metric,
          smooth: state.smooth,
          clip: state.clip,
          logY: state.logY,
          yMin: state.yMin,
          yMax: state.yMax,
          grid: state.grid,
          paneCount: state.panes.length,
          zoomed: !!(p && p.isZoomed()),
          xDomain: p ? p.xDomain : null,
          yDomain: p ? p.yDomain : null,
          hidden: { ...state.hidden },
        };
      },
      destroy() {
        clearPanes();
      },
    };
  }

  window.RLCharts = { mount, PALETTE, collectAllMetrics, extractSeriesForMetric };
})();
