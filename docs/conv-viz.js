(function () {
  const $ = (s) => document.querySelector(s);
  const $$ = (s) => Array.from(document.querySelectorAll(s));

  const N = 64;
  const TOTAL = N * N;

  let kernelData = null;
  let activeModel = "basic";
  let activeCh = 0;
  let inputGrid = new Float32Array(TOTAL); // [-1, 1]
  let respGrid = new Float32Array(TOTAL);  // ReLU output
  let rawGrid = new Float32Array(TOTAL);   // pre-ReLU
  let maxResp = 1e-5;

  let pos = 0;          // 0..4095 linear index
  let playing = false;
  let rafId = null;
  let stepsPerFrame = 8;

  const cvIn = $("#cvScanIn");
  const cvOut = $("#cvScanOut");
  if (!cvIn || !cvOut) return;
  const ctxIn = cvIn.getContext("2d");
  const ctxOut = cvOut.getContext("2d");

  const S = 4; // 64 * 4 = 256px canvas

  function heatColor(t) {
    t = Math.max(0, Math.min(1, t));
    if (t < 0.35) {
      const u = t / 0.35;
      return [Math.round(15 + u * 20), Math.round(23 + u * 100), Math.round(42 + u * 130)];
    } else if (t < 0.7) {
      const u = (t - 0.35) / 0.35;
      return [Math.round(35 + u * 210), Math.round(123 + u * 85), Math.round(172 - u * 110)];
    }
    const u = (t - 0.7) / 0.3;
    return [Math.round(245 + u * 10), Math.round(208 + u * 44), Math.round(62 + u * 120)];
  }

  function divColor(v, maxAbs) {
    const t = Math.max(-1, Math.min(1, v / Math.max(1e-6, maxAbs)));
    if (t >= 0) {
      return `rgb(${Math.round(245)}, ${Math.round(245 - t * 185)}, ${Math.round(245 - t * 185)})`;
    }
    const u = -t;
    return `rgb(${Math.round(245 - u * 195)}, ${Math.round(245 - u * 130)}, ${Math.round(245)})`;
  }

  function readInputFromPrep() {
    const prepLb = $("#prepLb");
    if (!prepLb) return;
    const data = prepLb.getContext("2d").getImageData(0, 0, N, N).data;
    for (let i = 0; i < TOTAL; i++) {
      inputGrid[i] = ((data[i * 4] / 255) - 0.5) / 0.5; // [-1, 1]
    }
  }

  function getActiveKernel() {
    const m = kernelData[activeModel];
    return { k: m.kernels[activeCh], b: m.biases[activeCh] };
  }

  function computeFullResponse() {
    if (!kernelData) return;
    const { k, b } = getActiveKernel();
    let mx = 1e-5;
    for (let y = 0; y < N; y++) {
      for (let x = 0; x < N; x++) {
        let sum = b;
        for (let dy = -1; dy <= 1; dy++) {
          const yy = y + dy;
          if (yy < 0 || yy >= N) continue;
          for (let dx = -1; dx <= 1; dx++) {
            const xx = x + dx;
            if (xx < 0 || xx >= N) continue;
            sum += inputGrid[yy * N + xx] * k[dy + 1][dx + 1];
          }
        }
        const i = y * N + x;
        rawGrid[i] = sum;
        const r = sum > 0 ? sum : 0;
        respGrid[i] = r;
        if (r > mx) mx = r;
      }
    }
    maxResp = mx;
  }

  function drawMiniGrid(el, vals, mode, maxAbs) {
    el.innerHTML = "";
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        const v = vals[r][c];
        const cell = document.createElement("div");
        cell.className = "kcell";
        if (mode === "input") {
          const g = Math.round(((v + 1) * 0.5) * 255);
          cell.style.background = `rgb(${g},${g},${g})`;
          cell.style.color = g < 130 ? "#fff" : "#111827";
        } else {
          cell.style.background = divColor(v, maxAbs);
          cell.style.color = Math.abs(v) / Math.max(1e-6, maxAbs) > 0.65 ? "#fff" : "#111827";
        }
        cell.textContent = v.toFixed(2);
        el.appendChild(cell);
      }
    }
  }

  function renderFrame() {
    if (!kernelData) return;
    const py = Math.floor(pos / N);
    const px = pos % N;

    // 1. Input canvas
    ctxIn.clearRect(0, 0, N * S, N * S);
    for (let y = 0; y < N; y++) {
      for (let x = 0; x < N; x++) {
        const g = Math.round(((inputGrid[y * N + x] + 1) * 0.5) * 255);
        ctxIn.fillStyle = `rgb(${g},${g},${g})`;
        ctxIn.fillRect(x * S, y * S, S, S);
      }
    }
    // Highlight 3x3 scanning window
    ctxIn.strokeStyle = "#ef4444";
    ctxIn.lineWidth = 2;
    ctxIn.strokeRect((px - 1) * S, (py - 1) * S, 3 * S, 3 * S);
    ctxIn.fillStyle = "rgba(239,68,68,0.18)";
    ctxIn.fillRect((px - 1) * S, (py - 1) * S, 3 * S, 3 * S);

    // 2. Output response canvas (revealed up to pos)
    ctxOut.fillStyle = "#0f172a";
    ctxOut.fillRect(0, 0, N * S, N * S);
    for (let i = 0; i <= pos; i++) {
      const y = Math.floor(i / N);
      const x = i % N;
      const [r, g, b] = heatColor(respGrid[i] / maxResp);
      ctxOut.fillStyle = `rgb(${r},${g},${b})`;
      ctxOut.fillRect(x * S, y * S, S, S);
    }
    // Highlight active output pixel
    ctxOut.strokeStyle = "#ffffff";
    ctxOut.lineWidth = 2;
    ctxOut.strokeRect(px * S - 1, py * S - 1, S + 2, S + 2);

    // 3. Live 3x3 math breakdown
    const { k, b } = getActiveKernel();
    const patch = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    const prod = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    let maxK = 1e-6, maxP = 1e-6, dotSum = 0;
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        const yy = py + dy, xx = px + dx;
        const iv = (yy >= 0 && yy < N && xx >= 0 && xx < N) ? inputGrid[yy * N + xx] : 0;
        const kv = k[dy + 1][dx + 1];
        const pv = iv * kv;
        patch[dy + 1][dx + 1] = iv;
        prod[dy + 1][dx + 1] = pv;
        dotSum += pv;
        if (Math.abs(kv) > maxK) maxK = Math.abs(kv);
        if (Math.abs(pv) > maxP) maxP = Math.abs(pv);
      }
    }
    drawMiniGrid($("#kPatch"), patch, "input", 1);
    drawMiniGrid($("#kWeight"), k, "div", maxK);
    drawMiniGrid($("#kProd"), prod, "div", maxP);

    const raw = dotSum + b;
    const relu = raw > 0 ? raw : 0;
    $("#kPos").textContent = `扫描位置: (row=${py}, col=${px})  ·  通道 #${activeCh}`;
    $("#kFormula").innerHTML = `∑(x·w) = <strong>${dotSum.toFixed(3)}</strong> &nbsp;+&nbsp; b (<strong>${b.toFixed(3)}</strong>) = <strong>${raw.toFixed(3)}</strong> &nbsp;→&nbsp; ReLU = <strong class="good">${relu.toFixed(3)}</strong>`;
    $("#scanSlider").value = pos;
    $("#scanPct").textContent = `${Math.round(((pos + 1) / TOTAL) * 100)}%`;
  }

  function renderKernelPicker() {
    const picker = $("#kernelPicker");
    if (!picker || !kernelData) return;
    const ks = kernelData[activeModel].kernels;
    picker.innerHTML = "";
    ks.forEach((k, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "kpick-btn" + (idx === activeCh ? " active" : "");
      btn.title = `通道 #${idx}`;
      const cv = document.createElement("canvas");
      cv.width = 3; cv.height = 3;
      const ctx = cv.getContext("2d");
      let mx = 1e-6;
      for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) if (Math.abs(k[r][c]) > mx) mx = Math.abs(k[r][c]);
      for (let r = 0; r < 3; r++) {
        for (let c = 0; c < 3; c++) {
          ctx.fillStyle = divColor(k[r][c], mx);
          ctx.fillRect(c, r, 1, 1);
        }
      }
      const sp = document.createElement("span");
      sp.textContent = `#${idx}`;
      btn.appendChild(cv);
      btn.appendChild(sp);
      btn.addEventListener("click", () => {
        activeCh = idx;
        computeFullResponse();
        renderKernelPicker();
        renderFrame();
      });
      picker.appendChild(btn);
    });
  }

  function stopAnim() {
    playing = false;
    if (rafId) { cancelAnimationFrame(rafId); rafId = null; }
    $("#btnScanPlay").textContent = "▶ 开始扫描";
  }

  function tick() {
    if (!playing) return;
    pos = Math.min(TOTAL - 1, pos + stepsPerFrame);
    renderFrame();
    if (pos >= TOTAL - 1) {
      stopAnim();
      return;
    }
    rafId = requestAnimationFrame(tick);
  }

  function startAnim() {
    if (pos >= TOTAL - 1) pos = 0;
    playing = true;
    $("#btnScanPlay").textContent = "⏸ 暂停扫描";
    rafId = requestAnimationFrame(tick);
  }

  // Controls
  $("#btnScanPlay").addEventListener("click", () => { playing ? stopAnim() : startAnim(); });
  $("#btnScanStep").addEventListener("click", () => { stopAnim(); pos = Math.min(TOTAL - 1, pos + 1); renderFrame(); });
  $("#btnScanPrev").addEventListener("click", () => { stopAnim(); pos = Math.max(0, pos - 1); renderFrame(); });
  $("#btnScanReset").addEventListener("click", () => { stopAnim(); pos = 0; renderFrame(); });
  $("#btnScanAll").addEventListener("click", () => { stopAnim(); pos = TOTAL - 1; renderFrame(); });
  $("#scanSpeed").addEventListener("change", (e) => { stepsPerFrame = Number(e.target.value); });
  $("#scanSlider").addEventListener("input", (e) => { stopAnim(); pos = Number(e.target.value); renderFrame(); });

  const pickAtCanvas = (cv, e) => {
    const rect = cv.getBoundingClientRect();
    const x = Math.max(0, Math.min(N - 1, Math.floor(((e.clientX - rect.left) / rect.width) * N)));
    const y = Math.max(0, Math.min(N - 1, Math.floor(((e.clientY - rect.top) / rect.height) * N)));
    stopAnim();
    pos = y * N + x;
    renderFrame();
  };
  cvIn.addEventListener("click", (e) => pickAtCanvas(cvIn, e));
  cvOut.addEventListener("click", (e) => pickAtCanvas(cvOut, e));

  $$(".scan-model-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeModel = btn.dataset.model;
      $$(".scan-model-btn").forEach((b) => b.classList.toggle("active", b === btn));
      computeFullResponse();
      renderKernelPicker();
      renderFrame();
    });
  });

  // Expose refresh hook so demo.js triggers update whenever canvas changes
  window.refreshConvScanner = (revealAll = false) => {
    if (!kernelData) return;
    readInputFromPrep();
    computeFullResponse();
    if (revealAll) pos = TOTAL - 1;
    renderFrame();
  };

  fetch("models/conv1_kernels.json")
    .then((r) => r.json())
    .then((data) => {
      kernelData = data;
      readInputFromPrep();
      computeFullResponse();
      renderKernelPicker();
      pos = 16 * N + 24; // start mid-character so math looks rich right away!
      renderFrame();
    })
    .catch((err) => console.error("conv1_kernels.json load error:", err));
})();
