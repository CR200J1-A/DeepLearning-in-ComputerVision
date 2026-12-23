(function () {
  const $ = (s) => document.querySelector(s);
  const $$ = (s) => Array.from(document.querySelectorAll(s));

  // Theme toggle
  const saved = localStorage.getItem("cvdl-theme");
  if (saved === "dark") document.documentElement.setAttribute("data-theme", "dark");
  const themeBtn = $("#themeToggle");
  const syncTheme = () => {
    themeBtn.textContent = document.documentElement.getAttribute("data-theme") === "dark" ? "☀️ 浅色" : "🌙 深色";
  };
  syncTheme();
  themeBtn.addEventListener("click", () => {
    const dark = document.documentElement.getAttribute("data-theme") === "dark";
    if (dark) {
      document.documentElement.removeAttribute("data-theme");
      localStorage.setItem("cvdl-theme", "light");
    } else {
      document.documentElement.setAttribute("data-theme", "dark");
      localStorage.setItem("cvdl-theme", "dark");
    }
    syncTheme();
  });

  // Drawing canvas setup
  const drawCanvas = $("#drawCanvas");
  const dctx = drawCanvas.getContext("2d");
  const strokes = [];
  let currentStroke = null;
  let strokeWidth = Number($("#strokeRange").value);

  const resetCanvas = () => {
    dctx.fillStyle = "#ffffff";
    dctx.fillRect(0, 0, drawCanvas.width, drawCanvas.height);
  };
  const redraw = () => {
    resetCanvas();
    dctx.strokeStyle = "#000000";
    dctx.lineCap = "round";
    dctx.lineJoin = "round";
    for (const s of strokes) {
      if (s.pts.length < 2) continue;
      dctx.lineWidth = s.w;
      dctx.beginPath();
      dctx.moveTo(s.pts[0].x, s.pts[0].y);
      for (let i = 1; i < s.pts.length; i++) dctx.lineTo(s.pts[i].x, s.pts[i].y);
      dctx.stroke();
    }
  };
  resetCanvas();

  const getPos = (e) => {
    const rect = drawCanvas.getBoundingClientRect();
    const cx = e.touches ? e.touches[0].clientX : e.clientX;
    const cy = e.touches ? e.touches[0].clientY : e.clientY;
    return {
      x: ((cx - rect.left) / rect.width) * drawCanvas.width,
      y: ((cy - rect.top) / rect.height) * drawCanvas.height,
    };
  };
  const startDraw = (e) => {
    e.preventDefault();
    currentStroke = { w: strokeWidth, pts: [getPos(e)] };
    strokes.push(currentStroke);
  };
  const moveDraw = (e) => {
    if (!currentStroke) return;
    e.preventDefault();
    currentStroke.pts.push(getPos(e));
    redraw();
  };
  const endDraw = () => { currentStroke = null; };
  const setGtLabel = (label) => {
    const badge = $("#gtBadge");
    if (!badge) return;
    if (label) {
      badge.textContent = `真实标签：${label}`;
      badge.style.display = "inline-block";
    } else {
      badge.style.display = "none";
    }
  };

  drawCanvas.addEventListener("mousedown", (e) => { setGtLabel(null); startDraw(e); });
  drawCanvas.addEventListener("mousemove", moveDraw);
  window.addEventListener("mouseup", endDraw);
  drawCanvas.addEventListener("touchstart", startDraw, { passive: false });
  drawCanvas.addEventListener("touchmove", moveDraw, { passive: false });
  window.addEventListener("touchend", endDraw);

  $("#strokeRange").addEventListener("input", (e) => {
    strokeWidth = Number(e.target.value);
    $("#strokeVal").textContent = strokeWidth;
  });
  $("#btnUndo").addEventListener("click", () => { strokes.pop(); redraw(); });
  $("#btnClear").addEventListener("click", () => { strokes.length = 0; resetCanvas(); });

  // Draw uploaded or sample image onto canvas (auto-fit white background)
  const loadImageToCanvas = (src) => new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      strokes.length = 0;
      resetCanvas();
      const s = Math.min(drawCanvas.width / img.width, drawCanvas.height / img.height) * 0.92;
      const nw = img.width * s;
      const nh = img.height * s;
      dctx.drawImage(img, (drawCanvas.width - nw) / 2, (drawCanvas.height - nh) / 2, nw, nh);
      resolve();
    };
    img.onerror = reject;
    img.src = src;
  });

  $("#uploadZone").addEventListener("click", () => $("#fileInput").click());
  $("#fileInput").addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const url = URL.createObjectURL(file);
    await loadImageToCanvas(url);
    URL.revokeObjectURL(url);
    runInference();
  });

  $$(".sample-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      setGtLabel(btn.querySelector("span")?.textContent || null);
      await loadImageToCanvas(btn.dataset.src);
      runInference();
    });
  });

  // Preprocessing: exact Letterbox 64x64 + grayscale + normalize [-1, 1]
  function preprocess() {
    const w = drawCanvas.width;
    const h = drawCanvas.height;

    // 1. Original preview
    const cOrig = $("#prepOrig");
    cOrig.getContext("2d").drawImage(drawCanvas, 0, 0, cOrig.width, cOrig.height);

    // 2. Grayscale + compute ink bbox (optional light trim for user drawings)
    const raw = dctx.getImageData(0, 0, w, h).data;
    const grayCanvas = document.createElement("canvas");
    grayCanvas.width = w; grayCanvas.height = h;
    const gctx = grayCanvas.getContext("2d");
    const gImg = gctx.createImageData(w, h);
    let minX = w, minY = h, maxX = -1, maxY = -1;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = (y * w + x) * 4;
        const g = Math.round(0.299 * raw[i] + 0.587 * raw[i + 1] + 0.114 * raw[i + 2]);
        gImg.data[i] = gImg.data[i + 1] = gImg.data[i + 2] = g;
        gImg.data[i + 3] = 255;
        if (g < 220) {
          if (x < minX) minX = x;
          if (y < minY) minY = y;
          if (x > maxX) maxX = x;
          if (y > maxY) maxY = y;
        }
      }
    }
    gctx.putImageData(gImg, 0, 0);
    const cGray = $("#prepGray");
    cGray.getContext("2d").drawImage(grayCanvas, 0, 0, cGray.width, cGray.height);

    // 3. Letterbox 64x64 (crop ink box with 8% margin if non-empty, matching single-char framing)
    const lb = document.createElement("canvas");
    lb.width = 64; lb.height = 64;
    const lctx = lb.getContext("2d");
    lctx.fillStyle = "#ffffff";
    lctx.fillRect(0, 0, 64, 64);

    if (maxX >= minX && maxY >= minY) {
      const bw = maxX - minX + 1;
      const bh = maxY - minY + 1;
      const pad = Math.round(Math.max(bw, bh) * 0.08);
      const sx = Math.max(0, minX - pad);
      const sy = Math.max(0, minY - pad);
      const sw = Math.min(w - sx, bw + pad * 2);
      const sh = Math.min(h - sy, bh + pad * 2);
      const scale = Math.min(60 / sw, 60 / sh);
      const dw = sw * scale;
      const dh = sh * scale;
      lctx.drawImage(grayCanvas, sx, sy, sw, sh, (64 - dw) / 2, (64 - dh) / 2, dw, dh);
    } else {
      lctx.drawImage(grayCanvas, 0, 0, 64, 64);
    }
    $("#prepLb").getContext("2d").drawImage(lb, 0, 0);

    // 4. Normalize to [-1, 1] float32 & [0, 1] for HOG
    const lbData = lctx.getImageData(0, 0, 64, 64).data;
    const tensor = new Float32Array(64 * 64);
    const gray01 = new Float32Array(64 * 64);
    const normCanvas = $("#prepNorm");
    const nctx = normCanvas.getContext("2d");
    const nImg = nctx.createImageData(64, 64);
    for (let i = 0; i < 4096; i++) {
      const v01 = lbData[i * 4] / 255;
      gray01[i] = v01;
      const vn = (v01 - 0.5) / 0.5;
      tensor[i] = vn;
      // Display inverted contrast map (-1..1 -> blue/white)
      const c = Math.round(((vn + 1) * 0.5) * 255);
      nImg.data[i * 4] = c;
      nImg.data[i * 4 + 1] = c;
      nImg.data[i * 4 + 2] = 255;
      nImg.data[i * 4 + 3] = 255;
    }
    nctx.putImageData(nImg, 0, 0);
    if (window.refreshConvScanner) window.refreshConvScanner(false);
    return { tensor, gray01 };
  }

  // Exact JS port of final/实验1/code/hog_features.py
  function extractHOG(x) {
    const W = 64, H = 64;
    const hist = new Float32Array(64 * 9);
    const factor = 9 / Math.PI;
    for (let y = 0; y < H; y++) {
      for (let xx = 0; xx < W; xx++) {
        let gx;
        if (xx === 0) gx = x[y * W + 1] - x[y * W];
        else if (xx === W - 1) gx = x[y * W + (W - 1)] - x[y * W + (W - 2)];
        else gx = x[y * W + (xx + 1)] - x[y * W + (xx - 1)];

        let gy;
        if (y === 0) gy = x[W + xx] - x[xx];
        else if (y === H - 1) gy = x[(H - 1) * W + xx] - x[(H - 2) * W + xx];
        else gy = x[(y + 1) * W + xx] - x[(y - 1) * W + xx];

        const mag = Math.hypot(gx, gy);
        const pos = Math.atan2(gy, gx) * factor;
        const lower = Math.floor(pos);
        const frac = pos - lower;
        const idx0 = ((lower % 9) + 9) % 9;
        const idx1 = (idx0 + 1) % 9;
        const cell = 9 * ((y >> 3) * 8 + (xx >> 3));
        hist[cell + idx0] += mag * (1 - frac);
        hist[cell + idx1] += mag * frac;
      }
    }

    // 7x7 blocks of 2x2 cells, double L2-Hys normalization (clamp 0.2)
    const out = new Float32Array(49 * 36);
    const tmp = new Float32Array(36);
    let p = 0;
    for (let by = 0; by < 7; by++) {
      for (let bx = 0; bx < 7; bx++) {
        let t = 0;
        let sumSq1 = 1e-10;
        for (let dy = 0; dy < 2; dy++) {
          for (let dx = 0; dx < 2; dx++) {
            const c = 9 * ((by + dy) * 8 + (bx + dx));
            for (let b = 0; b < 9; b++) {
              const v = hist[c + b];
              tmp[t++] = v;
              sumSq1 += v * v;
            }
          }
        }
        const inv1 = 1 / Math.sqrt(sumSq1);
        let sumSq2 = 1e-10;
        for (let k = 0; k < 36; k++) {
          const v = Math.min(tmp[k] * inv1, 0.2);
          tmp[k] = v;
          sumSq2 += v * v;
        }
        const inv2 = 1 / Math.sqrt(sumSq2);
        for (let k = 0; k < 36; k++) out[p++] = tmp[k] * inv2;
      }
    }
    return { features: out, hist };
  }

  // Softmax + Top-K
  function topK(logits, classes, k = 5) {
    let maxVal = -Infinity;
    for (let i = 0; i < logits.length; i++) if (logits[i] > maxVal) maxVal = logits[i];
    let sumExp = 0;
    const exps = new Float32Array(logits.length);
    for (let i = 0; i < logits.length; i++) {
      const e = Math.exp(logits[i] - maxVal);
      exps[i] = e;
      sumExp += e;
    }
    const idxs = [];
    for (let i = 0; i < logits.length; i++) idxs.push(i);
    idxs.sort((a, b) => logits[b] - logits[a]);
    return idxs.slice(0, k).map((idx) => ({
      char: classes[idx] || "?",
      prob: exps[idx] / sumExp,
    }));
  }

  // Color ramp (dark navy -> cyan -> amber -> bright yellow)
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

  function renderFeatureMaps(container, featData, dims, title) {
    const [, C, H, W] = dims;
    const scores = [];
    const plane = H * W;
    for (let c = 0; c < C; c++) {
      let s = 0;
      const off = c * plane;
      for (let i = 0; i < plane; i++) s += Math.abs(featData[off + i]);
      scores.push({ c, score: s / plane });
    }
    scores.sort((a, b) => b.score - a.score);
    const top = scores.slice(0, 6);

    const stage = document.createElement("div");
    stage.className = "feat-stage";
    stage.innerHTML = `<h4>${title}（共 ${C} 通道，尺寸 ${H}×${W}，按平均绝对激活展示 Top-6）</h4>`;
    const row = document.createElement("div");
    row.className = "feat-row";
    for (const item of top) {
      const cell = document.createElement("div");
      cell.className = "feat-cell";
      const cv = document.createElement("canvas");
      cv.width = W; cv.height = H;
      const ctx = cv.getContext("2d");
      const img = ctx.createImageData(W, H);
      const off = item.c * plane;
      let maxV = 1e-6;
      for (let i = 0; i < plane; i++) if (featData[off + i] > maxV) maxV = featData[off + i];
      for (let i = 0; i < plane; i++) {
        const [r, g, b] = heatColor(featData[off + i] / maxV);
        img.data[i * 4] = r; img.data[i * 4 + 1] = g; img.data[i * 4 + 2] = b; img.data[i * 4 + 3] = 255;
      }
      ctx.putImageData(img, 0, 0);
      const label = document.createElement("span");
      label.textContent = `Ch #${item.c} (${item.score.toFixed(2)})`;
      cell.appendChild(cv);
      cell.appendChild(label);
      row.appendChild(cell);
    }
    stage.appendChild(row);
    container.appendChild(stage);
  }

  function renderHOGViz(container, hogObj) {
    const { hist, features } = hogObj;
    const grid = document.createElement("div");
    grid.className = "hog-viz-grid";

    // Star / orientation quiver plot (8x8 cells, 9 bins)
    const c1 = document.createElement("canvas");
    c1.width = 320; c1.height = 320;
    const ctx1 = c1.getContext("2d");
    ctx1.fillStyle = "#0f172a";
    ctx1.fillRect(0, 0, 320, 320);
    let maxBin = 1e-6;
    for (let i = 0; i < hist.length; i++) if (hist[i] > maxBin) maxBin = hist[i];
    ctx1.strokeStyle = "#38bdf8";
    ctx1.lineWidth = 1.6;
    for (let cy = 0; cy < 8; cy++) {
      for (let cx = 0; cx < 8; cx++) {
        const mx = cx * 40 + 20, my = cy * 40 + 20;
        const base = 9 * (cy * 8 + cx);
        for (let b = 0; b < 9; b++) {
          const mag = (hist[base + b] / maxBin) * 18;
          if (mag < 1.2) continue;
          const ang = (b * Math.PI) / 9;
          ctx1.beginPath();
          ctx1.moveTo(mx - Math.cos(ang) * mag, my - Math.sin(ang) * mag);
          ctx1.lineTo(mx + Math.cos(ang) * mag, my + Math.sin(ang) * mag);
          ctx1.stroke();
        }
      }
    }

    // 49x36 normalized descriptor heatmap
    const c2 = document.createElement("canvas");
    c2.width = 36; c2.height = 49;
    const ctx2 = c2.getContext("2d");
    const img2 = ctx2.createImageData(36, 49);
    let maxF = 1e-6;
    for (let i = 0; i < features.length; i++) if (features[i] > maxF) maxF = features[i];
    for (let i = 0; i < features.length; i++) {
      const [r, g, b] = heatColor(features[i] / maxF);
      img2.data[i * 4] = r; img2.data[i * 4 + 1] = g; img2.data[i * 4 + 2] = b; img2.data[i * 4 + 3] = 255;
    }
    ctx2.putImageData(img2, 0, 0);

    const card1 = document.createElement("div");
    card1.className = "hog-viz-card";
    card1.appendChild(c1);
    card1.innerHTML += "<div><strong>8×8 单元梯度方向直方图</strong>（9 方向 bin）</div>";
    card1.replaceChild(c1, card1.querySelector("canvas"));

    const card2 = document.createElement("div");
    card2.className = "hog-viz-card";
    card2.appendChild(c2);
    card2.innerHTML += "<div><strong>1,764 维 L2-Hys 归一化特征图</strong>（49 块 × 36 维）</div>";
    card2.replaceChild(c2, card2.querySelector("canvas"));

    grid.appendChild(card1);
    grid.appendChild(card2);
    container.appendChild(grid);
  }

  // Lazy model loader
  const MODEL_META = {
    basic: { label: "BasicCNN (Ep 47)", file: "models/basic.onnx", type: "cnn" },
    resnet: { label: "SmallResNet (Ep 50)", file: "models/resnet.onnx", type: "cnn" },
    dscnn: { label: "DS-CNN (Ep 47)", file: "models/dscnn.onnx", type: "cnn" },
    hog: { label: "HOG-MLP (Ep 50)", file: "models/hog_mlp.onnx", type: "hog" },
  };
  const sessions = {};
  let classes = null;
  let lastFeatures = {};
  let activeFeatModel = "basic";

  const setStatus = (msg, cls = "") => {
    const el = $("#statusBar");
    el.textContent = msg;
    el.className = "status-bar " + cls;
  };

  async function ensureLoaded() {
    if (!window.ort) {
      throw new Error("ONNX Runtime Web 未加载成功，请检查网络连接。");
    }
    if (!classes) {
      setStatus("正在加载 3,926 类汉字词表 classes.json ...");
      const resp = await fetch("models/classes.json");
      if (!resp.ok) throw new Error("classes.json 加载失败");
      classes = await resp.json();
    }
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
    for (const [key, meta] of Object.entries(MODEL_META)) {
      if (!sessions[key]) {
        setStatus(`正在加载 ${meta.label} 模型（首次加载后将缓存于浏览器）...`);
        sessions[key] = await ort.InferenceSession.create(meta.file, {
          executionProviders: ["wasm"],
        });
      }
    }
  }

  function renderFeatureTab() {
    const box = $("#featContainer");
    box.innerHTML = "";
    const data = lastFeatures[activeFeatModel];
    if (!data) {
      box.innerHTML = `<p style="color:var(--muted);font-size:13.5px;">点击“开始识别并可视化”后，这里将展示 <strong>${MODEL_META[activeFeatModel].label}</strong> 的中间特征图。</p>`;
      return;
    }
    if (activeFeatModel === "hog") {
      renderHOGViz(box, data);
    } else {
      renderFeatureMaps(box, data.f1.data, data.f1.dims, "Stage 1 / Conv Block 1");
      renderFeatureMaps(box, data.f2.data, data.f2.dims, "Stage 2 / Conv Block 2");
      renderFeatureMaps(box, data.f3.data, data.f3.dims, "Stage 3 / Conv Block 3");
    }
  }

  $$(".feat-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeFeatModel = btn.dataset.model;
      $$(".feat-tab").forEach((b) => b.classList.toggle("active", b === btn));
      renderFeatureTab();
    });
  });

  async function runInference() {
    const btn = $("#btnPredict");
    btn.disabled = true;
    try {
      const { tensor, gray01 } = preprocess();
      await ensureLoaded();
      setStatus("正在执行四模型本地推理与特征图提取...");

      const predGrid = $("#predGrid");
      predGrid.innerHTML = "";
      lastFeatures = {};

      const cnnTensor = new ort.Tensor("float32", tensor, [1, 1, 64, 64]);
      const hogObj = extractHOG(gray01);
      lastFeatures.hog = hogObj;
      const hogTensor = new ort.Tensor("float32", hogObj.features, [1, 1764]);

      for (const [key, meta] of Object.entries(MODEL_META)) {
        const t0 = performance.now();
        const inp = meta.type === "hog" ? hogTensor : cnnTensor;
        const out = await sessions[key].run({ input: inp });
        const dt = performance.now() - t0;

        const top = topK(out.logits.data, classes, 5);
        if (meta.type === "cnn") {
          lastFeatures[key] = { f1: out.feat1, f2: out.feat2, f3: out.feat3 };
        }

        const card = document.createElement("div");
        card.className = "pred-card";
        card.innerHTML = `
          <div class="pred-head">
            <h4>${meta.label}</h4>
            <span class="pill">${dt.toFixed(1)} ms</span>
          </div>
          <div class="pred-top">
            <div class="pred-char">${top[0].char}</div>
            <div class="pred-topk">
              ${top.map((t) => `
                <div class="topk-row">
                  <strong>${t.char}</strong>
                  <div class="topk-bar"><div class="topk-fill" style="width:${(t.prob * 100).toFixed(1)}%"></div></div>
                  <span>${(t.prob * 100).toFixed(1)}%</span>
                </div>
              `).join("")}
            </div>
          </div>
        `;
        predGrid.appendChild(card);
      }

      renderFeatureTab();
      setStatus("推理完成！点击下方模型标签可切换查看各网络层的实时特征图与 HOG 梯度方向图。", "ok");
    } catch (err) {
      console.error(err);
      setStatus("运行出错：" + err.message, "error");
    } finally {
      btn.disabled = false;
    }
  }

  $("#btnPredict").addEventListener("click", runInference);

  // Auto-load sample 1 visually onto the canvas (without auto-downloading ONNX until clicked)
  setGtLabel("铁");
  loadImageToCanvas("assets/exp1/demo_samples/s1.png").then(() => preprocess());

  // Full 694-char handwritten dataset browser
  let hwItems = [];
  let hwFiltered = [];
  let hwShown = 0;
  const HW_PAGE = 72;

  const renderHwGrid = (append = false) => {
    const grid = $("#hwGrid");
    if (!append) {
      grid.innerHTML = "";
      hwShown = 0;
    }
    const next = hwFiltered.slice(hwShown, hwShown + HW_PAGE);
    for (const item of next) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "hw-char-btn";
      btn.innerHTML = `
        <img src="assets/exp1/handwritten_all/${item.file}" alt="${item.label}" loading="lazy">
        <div class="hw-char-meta"><strong>${item.label}</strong><span class="hw-tag ${item.split}">${item.split}</span></div>
      `;
      btn.addEventListener("click", async () => {
        $$(".hw-char-btn.active").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        setGtLabel(`${item.label} (${item.split})`);
        await loadImageToCanvas(`assets/exp1/handwritten_all/${item.file}`);
        window.scrollTo({ top: 0, behavior: "smooth" });
        runInference();
      });
      grid.appendChild(btn);
    }
    hwShown += next.length;
    $("#hwCount").textContent = `显示 ${hwShown} / ${hwFiltered.length} 字`;
    $("#hwLoadMore").style.display = hwShown < hwFiltered.length ? "inline-block" : "none";
  };

  const applyHwFilter = () => {
    const sp = $("#hwSplitFilter").value;
    const q = $("#hwSearch").value.trim();
    hwFiltered = hwItems.filter((item) => {
      if (sp !== "all" && item.split !== sp) return false;
      if (q && !item.label.includes(q)) return false;
      return true;
    });
    renderHwGrid(false);
  };

  $("#hwSplitFilter").addEventListener("change", applyHwFilter);
  $("#hwSearch").addEventListener("input", applyHwFilter);
  $("#hwLoadMore").addEventListener("click", () => renderHwGrid(true));
  $("#hwRandom").addEventListener("click", async () => {
    if (!hwFiltered.length) return;
    const item = hwFiltered[Math.floor(Math.random() * hwFiltered.length)];
    setGtLabel(`${item.label} (${item.split})`);
    await loadImageToCanvas(`assets/exp1/handwritten_all/${item.file}`);
    window.scrollTo({ top: 0, behavior: "smooth" });
    runInference();
  });

  fetch("assets/exp1/handwritten_all/manifest.json")
    .then((r) => r.json())
    .then((data) => {
      hwItems = data;
      applyHwFilter();
    })
    .catch((err) => {
      console.error(err);
      $("#hwCount").textContent = "数据集清单加载失败";
    });
})();
