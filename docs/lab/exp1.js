(() => {
  'use strict';

  const MODEL_URLS = {
    basic: '../models/lab/basic_viz.onnx',
    resnet: '../models/lab/resnet_viz.onnx',
    dscnn: '../models/lab/dscnn_viz.onnx',
  };

  const LAYER_MAP = {
    basic: [
      { id: 'block1_c1', name: 'Block1 Conv1 + BN + ReLU', raw: 'b1_c1_raw', act: 'b1_c1_act', kernel: '3×3', stride: 1, pad: 1, actFn: 'ReLU', math: 'Y(i,j) = Σ_m Σ_n X(i+m, j+n) · K(m,n)\n输出经 BatchNorm2d 与 ReLU(x)=max(0,x)。' },
      { id: 'block1_p', name: 'Block1 Conv2 + BN + ReLU + MaxPool', raw: 'b1_p_raw', act: 'b1_p_act', kernel: '3×3 → 2×2 Pool', stride: '1 → 2', pad: '1 → 0', actFn: 'ReLU + MaxPool', math: '2×2 最大池化将空间尺寸从 64×64 降至 32×32。' },
      { id: 'block2_c1', name: 'Block2 Conv1 + BN + ReLU', raw: 'b2_c1_raw', act: 'b2_c1_act', kernel: '3×3', stride: 1, pad: 1, actFn: 'ReLU', math: '通道数从 32 升至 64，提取部首与局部结构。' },
      { id: 'block2_p', name: 'Block2 Conv2 + BN + ReLU + MaxPool', raw: 'b2_p_raw', act: 'b2_p_act', kernel: '3×3 → 2×2 Pool', stride: '1 → 2', pad: '1 → 0', actFn: 'ReLU + MaxPool', math: '空间尺寸从 32×32 降至 16×16。' },
      { id: 'block3_c1', name: 'Block3 Conv1 + BN + ReLU', raw: 'b3_c1_raw', act: 'b3_c1_act', kernel: '3×3', stride: 1, pad: 1, actFn: 'ReLU', math: '通道数从 64 升至 128，提取整字高层语义。' },
      { id: 'block3_p', name: 'Block3 Conv2 + BN + ReLU + MaxPool', raw: 'b3_p_raw', act: 'b3_p_act', kernel: '3×3 → 2×2 Pool', stride: '1 → 2', pad: '1 → 0', actFn: 'ReLU + MaxPool', math: '输出 [1,128,8,8]，随后 AdaptiveAvgPool2d(1) → Linear(128, 3926)。' },
    ],
    resnet: [
      { id: 'stem', name: 'Stem Conv + BN + ReLU', raw: 'stem_raw', act: 'stem_act', kernel: '3×3', stride: 1, pad: 1, actFn: 'ReLU', math: 'Stem: 1→32 通道，保持 64×64 分辨率。' },
      { id: 'res1', name: 'Stage 1 Residual Blocks (32ch)', raw: 'b0_sum', act: 'res1_act', kernel: '3×3 (stride 2 → 1)', stride: '2,1', pad: 1, actFn: 'ReLU(main+shortcut)', math: '下采样 Shortcut 实际实现为：AvgPool2d(2,2,ceil_mode=True) → 1×1 Conv → BN。' },
      { id: 'res2', name: 'Stage 2 Residual Blocks (64ch)', raw: 'b2_sum', act: 'res2_act', kernel: '3×3 (stride 2 → 1)', stride: '2,1', pad: 1, actFn: 'ReLU(main+shortcut)', math: 'Output = ReLU(MainBranch(x) + ProjectionShortcut(x))。' },
      { id: 'res3', name: 'Stage 3 Residual Blocks (128ch)', raw: 'b4_sum', act: 'res3_act', kernel: '3×3 (stride 2 → 1)', stride: '2,1', pad: 1, actFn: 'ReLU(main+shortcut)', math: '输出 [1,128,8,8] → AdaptiveAvgPool2d(1) → Linear(128, 3926)。' },
    ],
    dscnn: [
      { id: 'ds1', name: 'Block1 DW-PW Separable (32ch)', raw: 'b1_dw_raw', act: 'b1_out', kernel: '3×3 DW + 1×1 PW', stride: 1, pad: 1, actFn: 'ReLU', math: '普通卷积参数: K²·C_in·C_out\n深度可分离: K²·C_in + C_in·C_out（不含 BN/Bias）。' },
      { id: 'ds2', name: 'Block2 DW-PW Separable (64ch)', raw: 'b2_dw_raw', act: 'b2_out', kernel: '3×3 DW + 1×1 PW', stride: 1, pad: 1, actFn: 'ReLU', math: '空间卷积(groups=C)与通道融合(1×1)彻底解耦。' },
      { id: 'ds3', name: 'Block3 DW-PW Separable (128ch)', raw: 'b3_dw_raw', act: 'b3_out', kernel: '3×3 DW + 1×1 PW', stride: 1, pad: 1, actFn: 'ReLU', math: '输出 [1,128,8,8] → AdaptiveAvgPool2d(1) → Linear(128, 3926)。' },
    ],
  };

  const state = {
    meta: null,
    sessions: {},
    model: 'basic',
    topK: 5,
    cmap: 'heat',
    gtLabel: null,
    inputTensor: null, // Float32Array length 64*64
    results: {},       // { basic: { outputs, top10, latency }, resnet: ..., dscnn: ... }
    layerCh: {},
    layerView: {},     // 'act' | 'raw'
    specialBlock: 'block1',
    specialCh: 0,
  };

  const $ = (id) => document.getElementById(id);

  function setStatus(msg, cls = '') {
    const el = $('statusLine');
    el.textContent = msg;
    el.className = 'status-line' + (cls ? ' ' + cls : '');
  }

  function statsOf(arr) {
    let mn = Infinity, mx = -Infinity, sum = 0;
    for (let i = 0; i < arr.length; i++) {
      const v = arr[i];
      if (v < mn) mn = v;
      if (v > mx) mx = v;
      sum += v;
    }
    const mean = sum / arr.length;
    let sq = 0;
    for (let i = 0; i < arr.length; i++) {
      const d = arr[i] - mean;
      sq += d * d;
    }
    return { min: mn, max: mx, mean, std: Math.sqrt(sq / arr.length) };
  }

  function drawMapToCanvas(canvas, slice, h, w, cmap = 'heat', scale = 1) {
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d');
    const img = ctx.createImageData(w, h);
    let mn = Infinity, mx = -Infinity;
    for (let i = 0; i < slice.length; i++) {
      const v = slice[i];
      if (v < mn) mn = v;
      if (v > mx) mx = v;
    }
    const range = mx - mn;
    const absMax = Math.max(Math.abs(mn), Math.abs(mx), 1e-6);

    for (let i = 0; i < slice.length; i++) {
      const v = slice[i];
      let r, g, b;
      if (cmap === 'gray') {
        const t = range < 1e-8 ? 0 : (v - mn) / range;
        r = g = b = t;
      } else if (cmap === 'div') {
        const t = Math.max(-1, Math.min(1, v / absMax));
        r = t >= 0 ? 1 : 1 + t * 0.78;
        g = 1 - Math.abs(t) * 0.75;
        b = t >= 0 ? 1 - t * 0.78 : 1;
      } else {
        const t = range < 1e-8 ? 0 : (v - mn) / range;
        r = Math.max(0, Math.min(1, 1.6 * t - 0.35)) * 0.92 + 0.06;
        g = Math.max(0, Math.min(1, 1.5 * Math.min(t, 1 - t * 0.35) + 0.12)) * 0.88 + 0.08;
        b = Math.max(0, Math.min(1, 1 - 1.35 * t)) * 0.72 + 0.18;
      }
      const p = i * 4;
      img.data[p] = Math.round(r * 255);
      img.data[p + 1] = Math.round(g * 255);
      img.data[p + 2] = Math.round(b * 255);
      img.data[p + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    if (scale > 1) {
      canvas.style.imageRendering = 'pixelated';
    }
  }

  function channelSlice(tensor, ch) {
    const [, c, h, w] = tensor.dims;
    const cc = Math.max(0, Math.min(c - 1, ch));
    const offset = cc * h * w;
    return { slice: tensor.data.subarray(offset, offset + h * w), c, h, w, ch: cc };
  }

  function softmaxTop10(logitsTensor) {
    const logits = logitsTensor.data;
    let mx = -Infinity;
    for (let i = 0; i < logits.length; i++) if (logits[i] > mx) mx = logits[i];
    const exps = new Float32Array(logits.length);
    let sum = 0;
    for (let i = 0; i < logits.length; i++) {
      const e = Math.exp(logits[i] - mx);
      exps[i] = e;
      sum += e;
    }
    const idxs = Array.from({ length: logits.length }, (_, i) => i);
    idxs.sort((a, b) => exps[b] - exps[a]);
    return idxs.slice(0, 10).map((idx, r) => ({
      rank: r + 1,
      idx,
      char: state.meta.classes[idx] || String(idx),
      prob: exps[idx] / sum,
      logit: logits[idx],
    }));
  }

  async function preprocessImage(imgEl) {
    const origC = document.createElement('canvas');
    origC.width = imgEl.naturalWidth || imgEl.width;
    origC.height = imgEl.naturalHeight || imgEl.height;
    const octx = origC.getContext('2d');
    octx.drawImage(imgEl, 0, 0);
    const origUrl = origC.toDataURL('image/png');

    // Grayscale canvas
    const grayC = document.createElement('canvas');
    grayC.width = origC.width;
    grayC.height = origC.height;
    const gctx = grayC.getContext('2d');
    const gd = octx.getImageData(0, 0, origC.width, origC.height);
    for (let i = 0; i < gd.data.length; i += 4) {
      const y = Math.round(0.299 * gd.data[i] + 0.587 * gd.data[i + 1] + 0.114 * gd.data[i + 2]);
      gd.data[i] = gd.data[i + 1] = gd.data[i + 2] = y;
      gd.data[i + 3] = 255;
    }
    gctx.putImageData(gd, 0, 0);
    const grayUrl = grayC.toDataURL('image/png');

    // Letterbox 64x64 with white background (matching train_full.py Letterbox)
    const lbC = document.createElement('canvas');
    lbC.width = 64;
    lbC.height = 64;
    const lctx = lbC.getContext('2d');
    lctx.fillStyle = '#ffffff';
    lctx.fillRect(0, 0, 64, 64);
    const scale = Math.min(64 / grayC.width, 64 / grayC.height);
    const nw = Math.max(1, Math.round(grayC.width * scale));
    const nh = Math.max(1, Math.round(grayC.height * scale));
    const dx = Math.floor((64 - nw) / 2);
    const dy = Math.floor((64 - nh) / 2);
    lctx.drawImage(grayC, dx, dy, nw, nh);
    const lbUrl = lbC.toDataURL('image/png');

    // Normalize [-1, 1]
    const ld = lctx.getImageData(0, 0, 64, 64).data;
    const tensor = new Float32Array(64 * 64);
    for (let i = 0; i < 64 * 64; i++) {
      tensor[i] = (ld[i * 4] / 255.0 - 0.5) / 0.5;
    }
    state.inputTensor = tensor;

    const st = statsOf(tensor);
    $('prepStrip').innerHTML = `
      <div class="prep-box"><img src="${origUrl}" alt="Original"><div><strong>Original Image</strong></div><small>${origC.width}×${origC.height}</small></div>
      <div class="prep-box"><img src="${grayUrl}" alt="Gray"><div><strong>Grayscale</strong></div><small>1 channel (L)</small></div>
      <div class="prep-box"><img src="${lbUrl}" alt="Letterbox"><div><strong>Letterbox 64×64</strong></div><small>白底居中缩放</small></div>
      <div class="prep-box active"><img src="${lbUrl}" alt="Normalized" style="filter:contrast(1.1);"><div><strong>Normalized Tensor</strong></div><small>[${st.min.toFixed(2)}, ${st.max.toFixed(2)}]</small></div>
    `;
  }

  async function ensureSession(name) {
    if (state.sessions[name]) return state.sessions[name];
    setStatus(`正在加载 ${name.toUpperCase()} ONNX 模型（首次约需 1–3 秒）…`);
    state.sessions[name] = await ort.InferenceSession.create(MODEL_URLS[name], {
      executionProviders: ['wasm'],
    });
    return state.sessions[name];
  }

  async function runAllModels() {
    if (!state.inputTensor) return;
    $('btnRun').disabled = true;
    try {
      const feedTensor = new ort.Tensor('float32', state.inputTensor, [1, 1, 64, 64]);
      for (const name of ['basic', 'resnet', 'dscnn']) {
        const sess = await ensureSession(name);
        const t0 = performance.now();
        const outputs = await sess.run({ input: feedTensor });
        const dt = performance.now() - t0;
        state.results[name] = {
          outputs,
          top10: softmaxTop10(outputs.logits),
          latency: dt,
        };
      }
      renderCurrentModel();
      renderComparison();
      const pred = state.results[state.model].top10[0];
      setStatus(`浏览器端推理完成 · 当前模型 ${state.model.toUpperCase()} 预测：「${pred.char}」 (${(pred.prob * 100).toFixed(2)}%)`, 'ok');
    } catch (err) {
      console.error(err);
      setStatus(`推理失败：${err.message}`, 'err');
    } finally {
      $('btnRun').disabled = false;
    }
  }

  function renderCurrentModel() {
    const res = state.results[state.model];
    if (!res) return;
    const layers = LAYER_MAP[state.model];
    const stack = $('layerStack');
    stack.innerHTML = '';

    layers.forEach((lay, i) => {
      const view = state.layerView[lay.id] || 'act';
      const tensorKey = view === 'raw' ? lay.raw : lay.act;
      const tensor = res.outputs[tensorKey];
      const [_, c, h, w] = tensor.dims;
      const selCh = Math.min(c - 1, state.layerCh[lay.id] || 0);
      const { slice } = channelSlice(tensor, selCh);
      const st = statsOf(slice);

      const sec = document.createElement('section');
      sec.className = 'layer-section';
      sec.innerHTML = `
        <div class="layer-head">
          <div class="layer-title-group">
            <span class="layer-idx">L${i + 1}</span>
            <span class="layer-name">${lay.name}</span>
            <span class="layer-shape">[1, ${c}, ${h}, ${w}]</span>
          </div>
          <div class="layer-actions">
            <div class="seg-group">
              <button class="seg-btn ${view === 'raw' ? 'active' : ''}" data-act="view" data-lid="${lay.id}" data-v="raw">Raw</button>
              <button class="seg-btn ${view === 'act' ? 'active' : ''}" data-act="view" data-lid="${lay.id}" data-v="act">Activated</button>
            </div>
            <button class="btn small" data-toggle-math="math-${lay.id}">Math</button>
          </div>
        </div>
        <div class="layer-body">
          <div class="fmap-layout">
            <div class="fmap-main">
              <canvas id="main-c-${lay.id}"></canvas>
              <div class="mono" style="font-size:11px;color:var(--muted);">ch ${selCh} / ${c - 1} · ${h}×${w}</div>
            </div>
            <div>
              <div class="stat-strip">
                <span>min: <strong>${st.min.toFixed(4)}</strong></span>
                <span>max: <strong>${st.max.toFixed(4)}</strong></span>
                <span>mean: <strong>${st.mean.toFixed(4)}</strong></span>
                <span>std: <strong>${st.std.toFixed(4)}</strong></span>
                <span>kernel: <strong>${lay.kernel}</strong></span>
                <span>stride: <strong>${lay.stride}</strong></span>
              </div>
              <div class="fmap-grid" id="grid-${lay.id}"></div>
              <div id="math-${lay.id}" class="math-drawer">${lay.math}\n当前输出张量：[1, ${c}, ${h}, ${w}] (${view === 'raw' ? '激活前' : '激活后'})</div>
            </div>
          </div>
        </div>
      `;
      stack.appendChild(sec);
      if (i < layers.length - 1) {
        const arrow = document.createElement('div');
        arrow.className = 'layer-connector';
        arrow.textContent = '↓';
        stack.appendChild(arrow);
      }

      drawMapToCanvas(sec.querySelector(`#main-c-${lay.id}`), slice, h, w, state.cmap);

      const grid = sec.querySelector(`#grid-${lay.id}`);
      const showN = Math.min(c, 16);
      for (let ch = 0; ch < showN; ch++) {
        const tile = document.createElement('div');
        tile.className = 'ch-tile' + (ch === selCh ? ' active' : '');
        const cv = document.createElement('canvas');
        cv.style.width = '100%';
        cv.style.aspectRatio = '1/1';
        cv.style.imageRendering = 'pixelated';
        cv.style.display = 'block';
        const s2 = channelSlice(tensor, ch);
        drawMapToCanvas(cv, s2.slice, s2.h, s2.w, state.cmap);
        tile.appendChild(cv);
        const lb = document.createElement('span');
        lb.textContent = `c${ch}`;
        tile.appendChild(lb);
        tile.addEventListener('click', () => {
          state.layerCh[lay.id] = ch;
          renderCurrentModel();
        });
        grid.appendChild(tile);
      }
    });

    // Special block decomposition for ResNet & DS-CNN
    const specSec = $('sec-special');
    if (state.model === 'resnet' || state.model === 'dscnn') {
      specSec.style.display = '';
      renderSpecialBlock();
    } else {
      specSec.style.display = 'none';
    }

    renderOutput();
  }

  function renderSpecialBlock() {
    const res = state.results[state.model];
    if (!res) return;
    const b = state.specialBlock;
    const body = $('specialBody');
    if (state.model === 'resnet') {
      $('specialIdx').textContent = 'RESIDUAL';
      $('specialTitle').textContent = `SmallResNet ${b.toUpperCase()} — Main Branch + Shortcut Decomposition`;
      const prefix = b === 'block1' ? 'b0' : b === 'block2' ? 'b2' : 'b4';
      const cards = [
        { label: 'Main Branch (Conv→BN→ReLU→Conv→BN)', key: `${prefix}_main`, cmap: 'div' },
        { label: 'Shortcut (AvgPool + 1×1 Conv + BN)', key: `${prefix}_sc`, cmap: 'div' },
        { label: 'Element-wise Sum (Main + Shortcut)', key: `${prefix}_sum`, cmap: 'div' },
        { label: 'Output = ReLU(Sum)', key: `${prefix}_out`, cmap: 'heat' },
      ];
      body.innerHTML = `<div class="grid-4">${cards.map((cd, i) => `
        <div class="fmap-main">
          <canvas id="spec-c-${i}"></canvas>
          <div style="font-size:11.5px;font-weight:600;margin-top:4px;">${cd.label}</div>
          <div id="spec-s-${i}" class="mono" style="font-size:10.5px;color:var(--muted);"></div>
        </div>`).join('')}</div>`;
      cards.forEach((cd, i) => {
        const s = channelSlice(res.outputs[cd.key], state.specialCh);
        const st = statsOf(s.slice);
        drawMapToCanvas($(`spec-c-${i}`), s.slice, s.h, s.w, cd.cmap);
        $(`spec-s-${i}`).textContent = `${s.h}×${s.w} · [${st.min.toFixed(2)}, ${st.max.toFixed(2)}]`;
      });
    } else if (state.model === 'dscnn') {
      $('specialIdx').textContent = 'DS-CONV';
      $('specialTitle').textContent = `DS-CNN ${b.toUpperCase()} — Depthwise vs Pointwise Separable Conv`;
      const prefix = b === 'block1' ? 'b1' : b === 'block2' ? 'b2' : 'b3';
      const ci = res.outputs[`${prefix}_std`].dims[1];
      const stdP = 9 * ci * ci;
      const dsP = 9 * ci + ci * ci;
      const cards = [
        { label: 'Standard Conv Output', key: `${prefix}_std`, cmap: 'heat' },
        { label: 'Depthwise 3×3 (groups=C) Raw', key: `${prefix}_dw_raw`, cmap: 'div' },
        { label: 'Pointwise 1×1 Output', key: `${prefix}_pw_act`, cmap: 'heat' },
        { label: 'After MaxPool2d(2)', key: `${prefix}_out`, cmap: 'heat' },
      ];
      body.innerHTML = `
        <div class="stat-strip" style="margin-top:0;">
          <span>C_in = C_out = <strong>${ci}</strong></span>
          <span>Standard 3×3 params: <strong>${stdP.toLocaleString()}</strong></span>
          <span>Depthwise+Pointwise params: <strong>${dsP.toLocaleString()}</strong></span>
          <span>压缩比: <strong>${(stdP / dsP).toFixed(2)}×</strong>（不含 BN/Bias）</span>
        </div>
        <div class="grid-4">${cards.map((cd, i) => `
          <div class="fmap-main">
            <canvas id="spec-c-${i}"></canvas>
            <div style="font-size:11.5px;font-weight:600;margin-top:4px;">${cd.label}</div>
            <div id="spec-s-${i}" class="mono" style="font-size:10.5px;color:var(--muted);"></div>
          </div>`).join('')}</div>`;
      cards.forEach((cd, i) => {
        const s = channelSlice(res.outputs[cd.key], state.specialCh);
        const st = statsOf(s.slice);
        drawMapToCanvas($(`spec-c-${i}`), s.slice, s.h, s.w, cd.cmap);
        $(`spec-s-${i}`).textContent = `${s.h}×${s.w} · [${st.min.toFixed(2)}, ${st.max.toFixed(2)}]`;
      });
    }
  }

  function renderOutput() {
    const res = state.results[state.model];
    if (!res) return;
    const rows = res.top10.slice(0, state.topK);
    const pred = rows[0];
    const gt = state.gtLabel;
    const okBadge = gt
      ? (pred.char === gt ? `<span class="badge ok">✓ Correct (GT: ${gt})</span>` : `<span class="badge err">✗ Incorrect (GT: ${gt})</span>`)
      : `<span class="badge">自定义图片（无 Ground Truth）</span>`;

    $('outputBody').innerHTML = `
      <div style="display:flex;align-items:center;gap:12px;margin-bottom:12px;flex-wrap:wrap;">
        <span style="font-size:28px;font-weight:800;">${pred.char}</span>
        <span>置信度 <strong>${(pred.prob * 100).toFixed(2)}%</strong> · 延迟 <strong>${res.latency.toFixed(1)} ms</strong> (WASM)</span>
        ${okBadge}
      </div>
      ${rows.map((r) => `
        <div class="prob-row">
          <div><strong>${r.rank}. ${r.char}</strong></div>
          <div class="prob-bar"><div class="prob-fill ${r.rank === 1 ? '' : 'muted'}" style="width:${(r.prob * 100).toFixed(2)}%;"></div></div>
          <div class="mono" style="text-align:right;">${(r.prob * 100).toFixed(2)}%</div>
        </div>
      `).join('')}
    `;
  }

  function renderComparison() {
    const names = [
      { id: 'basic', title: 'Basic CNN' },
      { id: 'resnet', title: 'SmallResNet' },
      { id: 'dscnn', title: 'DS-CNN' },
    ];
    $('compareBody').innerHTML = `<div class="grid-3">${names.map((n) => {
      const r = state.results[n.id];
      const m = state.meta.official_metrics[n.id];
      const params = state.meta.params[n.id];
      const top5 = r ? r.top10.slice(0, 5) : [];
      return `
        <div class="layer-section" style="margin:0;">
          <div class="layer-head">
            <span class="layer-name">${n.title}</span>
            <span class="mono" style="font-size:11px;color:var(--muted);">${params.toLocaleString()} params</span>
          </div>
          <div class="layer-body">
            <div style="font-size:12px;color:var(--muted);margin-bottom:8px;">
              公开测试 Top-1: <strong>${m.official_test}%</strong> · 手写测试: <strong>${m.hw_test}%</strong><br>
              浏览器推理耗时: <strong>${r ? r.latency.toFixed(1) + ' ms' : '—'}</strong>
            </div>
            ${top5.map((t) => `
              <div class="prob-row" style="grid-template-columns:56px 1fr 56px;font-size:12px;">
                <span>${t.rank}. ${t.char}</span>
                <div class="prob-bar" style="height:9px;"><div class="prob-fill ${t.rank === 1 ? 'teal' : 'muted'}" style="width:${(t.prob * 100).toFixed(1)}%;"></div></div>
                <span class="mono" style="text-align:right;">${(t.prob * 100).toFixed(1)}%</span>
              </div>
            `).join('')}
          </div>
        </div>
      `;
    }).join('')}</div>`;
  }

  function renderGradVerify() {
    const gv = state.meta.grad_verify || {};
    const keys = Object.keys(gv);
    if (!keys.length) {
      $('gradBody').innerHTML = '<p style="color:var(--muted);margin:0;">未找到 grad_check.json。</p>';
      return;
    }
    const rows = [];
    keys.forEach((mod) => {
      const obj = gv[mod];
      Object.entries(obj).forEach(([k, v]) => {
        const val = typeof v === 'number' ? (v === 0 ? '0' : v.toExponential(3)) : String(v);
        rows.push(`<tr><td class="mono">${mod}</td><td class="mono">${k}</td><td class="mono" colspan="2">${val}</td></tr>`);
      });
    });
    $('gradBody').innerHTML = `
      <p style="margin-top:0;color:var(--muted);font-size:13px;">直接读取实验一真实保存的 <code>experiment1/result/MANUAL_CNN/grad_check.json</code>（NumPy 解析梯度 vs 中心差分数值梯度）：</p>
      <table class="meta-table">
        <thead><tr><th>Module</th><th>Gradient</th><th>Max Abs Error</th><th>Max Rel Error</th></tr></thead>
        <tbody>${rows.join('')}</tbody>
      </table>
    `;
  }

  async function loadSample(sampleId) {
    const s = state.meta.samples.find((x) => x.id === sampleId) || state.meta.samples[0];
    if (!s) return;
    state.gtLabel = s.label;
    $('gtPill').textContent = `Ground Truth: ${s.label} (${s.split})`;
    const img = new Image();
    img.crossOrigin = 'anonymous';
    await new Promise((resolve, reject) => {
      img.onload = resolve;
      img.onerror = reject;
      img.src = s.src;
    });
    await preprocessImage(img);
    await runAllModels();
  }

  function bindEvents() {
    $('modelSwitch').addEventListener('click', (e) => {
      const btn = e.target.closest('button[data-model]');
      if (!btn) return;
      state.model = btn.dataset.model;
      document.querySelectorAll('#modelSwitch .seg-btn').forEach((b) => b.classList.toggle('active', b === btn));
      renderCurrentModel();
    });

    $('topkSwitch').addEventListener('click', (e) => {
      const btn = e.target.closest('button[data-k]');
      if (!btn) return;
      state.topK = Number(btn.dataset.k);
      document.querySelectorAll('#topkSwitch .seg-btn').forEach((b) => b.classList.toggle('active', b === btn));
      renderOutput();
    });

    $('sampleSelect').addEventListener('change', (e) => loadSample(e.target.value));
    $('btnRun').addEventListener('click', () => runAllModels());
    $('btnReset').addEventListener('click', () => {
      state.layerCh = {};
      state.layerView = {};
      loadSample(state.meta.samples[0].id);
    });

    $('fileInput').addEventListener('change', async (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      state.gtLabel = null;
      $('gtPill').textContent = 'Ground Truth: (自定义上传)';
      const url = URL.createObjectURL(file);
      const img = new Image();
      await new Promise((resolve, reject) => {
        img.onload = resolve;
        img.onerror = reject;
        img.src = url;
      });
      await preprocessImage(img);
      URL.revokeObjectURL(url);
      await runAllModels();
    });

    $('specialBlockSelect').addEventListener('change', (e) => {
      state.specialBlock = e.target.value;
      renderSpecialBlock();
    });
    $('specialLoad').addEventListener('click', () => {
      state.specialCh = Math.max(0, Number($('specialCh').value) || 0);
      renderSpecialBlock();
    });

    document.body.addEventListener('click', (e) => {
      const mathBtn = e.target.closest('button[data-toggle-math]');
      if (mathBtn) {
        const el = $(mathBtn.dataset.toggleMath);
        if (el) el.classList.toggle('open');
        return;
      }
      const viewBtn = e.target.closest('button[data-act="view"]');
      if (viewBtn) {
        state.layerView[viewBtn.dataset.lid] = viewBtn.dataset.v;
        renderCurrentModel();
      }
    });
  }

  async function init() {
    try {
      const res = await fetch('../models/lab/exp1_meta.json');
      if (!res.ok) throw new Error('无法读取 exp1_meta.json');
      state.meta = await res.json();
      $('sampleSelect').innerHTML = state.meta.samples
        .map((s) => `<option value="${s.id}">${s.label} (${s.split} · ${s.id})</option>`)
        .join('');
      bindEvents();
      renderGradVerify();
      await loadSample(state.meta.samples[0].id);
    } catch (err) {
      console.error(err);
      setStatus(`初始化失败：${err.message}`, 'err');
    }
  }

  init();
})();
