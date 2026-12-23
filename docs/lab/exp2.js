(() => {
  'use strict';

  const state = {
    meta: null,
    snap: null,
    snapCache: {},
    encCh: {},
    encView: {}, // conv1: 'act' | 'raw'
    vecPage: 0,
    vecSel: 0,
    step: 0,
    topK: 5,
    timer: null,
  };

  const $ = (id) => document.getElementById(id);

  function setStatus(msg, cls = '') {
    const el = $('statusLine');
    el.textContent = msg;
    el.className = 'status-line' + (cls ? ' ' + cls : '');
  }

  function decodeB64U8(b64) {
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }

  function drawU8ToCanvas(canvas, chObj, cmap = 'heat') {
    const { w, h, u8 } = chObj;
    const bytes = decodeB64U8(u8);
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d');
    const img = ctx.createImageData(w, h);
    for (let i = 0; i < bytes.length; i++) {
      const t = bytes[i] / 255;
      let r, g, b;
      if (cmap === 'gray') {
        r = g = b = t;
      } else if (cmap === 'div') {
        const s = t * 2 - 1;
        r = s >= 0 ? 1 : 1 + s * 0.78;
        g = 1 - Math.abs(s) * 0.75;
        b = s >= 0 ? 1 - s * 0.78 : 1;
      } else {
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
  }

  function drawVecStrip(canvas, values, isSigmoid = false) {
    const n = values.length;
    canvas.width = n;
    canvas.height = 18;
    const ctx = canvas.getContext('2d');
    const img = ctx.createImageData(n, 18);
    let absMax = 1e-6;
    if (!isSigmoid) {
      for (let i = 0; i < n; i++) absMax = Math.max(absMax, Math.abs(values[i]));
    }
    for (let x = 0; x < n; x++) {
      const v = values[x];
      let r, g, b;
      if (isSigmoid) {
        const t = Math.max(0, Math.min(1, v));
        r = 1 - t * 0.88;
        g = 1 - t * 0.65;
        b = 1 - t * 0.12;
      } else {
        const t = Math.max(-1, Math.min(1, v / absMax));
        r = t >= 0 ? 1 : 1 + t * 0.78;
        g = 1 - Math.abs(t) * 0.72;
        b = t >= 0 ? 1 - t * 0.78 : 1;
      }
      const R = Math.round(r * 255);
      const G = Math.round(g * 255);
      const B = Math.round(b * 255);
      for (let y = 0; y < 18; y++) {
        const p = (y * n + x) * 4;
        img.data[p] = R;
        img.data[p + 1] = G;
        img.data[p + 2] = B;
        img.data[p + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }

  function renderPrep() {
    const s = state.snap;
    $('prepBody').innerHTML = `
      <div style="text-align:center;">
        <img src="${s.img_src}" alt="${s.file_name}" style="max-width:260px;max-height:220px;border-radius:6px;border:1px solid var(--border);">
        <div class="mono" style="font-size:11.5px;color:var(--muted);margin-top:6px;">${s.file_name} · ${s.orig_size[0]}×${s.orig_size[1]}</div>
      </div>
      <div>
        <table class="meta-table">
          <tbody>
            <tr><th>Category / Difficulty</th><td>${s.category} / ${s.difficulty} (${s.split})</td></tr>
            <tr><th>Original Size</th><td class="mono">${s.orig_size[0]} × ${s.orig_size[1]} RGB</td></tr>
            <tr><th>Resized Input</th><td class="mono">[1, 3, 224, 224]</td></tr>
            <tr><th>Normalization</th><td class="mono">ImageNet mean/std</td></tr>
            <tr><th>RNN Caption</th><td class="mono">${s.rnn.caption}</td></tr>
            <tr><th>LSTM Caption</th><td class="mono">${s.lstm.caption}</td></tr>
          </tbody>
        </table>
      </div>
    `;
  }

  function renderEncoder() {
    const stack = $('encoderStack');
    stack.innerHTML = '';
    const specs = state.meta.encoder_layers;

    specs.forEach((sp, i) => {
      const hasRaw = sp.id === 'conv1';
      const view = hasRaw ? (state.encView[sp.id] || 'act') : 'act';
      const key = view === 'raw' ? 'conv1_raw' : sp.id;
      const lay = state.snap.enc_layers[key];
      if (!lay) return;
      const [c, h, w] = lay.shape;
      const selCh = Math.min(lay.num_stored - 1, state.encCh[sp.id] || 0);
      const chObj = lay.channels[selCh];
      const chSt = lay.ch_stats[selCh];

      const sec = document.createElement('section');
      sec.className = 'layer-section';
      sec.innerHTML = `
        <div class="layer-head">
          <div class="layer-title-group">
            <span class="layer-idx">02.${i + 1}</span>
            <span class="layer-name">ResNet50 · ${sp.name || sp.id}</span>
            <span class="layer-shape">[1, ${c}, ${h}, ${w}]</span>
          </div>
          <div class="layer-actions">
            ${hasRaw ? `
              <div class="seg-group">
                <button class="seg-btn ${view === 'raw' ? 'active' : ''}" data-enc-view="raw" data-id="${sp.id}">Raw</button>
                <button class="seg-btn ${view === 'act' ? 'active' : ''}" data-enc-view="act" data-id="${sp.id}">Activated</button>
              </div>` : ''}
            <button class="btn small" data-toggle-math="math-enc-${sp.id}">Math</button>
          </div>
        </div>
        <div class="layer-body">
          <div class="fmap-layout">
            <div class="fmap-main">
              <canvas id="enc-main-${sp.id}"></canvas>
              <div class="mono" style="font-size:11px;color:var(--muted);">ch ${selCh} (前 ${lay.num_stored}/${c} 通道) · ${h}×${w}</div>
            </div>
            <div>
              <div class="stat-strip">
                <span>ch min: <strong>${chSt.min}</strong></span>
                <span>ch max: <strong>${chSt.max}</strong></span>
                <span>ch mean: <strong>${chSt.mean}</strong></span>
                <span>ch std: <strong>${chSt.std}</strong></span>
                <span>full tensor mean/std: <strong>${lay.stats.mean} / ${lay.stats.std}</strong></span>
              </div>
              <div class="fmap-grid" id="enc-grid-${sp.id}"></div>
              <div id="math-enc-${sp.id}" class="math-drawer">Layer: ${sp.name || sp.id} · Shape: [1, ${c}, ${h}, ${w}]\nKernel: ${sp.kernel || '—'} · Stride: ${sp.stride || '—'} · Padding: ${sp.padding ?? '—'} · Activation: ${sp.activation || 'ReLU'}\n注：静态网页快照保存每层前 ${lay.num_stored} 个真实通道（空间上限 28×28，uint8 量化），统计量来自完整原始张量。</div>
            </div>
          </div>
        </div>
      `;
      stack.appendChild(sec);
      if (i < specs.length - 1) {
        const arrow = document.createElement('div');
        arrow.className = 'layer-connector';
        arrow.textContent = '↓';
        stack.appendChild(arrow);
      }

      drawU8ToCanvas(sec.querySelector(`#enc-main-${sp.id}`), chObj, view === 'raw' ? 'div' : 'heat');
      const grid = sec.querySelector(`#enc-grid-${sp.id}`);
      for (let ch = 0; ch < lay.num_stored; ch++) {
        const tile = document.createElement('div');
        tile.className = 'ch-tile' + (ch === selCh ? ' active' : '');
        const cv = document.createElement('canvas');
        cv.style.width = '100%';
        cv.style.aspectRatio = '1/1';
        cv.style.imageRendering = 'pixelated';
        cv.style.display = 'block';
        drawU8ToCanvas(cv, lay.channels[ch], view === 'raw' ? 'div' : 'heat');
        tile.appendChild(cv);
        const lb = document.createElement('span');
        lb.textContent = `c${ch}`;
        tile.appendChild(lb);
        tile.addEventListener('click', () => {
          state.encCh[sp.id] = ch;
          renderEncoder();
        });
        grid.appendChild(tile);
      }
    });
  }

  function renderVec() {
    const fv = state.snap.feature_vector;
    const start = state.vecPage * 128;
    const end = Math.min(fv.dim, start + 128);
    const slice = fv.values.slice(start, end);
    $('vecPageLabel').textContent = `dims ${start}–${end - 1}`;

    $('vecBody').innerHTML = `
      <div class="stat-strip" style="margin-top:0;">
        <span>dim: <strong>${fv.dim}</strong></span>
        <span>min: <strong>${fv.stats.min}</strong></span>
        <span>max: <strong>${fv.stats.max}</strong></span>
        <span>mean: <strong>${fv.stats.mean}</strong></span>
        <span>std: <strong>${fv.stats.std}</strong></span>
        <span>选中维度: <strong id="vecSelInfo">d[${state.vecSel}] = ${fv.values[state.vecSel]}</strong></span>
      </div>
      <canvas id="vecStrip" style="width:100%;height:34px;border:1px solid var(--border);border-radius:4px;cursor:crosshair;image-rendering:pixelated;"></canvas>
      <div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(74px,1fr));gap:4px;margin-top:10px;max-height:170px;overflow:auto;">
        ${slice.map((v, i) => {
          const d = start + i;
          return `<div class="mono" data-vdim="${d}" style="font-size:10.5px;padding:3px 5px;border:1px solid ${d === state.vecSel ? 'var(--blue)' : 'var(--border)'};background:${d === state.vecSel ? 'var(--blue-soft)' : '#fff'};border-radius:4px;cursor:pointer;">d${d}: ${v.toFixed(2)}</div>`;
        }).join('')}
      </div>
    `;
    const cv = $('vecStrip');
    drawVecStrip(cv, slice, false);
    cv.addEventListener('click', (e) => {
      const rect = cv.getBoundingClientRect();
      const idx = Math.min(slice.length - 1, Math.max(0, Math.floor(((e.clientX - rect.left) / rect.width) * slice.length)));
      state.vecSel = start + idx;
      renderVec();
    });
    $('vecBody').querySelectorAll('[data-vdim]').forEach((el) => {
      el.addEventListener('click', () => {
        state.vecSel = Number(el.dataset.vdim);
        renderVec();
      });
    });
  }

  function renderProbsHtml(top10) {
    return top10.slice(0, state.topK).map((r) => `
      <div class="prob-row" style="grid-template-columns:92px 1fr 70px;font-size:12px;margin:4px 0;">
        <span class="mono" title="logit: ${r.logit}">${r.rank}. ${r.word}</span>
        <div class="prob-bar" style="height:10px;"><div class="prob-fill ${r.rank === 1 ? 'teal' : 'muted'}" style="width:${(r.prob * 100).toFixed(1)}%;"></div></div>
        <span class="mono" style="text-align:right;">${(r.prob * 100).toFixed(2)}%</span>
      </div>
    `).join('');
  }

  function renderSteps() {
    const rnnSteps = state.snap.rnn.steps;
    const lstmSteps = state.snap.lstm.steps;
    const maxLen = Math.max(rnnSteps.length, lstmSteps.length);
    if (state.step >= maxLen) state.step = maxLen - 1;
    if (state.step < 0) state.step = 0;

    $('rnnTape').innerHTML = rnnSteps.map((st, idx) =>
      `<button class="btn small ${idx === state.step ? 'primary' : ''}" data-step="${idx}" style="margin:2px;">${st.t}:${st.pred_tok}</button>`
    ).join('');
    $('lstmTape').innerHTML = lstmSteps.map((st, idx) =>
      `<button class="btn small ${idx === state.step ? 'primary' : ''}" data-step="${idx}" style="margin:2px;">${st.t}:${st.pred_tok}</button>`
    ).join('');

    $('rnnCaptionLine').textContent = 'Caption: ' + state.snap.rnn.caption;
    $('lstmCaptionLine').textContent = 'Caption: ' + state.snap.lstm.caption;

    // RNN Detail
    const rs = rnnSteps[Math.min(state.step, rnnSteps.length - 1)];
    $('rnnStepBadge').textContent = `t = ${rs.t}`;
    $('rnnStepBody').innerHTML = `
      <div style="font-size:12.5px;margin-bottom:8px;">
        Input: <span class="badge">${rs.input_tok}</span> → Predicted: <span class="badge ok">${rs.pred_tok}</span>
      </div>
      <div class="mono" style="font-size:11px;color:var(--muted);margin-bottom:3px;">h_prev (first 64/512 dims)</div>
      <canvas id="rnnHPrev" style="width:100%;height:18px;border:1px solid var(--border);margin-bottom:6px;image-rendering:pixelated;"></canvas>
      <div class="mono" style="font-size:11px;color:var(--muted);margin-bottom:3px;">h_curr (min ${rs.h_stats.min} / max ${rs.h_stats.max} / std ${rs.h_stats.std})</div>
      <canvas id="rnnHCurr" style="width:100%;height:18px;border:1px solid var(--border);margin-bottom:10px;image-rendering:pixelated;"></canvas>
      <div style="font-size:12px;font-weight:700;margin-bottom:4px;">Top-${state.topK} Softmax Probabilities</div>
      ${renderProbsHtml(rs.top10)}
    `;
    drawVecStrip($('rnnHPrev'), rs.h_prev_64, false);
    drawVecStrip($('rnnHCurr'), rs.h_curr_64, false);

    // LSTM Detail
    const ls = lstmSteps[Math.min(state.step, lstmSteps.length - 1)];
    $('lstmStepBadge').textContent = `t = ${ls.t}`;
    const gates = [
      { id: 'lg-f', name: 'Forget Gate f_t (σ)', vals: ls.f_64, st: ls.f_stats, sig: true },
      { id: 'lg-i', name: 'Input Gate i_t (σ)', vals: ls.i_64, st: ls.i_stats, sig: true },
      { id: 'lg-g', name: 'Candidate g_t (tanh)', vals: ls.g_64, st: ls.g_stats, sig: false },
      { id: 'lg-o', name: 'Output Gate o_t (σ)', vals: ls.o_64, st: ls.o_stats, sig: true },
      { id: 'lg-c', name: 'Cell State c_t', vals: ls.c_64, st: ls.c_stats, sig: false },
      { id: 'lg-h', name: 'Hidden State h_t', vals: ls.h_64, st: ls.h_stats, sig: false },
    ];
    $('lstmStepBody').innerHTML = `
      <div style="font-size:12.5px;margin-bottom:8px;">
        Input: <span class="badge">${ls.input_tok}</span> → Predicted: <span class="badge ok">${ls.pred_tok}</span>
      </div>
      ${gates.map((g) => `
        <div class="mono" style="font-size:10.5px;color:var(--muted);margin-bottom:2px;">${g.name} · mean=${g.st.mean} std=${g.st.std}</div>
        <canvas id="${g.id}" style="width:100%;height:14px;border:1px solid var(--border);margin-bottom:5px;image-rendering:pixelated;"></canvas>
      `).join('')}
      <div style="font-size:12px;font-weight:700;margin:8px 0 4px;">Top-${state.topK} Softmax Probabilities</div>
      ${renderProbsHtml(ls.top10)}
    `;
    gates.forEach((g) => drawVecStrip($(g.id), g.vals, g.sig));

    // Ground truth
    $('gtRefsBox').innerHTML = `
      <div style="border:1px solid var(--border);border-radius:6px;padding:10px 12px;background:var(--surface-subtle);">
        <div style="font-size:12px;font-weight:700;margin-bottom:4px;">Ground Truth References (${state.snap.ground_truth.length} 条英文标注)</div>
        <ol style="margin:0;padding-left:18px;font-size:12.5px;color:var(--muted);">
          ${state.snap.ground_truth.map((r) => `<li>${r}</li>`).join('')}
        </ol>
      </div>
    `;
  }

  function renderEval() {
    const ev = state.meta.evaluation;
    const rb = ev.rnn.overall_bleu || {};
    const lb = ev.lstm.overall_bleu || {};
    const fmt = (v) => (v == null ? 'N/A' : Number(v).toFixed(2) + '%');
    $('evalBody').innerHTML = `
      <table class="meta-table">
        <thead><tr><th>Model</th><th>Params</th><th>BLEU-1</th><th>BLEU-2</th><th>BLEU-3</th><th>BLEU-4</th><th>METEOR</th><th>CIDEr</th><th>SPICE</th></tr></thead>
        <tbody>
          <tr>
            <td><strong>Vanilla tanh RNN</strong></td>
            <td class="mono">${ev.rnn.param_count.toLocaleString()}</td>
            <td class="mono">${fmt(rb['BLEU-1'])}</td>
            <td class="mono">${fmt(rb['BLEU-2'])}</td>
            <td class="mono">${fmt(rb['BLEU-3'])}</td>
            <td class="mono">${fmt(rb['BLEU-4'])}</td>
            <td class="mono" style="color:var(--subtle);">N/A</td>
            <td class="mono" style="color:var(--subtle);">N/A</td>
            <td class="mono" style="color:var(--subtle);">N/A</td>
          </tr>
          <tr>
            <td><strong>LSTM Decoder</strong></td>
            <td class="mono">${ev.lstm.param_count.toLocaleString()}</td>
            <td class="mono">${fmt(lb['BLEU-1'])}</td>
            <td class="mono">${fmt(lb['BLEU-2'])}</td>
            <td class="mono">${fmt(lb['BLEU-3'])}</td>
            <td class="mono">${fmt(lb['BLEU-4'])}</td>
            <td class="mono" style="color:var(--subtle);">N/A</td>
            <td class="mono" style="color:var(--subtle);">N/A</td>
            <td class="mono" style="color:var(--subtle);">N/A</td>
          </tr>
        </tbody>
      </table>
      <p style="margin:8px 0 0;font-size:12px;color:var(--muted);">注：<code>evaluation_results.json</code>（5,000 张验证集）仅包含真实计算得到的 BLEU-1~4，未计算的 METEOR / CIDEr / SPICE 严格标注为 N/A。</p>
    `;
  }

  function stopPlay() {
    if (state.timer) {
      clearInterval(state.timer);
      state.timer = null;
      $('btnPlay').textContent = '▶ Play';
    }
  }

  async function loadSnapshot(stem) {
    stopPlay();
    setStatus(`正在加载 ${stem}.jpg 真实 PyTorch Forward-Hook 快照…`);
    try {
      if (!state.snapCache[stem]) {
        const res = await fetch(`../models/lab/exp2_snapshots/${stem}.json`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        state.snapCache[stem] = await res.json();
      }
      state.snap = state.snapCache[stem];
      state.step = 0;
      state.vecPage = 0;
      state.vecSel = 0;
      renderPrep();
      renderEncoder();
      renderVec();
      renderSteps();
      setStatus(`已加载 ${state.snap.file_name}（RNN ${state.snap.rnn.steps.length} 步 · LSTM ${state.snap.lstm.steps.length} 步）`, 'ok');
    } catch (err) {
      console.error(err);
      setStatus(`加载快照失败：${err.message}`, 'err');
    }
  }

  function bindEvents() {
    $('sampleSelect').addEventListener('change', (e) => loadSnapshot(e.target.value));
    $('btnLoad').addEventListener('click', () => loadSnapshot($('sampleSelect').value));

    $('vecPrev').addEventListener('click', () => {
      state.vecPage = Math.max(0, state.vecPage - 1);
      renderVec();
    });
    $('vecNext').addEventListener('click', () => {
      state.vecPage = Math.min(15, state.vecPage + 1);
      renderVec();
    });

    $('btnPlay').addEventListener('click', () => {
      if (state.timer) { stopPlay(); return; }
      $('btnPlay').textContent = '⏸ Pause';
      state.timer = setInterval(() => {
        const maxLen = Math.max(state.snap.rnn.steps.length, state.snap.lstm.steps.length);
        state.step = (state.step + 1) % maxLen;
        renderSteps();
      }, 950);
    });
    $('btnPrevStep').addEventListener('click', () => { stopPlay(); state.step = Math.max(0, state.step - 1); renderSteps(); });
    $('btnNextStep').addEventListener('click', () => {
      stopPlay();
      const maxLen = Math.max(state.snap.rnn.steps.length, state.snap.lstm.steps.length);
      state.step = Math.min(maxLen - 1, state.step + 1);
      renderSteps();
    });
    $('btnResetStep').addEventListener('click', () => { stopPlay(); state.step = 0; renderSteps(); });

    $('topkSwitch').addEventListener('click', (e) => {
      const btn = e.target.closest('button[data-k]');
      if (!btn) return;
      state.topK = Number(btn.dataset.k);
      document.querySelectorAll('#topkSwitch .seg-btn').forEach((b) => b.classList.toggle('active', b === btn));
      renderSteps();
    });

    document.body.addEventListener('click', (e) => {
      const stepBtn = e.target.closest('button[data-step]');
      if (stepBtn) {
        stopPlay();
        state.step = Number(stepBtn.dataset.step);
        renderSteps();
        return;
      }
      const evBtn = e.target.closest('button[data-enc-view]');
      if (evBtn) {
        state.encView[evBtn.dataset.id] = evBtn.dataset.encView;
        renderEncoder();
        return;
      }
      const mathBtn = e.target.closest('button[data-toggle-math]');
      if (mathBtn) {
        const el = $(mathBtn.dataset.toggleMath);
        if (el) el.classList.toggle('open');
      }
    });
  }

  async function init() {
    try {
      const res = await fetch('../models/lab/exp2_meta.json');
      if (!res.ok) throw new Error('无法读取 exp2_meta.json');
      state.meta = await res.json();
      $('sampleSelect').innerHTML = state.meta.samples
        .map((s) => `<option value="${s.stem}">${s.file_name} · ${s.category} (${s.difficulty})</option>`)
        .join('');
      bindEvents();
      renderEval();
      await loadSnapshot(state.meta.samples[0].stem);
    } catch (err) {
      console.error(err);
      setStatus(`初始化失败：${err.message}`, 'err');
    }
  }

  init();
})();
