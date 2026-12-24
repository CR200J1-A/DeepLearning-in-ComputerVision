(function () {
  const $ = (s) => document.querySelector(s);
  const $$ = (s) => Array.from(document.querySelectorAll(s));

  let meta = null;
  let sid = null;
  let lastInfer = null;
  let encMode = {};
  let encCh = {};
  let vecOffset = 0;
  let curT = 0;
  let maxT = 1;
  let topK = 5;
  let timer = null;

  const setStatus = (msg, cls = "") => {
    const el = $("#statusLine");
    el.textContent = msg;
    el.className = "status-line " + cls;
  };

  document.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-toggle-math]");
    if (btn) {
      const target = document.getElementById(btn.dataset.toggleMath);
      if (target) target.classList.toggle("open");
    }
  });

  async function init() {
    const r = await fetch("/api/exp2/meta");
    meta = await r.json();
    const sel = $("#sampleSelect");
    sel.innerHTML = meta.samples.map((s) => `<option value="${s.file_name}">${s.file_name} (${s.split} · ${s.category} · ${s.difficulty})</option>`).join("");
    renderEval();
    setStatus(`已连接 PyTorch 后端（设备：${meta.device}，词表：${meta.vocab_size}）。正在加载默认图像…`);
    await runSampleInfer(sel.value);
  }

  async function runSampleInfer(fileName) {
    const fd = new FormData();
    fd.append("sample_name", fileName);
    await doInfer(fd);
  }

  async function doInfer(fd) {
    stopPlay();
    $("#btnRun").disabled = true;
    try {
      setStatus("正在执行 ResNet50 Forward Hooks + Vanilla RNN & LSTM 真实逐时间步推理…");
      const r = await fetch("/api/exp2/infer", { method: "POST", body: fd });
      if (!r.ok) throw new Error(await r.text());
      lastInfer = await r.json();
      sid = lastInfer.session_id;
      encCh = {};
      vecOffset = 0;
      curT = 0;
      maxT = Math.max(lastInfer.rnn_tokens.length, lastInfer.lstm_tokens.length, 1);
      renderPrep();
      await renderEncoderLayers();
      await renderFeatureVector();
      renderTapes();
      await renderStep();
      renderGtRefs();
      setStatus(`推理完成（session: ${sid}，ResNet50 编码耗时 ${lastInfer.enc_ms} ms）。`, "ok");
    } catch (err) {
      console.error(err);
      setStatus("推理失败：" + err.message, "err");
    } finally {
      $("#btnRun").disabled = false;
    }
  }

  function renderPrep() {
    const p = lastInfer.preprocessing;
    $("#prepBody").innerHTML = `
      <div class="prep-strip">
        <div class="prep-box"><img src="${p.orig_img}" alt="orig"><strong>Original Image</strong><small>${p.orig_size} · RGB</small></div>
        <div class="prep-box active"><img src="${p.resized_img}" alt="resized"><strong>Resized 224×224</strong><small>Tensor [${p.tensor_shape.join("×")}]</small></div>
      </div>
      <div class="stat-strip" style="flex-direction:column;gap:6px;">
        <span>Original Size: <strong>${p.orig_size}</strong></span>
        <span>Resized Size: <strong>${p.resized_size}</strong> (${p.channels} channels)</span>
        <span>Global Feature Vector: <strong>[1, 2048]</strong></span>
        <span>Feature Stats: min=<strong>${lastInfer.feature_stats.min}</strong>, max=<strong>${lastInfer.feature_stats.max}</strong>, mean=<strong>${lastInfer.feature_stats.mean}</strong>, std=<strong>${lastInfer.feature_stats.std}</strong></span>
      </div>
    `;
  }

  async function renderEncoderLayers() {
    const stack = $("#encoderStack");
    stack.innerHTML = "";
    for (let i = 0; i < meta.encoder_layers.length; i++) {
      const sp = meta.encoder_layers[i];
      const sec = document.createElement("section");
      sec.className = "layer-section";
      sec.innerHTML = `
        <div class="layer-head">
          <div class="layer-title-group">
            <span class="layer-idx">02.${i + 1}</span>
            <span class="layer-name">${sp.name}</span>
            <span class="layer-shape mono" id="eshape-${sp.id}">${sp.kernel} · s=${sp.stride} · p=${sp.padding}</span>
          </div>
          <div class="layer-actions">
            ${sp.id === "conv1" ? `
              <div class="seg-group" id="emode-${sp.id}">
                <button class="seg-btn ${(encMode[sp.id] || "activated") === "activated" ? "active" : ""}" data-l="${sp.id}" data-m="activated">Activated</button>
                <button class="seg-btn ${encMode[sp.id] === "raw" ? "active" : ""}" data-l="${sp.id}" data-m="raw">Raw</button>
              </div>
            ` : ""}
            <button class="btn small" data-toggle-math="emath-${sp.id}">Math</button>
          </div>
        </div>
        <div class="layer-body">
          <div id="ebody-${sp.id}" style="color:var(--muted);font-size:13px;">正在读取 ResNet50 Hook 特征图…</div>
          <div id="emath-${sp.id}" class="math-drawer">${sp.math}</div>
        </div>
      `;
      stack.appendChild(sec);
      const conn = document.createElement("div");
      conn.className = "layer-connector";
      conn.textContent = "↓";
      stack.appendChild(conn);

      sec.querySelectorAll("[data-m]").forEach((b) => {
        b.addEventListener("click", () => {
          encMode[sp.id] = b.dataset.m;
          sec.querySelectorAll("[data-m]").forEach((x) => x.classList.toggle("active", x === b));
          fetchEncoderLayer(sp.id);
        });
      });
      await fetchEncoderLayer(sp.id);
    }
  }

  async function fetchEncoderLayer(layerId) {
    const mode = encMode[layerId] || "activated";
    const ch = encCh[layerId] || 0;
    const r = await fetch(`/api/exp2/encoder_layer?sid=${sid}&layer=${layerId}&mode=${mode}&ch=${ch}&top_k=14`);
    if (!r.ok) return;
    const d = await r.json();
    $(`#eshape-${layerId}`).textContent = `Shape: [${d.shape.join("×")}] · mode=${d.mode_used}`;
    const body = $(`#ebody-${layerId}`);
    body.innerHTML = `
      <div class="stat-strip">
        <span>Min: <strong>${d.stats.min}</strong></span>
        <span>Max: <strong>${d.stats.max}</strong></span>
        <span>Mean: <strong>${d.stats.mean}</strong></span>
        <span>Std: <strong>${d.stats.std}</strong></span>
        <span>Channel: <strong>#${d.selected_ch}</strong></span>
      </div>
      <div class="fmap-layout">
        <div class="fmap-main">
          <img src="${d.selected_img}" alt="ch ${d.selected_ch}">
          <div class="mono" style="font-size:11px;color:var(--muted);">Ch #${d.selected_ch} · ${d.shape[2]}×${d.shape[3]}</div>
        </div>
        <div class="fmap-grid">
          ${d.thumbs.map((t) => `
            <button type="button" class="ch-tile ${t.ch === d.selected_ch ? "active" : ""}" data-ch="${t.ch}">
              <img src="${t.img}" alt="ch ${t.ch}">#${t.ch}
            </button>
          `).join("")}
        </div>
      </div>
    `;
    body.querySelectorAll("[data-ch]").forEach((btn) => {
      btn.addEventListener("click", () => {
        encCh[layerId] = Number(btn.dataset.ch);
        fetchEncoderLayer(layerId);
      });
    });
  }

  async function renderFeatureVector() {
    const r = await fetch(`/api/exp2/feature_vector?sid=${sid}&offset=${vecOffset}&limit=128`);
    const d = await r.json();
    $("#vecPageLabel").textContent = `dims ${d.offset}–${d.offset + d.values.length - 1}`;
    const maxAbs = Math.max(0.001, ...d.values.map(Math.abs));
    const colorOf = (v) => {
      const t = Math.max(-1, Math.min(1, v / maxAbs));
      if (t >= 0) return `rgb(255,${Math.round(255 - t * 190)},${Math.round(255 - t * 190)})`;
      const u = -t;
      return `rgb(${Math.round(255 - u * 190)},${Math.round(255 - u * 120)},255)`;
    };
    $("#vecBody").innerHTML = `
      <div class="stat-strip">
        <span>Total: <strong>${d.total_dims}</strong></span>
        <span>Min: <strong>${d.stats.min}</strong></span>
        <span>Max: <strong>${d.stats.max}</strong></span>
        <span>Mean: <strong>${d.stats.mean}</strong></span>
        <span>Std: <strong>${d.stats.std}</strong></span>
        <span id="vecClicked">点击下方色条查看具体维度数值</span>
      </div>
      <div class="vec-strip">
        ${d.values.map((v, i) => `<div class="vec-cell" style="background:${colorOf(v)}" data-dim="${d.offset + i}" data-val="${v}" title="dim ${d.offset + i}: ${v}"></div>`).join("")}
      </div>
      <div style="font-size:11.5px;color:var(--subtle);margin-top:6px;">说明：此处为全局图像特征向量（Global AvgPool 输出，非空间 Attention Map）。</div>
    `;
    $$("#vecBody .vec-cell").forEach((el) => {
      el.addEventListener("click", () => {
        $("#vecClicked").innerHTML = `Selected dim <strong>#${el.dataset.dim}</strong> = <strong>${el.dataset.val}</strong>`;
      });
    });
  }

  function renderTapes() {
    const mk = (list, elId, capId) => {
      $(elId).innerHTML = list.map((tok, i) => `
        <button type="button" class="t-step ${i === curT ? "active" : (i < curT ? "done" : "")}" data-t="${i}">
          <small>t=${i}</small><strong>${tok.out}</strong>
        </button>
      `).join("");
      $(capId).textContent = "Generated: " + list.map((x) => x.out).filter((w) => w !== "<END>").join(" ");
      $$(elId + " .t-step").forEach((b) => {
        b.addEventListener("click", () => {
          stopPlay();
          curT = Number(b.dataset.t);
          renderTapes();
          renderStep();
        });
      });
    };
    mk(lastInfer.rnn_tokens, "#rnnTape", "#rnnCaptionLine");
    mk(lastInfer.lstm_tokens, "#lstmTape", "#lstmCaptionLine");
  }

  function probBars(cands) {
    return cands.map((c, idx) => `
      <div class="prob-row" style="grid-template-columns:100px 1fr 70px;font-size:12.5px;">
        <span class="mono"><strong>${idx + 1}. ${c.word}</strong></span>
        <div class="prob-bar"><div class="prob-fill ${idx === 0 ? "teal" : "muted"}" style="width:${(c.prob * 100).toFixed(1)}%"></div></div>
        <span class="mono">${(c.prob * 100).toFixed(2)}%</span>
      </div>
    `).join("");
  }

  async function renderStep() {
    if (!sid) return;
    const [rRes, lRes] = await Promise.all([
      fetch(`/api/exp2/decoder_step?sid=${sid}&model=rnn&t=${curT}&topk=${topK}`),
      fetch(`/api/exp2/decoder_step?sid=${sid}&model=lstm&t=${curT}&topk=${topK}`),
    ]);
    const rnn = await rRes.json();
    const lstm = await lRes.json();

    $("#rnnStepBadge").textContent = `t = ${rnn.t} / ${rnn.total_steps - 1}`;
    $("#lstmStepBadge").textContent = `t = ${lstm.t} / ${lstm.total_steps - 1}`;

    $("#rnnStepBody").innerHTML = `
      <div class="stat-strip">
        <span>Input: <strong>${rnn.input_tok}</strong></span>
        <span>Pred: <strong>${rnn.pred_tok}</strong></span>
        <span>h_t mean/std: <strong>${rnn.h_curr_stats.mean} / ${rnn.h_curr_stats.std}</strong></span>
      </div>
      <div class="gate-panel" style="margin-bottom:8px;">
        <h4>Previous Hidden State h_{t-1} (前 128 维)</h4>
        <img src="${rnn.h_prev_strip}" alt="h_prev">
      </div>
      <div class="gate-panel" style="margin-bottom:10px;">
        <h4>Current Hidden State h_t (前 128 维)</h4>
        <img src="${rnn.h_curr_strip}" alt="h_curr">
      </div>
      <div style="font-size:12px;font-weight:700;margin-bottom:4px;">Top-${topK} Softmax Probabilities</div>
      ${probBars(rnn.candidates)}
    `;

    const g = lstm.gates;
    $("#lstmStepBody").innerHTML = `
      <div class="stat-strip">
        <span>Input: <strong>${lstm.input_tok}</strong></span>
        <span>Pred: <strong>${lstm.pred_tok}</strong></span>
        <span>c_t range: <strong>[${g.c_curr.stats.min}, ${g.c_curr.stats.max}]</strong></span>
      </div>
      <div class="gate-row" style="margin-bottom:8px;">
        <div class="gate-panel"><h4>Forget Gate f_t (σ)</h4><img src="${g.f.strip}" alt="f"><small class="mono">mean=${g.f.stats.mean}</small></div>
        <div class="gate-panel"><h4>Input Gate i_t (σ)</h4><img src="${g.i.strip}" alt="i"><small class="mono">mean=${g.i.stats.mean}</small></div>
        <div class="gate-panel"><h4>Output Gate o_t (σ)</h4><img src="${g.o.strip}" alt="o"><small class="mono">mean=${g.o.stats.mean}</small></div>
      </div>
      <div class="gate-row" style="margin-bottom:10px;">
        <div class="gate-panel"><h4>Candidate g_t (tanh)</h4><img src="${g.g.strip}" alt="g"><small class="mono">mean=${g.g.stats.mean}</small></div>
        <div class="gate-panel"><h4>Cell State c_t</h4><img src="${g.c_curr.strip}" alt="c_curr"><small class="mono">std=${g.c_curr.stats.std}</small></div>
        <div class="gate-panel"><h4>Hidden State h_t</h4><img src="${lstm.h_curr_strip}" alt="h_curr"><small class="mono">std=${lstm.h_curr_stats.std}</small></div>
      </div>
      <div style="font-size:12px;font-weight:700;margin-bottom:4px;">Top-${topK} Softmax Probabilities</div>
      ${probBars(lstm.candidates)}
    `;
  }

  function renderGtRefs() {
    const box = $("#gtRefsBox");
    if (!lastInfer.gt_refs || !lastInfer.gt_refs.length) {
      box.innerHTML = "";
      return;
    }
    box.innerHTML = `
      <div style="border-top:1px solid var(--border);padding-top:12px;">
        <div style="font-size:13px;font-weight:700;margin-bottom:4px;">Ground Truth Reference Captions (5)</div>
        <ol style="margin:0;padding-left:20px;color:var(--muted);font-size:13px;">
          ${lastInfer.gt_refs.map((x) => `<li>${x}</li>`).join("")}
        </ol>
      </div>
    `;
  }

  function renderEval() {
    const r = meta.evaluation.rnn;
    const l = meta.evaluation.lstm;
    $("#evalBody").innerHTML = `
      <table class="meta-table">
        <thead><tr><th>Metric</th><th>Vanilla tanh RNN</th><th>LSTM</th><th>Note</th></tr></thead>
        <tbody>
          <tr><td>BLEU-1</td><td class="mono">${r.overall_bleu["BLEU-1"].toFixed(2)}%</td><td class="mono"><strong>${l.overall_bleu["BLEU-1"].toFixed(2)}%</strong></td><td>5,000 test images</td></tr>
          <tr><td>BLEU-2</td><td class="mono">${r.overall_bleu["BLEU-2"].toFixed(2)}%</td><td class="mono"><strong>${l.overall_bleu["BLEU-2"].toFixed(2)}%</strong></td><td>5,000 test images</td></tr>
          <tr><td>BLEU-3</td><td class="mono">${r.overall_bleu["BLEU-3"].toFixed(2)}%</td><td class="mono"><strong>${l.overall_bleu["BLEU-3"].toFixed(2)}%</strong></td><td>5,000 test images</td></tr>
          <tr><td>BLEU-4</td><td class="mono">${r.overall_bleu["BLEU-4"].toFixed(2)}%</td><td class="mono"><strong>${l.overall_bleu["BLEU-4"].toFixed(2)}%</strong></td><td>5,000 test images</td></tr>
          <tr><td>Best Val Loss</td><td class="mono">${r.best_val_loss}</td><td class="mono"><strong>${l.best_val_loss}</strong></td><td>Epoch 3</td></tr>
          <tr><td>METEOR / CIDEr / SPICE</td><td class="mono">N/A</td><td class="mono">N/A</td><td>当前项目尚未计算，未编造数值</td></tr>
        </tbody>
      </table>
    `;
  }

  function stopPlay() {
    if (timer) { clearInterval(timer); timer = null; }
    $("#btnPlay").textContent = "▶ Play";
  }
  function startPlay() {
    if (timer) { stopPlay(); return; }
    if (curT >= maxT - 1) curT = 0;
    $("#btnPlay").textContent = "⏸ Pause";
    timer = setInterval(() => {
      if (curT < maxT - 1) {
        curT++;
        renderTapes();
        renderStep();
      } else {
        stopPlay();
      }
    }, 650);
  }

  $("#btnPlay").addEventListener("click", startPlay);
  $("#btnPrevStep").addEventListener("click", () => { stopPlay(); curT = Math.max(0, curT - 1); renderTapes(); renderStep(); });
  $("#btnNextStep").addEventListener("click", () => { stopPlay(); curT = Math.min(maxT - 1, curT + 1); renderTapes(); renderStep(); });
  $("#btnResetStep").addEventListener("click", () => { stopPlay(); curT = 0; renderTapes(); renderStep(); });
  $("#vecPrev").addEventListener("click", () => { vecOffset = Math.max(0, vecOffset - 128); renderFeatureVector(); });
  $("#vecNext").addEventListener("click", () => { vecOffset = Math.min(1920, vecOffset + 128); renderFeatureVector(); });
  $$("#topkSwitch .seg-btn").forEach((b) => {
    b.addEventListener("click", () => {
      topK = Number(b.dataset.k);
      $$("#topkSwitch .seg-btn").forEach((x) => x.classList.toggle("active", x === b));
      renderStep();
    });
  });
  $("#btnRun").addEventListener("click", () => runSampleInfer($("#sampleSelect").value));
  $("#sampleSelect").addEventListener("change", () => runSampleInfer($("#sampleSelect").value));
  $("#fileInput").addEventListener("change", async (e) => {
    const f = e.target.files?.[0];
    if (!f) return;
    const fd = new FormData();
    fd.append("file", f);
    await doInfer(fd);
  });
  $("#btnReset").addEventListener("click", () => { $("#fileInput").value = ""; runSampleInfer($("#sampleSelect").value); });

  init().catch((err) => setStatus("初始化失败：" + err.message, "err"));
})();
