(function () {
  const $ = (s) => document.querySelector(s);
  const $$ = (s) => Array.from(document.querySelectorAll(s));

  let meta = null;
  let sid = null;
  let activeModel = "basic";
  let lastInfer = null;
  let topK = 5;
  let layerMode = {}; // layerId -> "activated" | "raw"
  let layerCh = {};   // layerId -> ch index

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
    const r = await fetch("/api/exp1/meta");
    meta = await r.json();
    const sel = $("#sampleSelect");
    sel.innerHTML = meta.samples.map((s) => `<option value="${s.id}">测试样本：${s.label} (${s.split})</option>`).join("");
    setStatus(`已连接 PyTorch 后端（设备：${meta.device}，类别数：${meta.num_classes}，输入：1×64×64）。正在运行默认样本…`);
    loadGradVerify();
    await runSampleInfer(sel.value);
  }

  async function runSampleInfer(sampleId) {
    const fd = new FormData();
    fd.append("sample_id", sampleId);
    await doInfer(fd);
  }

  async function doInfer(formData) {
    $("#btnRun").disabled = true;
    try {
      setStatus("正在执行真实三模型前向传播并挂载 Forward Hooks 缓存中间层输出…");
      const r = await fetch("/api/exp1/infer", { method: "POST", body: formData });
      if (!r.ok) throw new Error(await r.text());
      lastInfer = await r.json();
      sid = lastInfer.session_id;
      layerCh = {};
      renderPreprocessing();
      $("#gtPill").textContent = lastInfer.gt_label ? `Ground Truth: ${lastInfer.gt_label}` : "Ground Truth: Uploaded";
      renderOutput();
      renderCompare();
      await renderLayers();
      await renderSpecialBlock();
      setStatus(`推理完成（session: ${sid}）。可点击任意网络层切换 Channel、Raw/Activated 或查看 Math 公式。`, "ok");
    } catch (err) {
      console.error(err);
      setStatus("推理失败：" + err.message, "err");
    } finally {
      $("#btnRun").disabled = false;
    }
  }

  function renderPreprocessing() {
    $("#prepStrip").innerHTML = lastInfer.preprocessing.map((p, i) => `
      <div class="prep-box ${i === 3 ? "active" : ""}">
        <img src="${p.img}" alt="${p.stage}">
        <div><strong>${p.stage}</strong></div>
        <small>${p.shape} · ${p.range}</small>
      </div>
    `).join("");
  }

  async function renderLayers() {
    const stack = $("#layerStack");
    stack.innerHTML = "";
    const specs = meta.layers[activeModel] || [];
    for (let i = 0; i < specs.length; i++) {
      const sp = specs[i];
      if (i > 0) {
        const conn = document.createElement("div");
        conn.className = "layer-connector";
        conn.textContent = "↓";
        stack.appendChild(conn);
      }
      const sec = document.createElement("section");
      sec.className = "layer-section";
      sec.id = `layer-${sp.id}`;
      sec.innerHTML = `
        <div class="layer-head">
          <div class="layer-title-group">
            <span class="layer-idx">L${i + 1}</span>
            <span class="layer-name">${sp.name}</span>
            <span class="layer-shape mono" id="shape-${sp.id}">Kernel: ${sp.kernel} · s=${sp.stride} · p=${sp.padding}</span>
          </div>
          <div class="layer-actions">
            <div class="seg-group" id="mode-${sp.id}">
              <button class="seg-btn ${(layerMode[sp.id] || "activated") === "activated" ? "active" : ""}" data-l="${sp.id}" data-m="activated">Activated</button>
              <button class="seg-btn ${layerMode[sp.id] === "raw" ? "active" : ""}" data-l="${sp.id}" data-m="raw">Raw</button>
            </div>
            <button class="btn small" data-toggle-math="math-${sp.id}">Math</button>
          </div>
        </div>
        <div class="layer-body">
          <div id="body-${sp.id}" style="color:var(--muted);font-size:13px;">正在从 PyTorch Hook 读取特征图…</div>
          <div id="math-${sp.id}" class="math-drawer">${sp.math}</div>
        </div>
      `;
      stack.appendChild(sec);
      sec.querySelectorAll("[data-m]").forEach((b) => {
        b.addEventListener("click", () => {
          layerMode[sp.id] = b.dataset.m;
          sec.querySelectorAll("[data-m]").forEach((x) => x.classList.toggle("active", x === b));
          fetchLayerData(sp.id);
        });
      });
      await fetchLayerData(sp.id);
    }
  }

  async function fetchLayerData(layerId) {
    if (!sid) return;
    const mode = layerMode[layerId] || "activated";
    const ch = layerCh[layerId] || 0;
    const r = await fetch(`/api/exp1/layer?sid=${sid}&model=${activeModel}&layer=${layerId}&mode=${mode}&ch=${ch}&top_k=14`);
    if (!r.ok) return;
    const d = await r.json();
    $(`#shape-${layerId}`).textContent = `Shape: [${d.shape.join("×")}] · mode=${d.mode_used}`;
    const body = $(`#body-${layerId}`);
    if (!d.has_raw) {
      const rawBtn = $(`#mode-${layerId} [data-m="raw"]`);
      if (rawBtn) rawBtn.disabled = true;
    }
    body.innerHTML = `
      <div class="stat-strip">
        <span>Min: <strong>${d.stats.min}</strong></span>
        <span>Max: <strong>${d.stats.max}</strong></span>
        <span>Mean: <strong>${d.stats.mean}</strong></span>
        <span>Std: <strong>${d.stats.std}</strong></span>
        <span>Selected Ch: <strong>#${d.selected_ch}</strong> (min=${d.selected_stats.min}, max=${d.selected_stats.max})</span>
      </div>
      <div class="fmap-layout">
        <div class="fmap-main">
          <img src="${d.selected_img}" alt="Ch ${d.selected_ch}">
          <div class="mono" style="font-size:11.5px;color:var(--muted);">Channel #${d.selected_ch} · ${d.shape[2]}×${d.shape[3]} (${d.mode_used})</div>
        </div>
        <div>
          <div style="font-size:12px;color:var(--muted);margin-bottom:6px;">Top-14 高响应通道（点击切换主视图）：</div>
          <div class="fmap-grid">
            ${d.thumbs.map((t) => `
              <button type="button" class="ch-tile ${t.ch === d.selected_ch ? "active" : ""}" data-pick-layer="${layerId}" data-pick-ch="${t.ch}">
                <img src="${t.img}" alt="ch${t.ch}">
                #${t.ch} (${t.score})
              </button>
            `).join("")}
          </div>
        </div>
      </div>
    `;
    body.querySelectorAll("[data-pick-ch]").forEach((btn) => {
      btn.addEventListener("click", () => {
        layerCh[layerId] = Number(btn.dataset.pickCh);
        fetchLayerData(layerId);
      });
    });
  }

  async function renderSpecialBlock() {
    const sec = $("#sec-special");
    if (!sid || activeModel === "basic") {
      sec.classList.add("hidden");
      return;
    }
    sec.classList.remove("hidden");
    const block = $("#specialBlockSelect").value;
    const ch = Number($("#specialCh").value) || 0;
    const body = $("#specialBody");
    if (activeModel === "resnet") {
      $("#specialIdx").textContent = "RESIDUAL BLOCK";
      $("#specialTitle").textContent = "ResNet 残差分支拆解：Main + Shortcut(AvgPool+1×1 Conv+BN) → ReLU";
      const r = await fetch(`/api/exp1/resnet_block?sid=${sid}&block=${block}&ch=${ch}`);
      const d = await r.json();
      const b = d.branches;
      body.innerHTML = `
        <div class="grid-4">
          ${[["main", "Main Branch"], ["shortcut", d.has_projection ? "Shortcut (AvgPool+1×1+BN)" : "Shortcut (Identity)"], ["sum", "Element-wise Sum (Raw)"], ["out", "ReLU(Main + Shortcut)"]].map(([k, title]) => `
            <div class="fmap-main">
              <div style="font-size:12px;font-weight:700;margin-bottom:6px;">${title}</div>
              <img src="${b[k].img}" alt="${k}">
              <div class="mono" style="font-size:11px;color:var(--muted);">[${b[k].shape.join("×")}]<br>min=${b[k].stats.min} max=${b[k].stats.max}</div>
            </div>
          `).join("")}
        </div>
      `;
    } else {
      $("#specialIdx").textContent = "DS-CNN BLOCK";
      $("#specialTitle").textContent = "Depthwise Separable Conv：Standard vs Depthwise vs Pointwise";
      const r = await fetch(`/api/exp1/dscnn_block?sid=${sid}&block=${block}&ch=${ch}`);
      const d = await r.json();
      const s = d.stages;
      const ratio = ((d.ds_params / d.std_params) * 100).toFixed(1);
      body.innerHTML = `
        <div class="stat-strip">
          <span>通道数 C: <strong>${d.channels}</strong></span>
          <span>标准 3×3 参数量 (K²×C_in×C_out): <strong>${d.std_params.toLocaleString()}</strong></span>
          <span>深度可分离参数量 (K²×C_in+C_in×C_out): <strong>${d.ds_params.toLocaleString()}</strong></span>
          <span>占比: <strong>${ratio}%</strong>（不含 Bias 与 BN）</span>
        </div>
        <div class="grid-4">
          ${[["std_out", "1. Standard 3×3 Conv"], ["dw_out", "2. Depthwise 3×3"], ["pw_out", "3. Pointwise 1×1"], ["out", "4. MaxPool Output"]].map(([k, title]) => `
            <div class="fmap-main">
              <div style="font-size:12px;font-weight:700;margin-bottom:6px;">${title}</div>
              <img src="${s[k].img}" alt="${k}">
              <div class="mono" style="font-size:11px;color:var(--muted);">[${s[k].shape.join("×")}]<br>mean=${s[k].stats.mean} std=${s[k].stats.std}</div>
            </div>
          `).join("")}
        </div>
      `;
    }
  }

  function renderOutput() {
    if (!lastInfer) return;
    const m = lastInfer.models[activeModel];
    const items = m.top10.slice(0, topK);
    const verdict = m.correct === null ? "" : (m.correct ? `<span class="badge ok">Correct</span>` : `<span class="badge err">Incorrect</span>`);
    $("#outputBody").innerHTML = `
      <div style="display:flex;align-items:center;gap:14px;margin-bottom:14px;flex-wrap:wrap;">
        <div style="width:62px;height:62px;border:1px solid var(--blue-border);background:var(--blue-soft);color:var(--blue);border-radius:8px;display:flex;align-items:center;justify-content:center;font-size:36px;font-weight:700;">${m.predicted}</div>
        <div>
          <div style="font-size:15px;font-weight:700;">Predicted: ${m.predicted} · Confidence: ${(m.confidence * 100).toFixed(2)}% ${verdict}</div>
          <div class="mono" style="font-size:12px;color:var(--muted);">Params: ${m.params.toLocaleString()} · Latency: ${m.latency_ms} ms · GT: ${lastInfer.gt_label || "Uploaded"}</div>
        </div>
      </div>
      ${items.map((it, idx) => `
        <div class="prob-row">
          <strong style="font-size:16px;">${idx + 1}. ${it.char}</strong>
          <div class="prob-bar"><div class="prob-fill ${idx === 0 ? "" : "muted"}" style="width:${(it.prob * 100).toFixed(1)}%"></div></div>
          <span class="mono">${(it.prob * 100).toFixed(2)}%</span>
        </div>
      `).join("")}
    `;
  }

  function renderCompare() {
    if (!lastInfer) return;
    const labels = { basic: "Basic CNN", resnet: "SmallResNet", dscnn: "DS-CNN" };
    $("#compareGrid").innerHTML = ["basic", "resnet", "dscnn"].map((k) => {
      const m = lastInfer.models[k];
      const badge = m.correct === null ? "" : (m.correct ? `<span class="badge ok">✓</span>` : `<span class="badge err">✗</span>`);
      return `
        <div class="layer-section" style="margin:0;">
          <div class="layer-head">
            <span class="layer-name">${labels[k]}</span>
            ${badge}
          </div>
          <div class="layer-body">
            <div style="font-size:13px;color:var(--muted);margin-bottom:8px;" class="mono">Params: ${m.params.toLocaleString()} · ${m.latency_ms} ms</div>
            <div style="font-size:28px;font-weight:700;color:var(--blue);margin-bottom:8px;">${m.predicted} <small style="font-size:14px;color:var(--muted);">${(m.confidence * 100).toFixed(2)}%</small></div>
            ${m.top10.slice(0, 5).map((it) => `
              <div class="prob-row" style="grid-template-columns:36px 1fr 56px;font-size:12px;">
                <strong>${it.char}</strong>
                <div class="prob-bar"><div class="prob-fill" style="width:${(it.prob * 100).toFixed(1)}%"></div></div>
                <span class="mono">${(it.prob * 100).toFixed(1)}%</span>
              </div>
            `).join("")}
          </div>
        </div>
      `;
    }).join("");
  }

  async function loadGradVerify() {
    const r = await fetch("/api/exp1/grad_verify");
    const d = await r.json();
    if (d.error) { $("#gradBody").textContent = d.error; return; }
    const rows = [];
    for (const [obj, vals] of Object.entries(d)) {
      for (const [k, v] of Object.entries(vals)) {
        rows.push(`<tr><td class="mono"><strong>${obj}</strong></td><td class="mono">${k}</td><td class="mono">${v}</td></tr>`);
      }
    }
    $("#gradBody").innerHTML = `<table class="meta-table"><thead><tr><th>模块</th><th>核验项</th><th>最大绝对误差 (float64)</th></tr></thead><tbody>${rows.join("")}</tbody></table>`;
  }

  // Events
  $$("#modelSwitch .seg-btn").forEach((b) => {
    b.addEventListener("click", async () => {
      activeModel = b.dataset.model;
      $$("#modelSwitch .seg-btn").forEach((x) => x.classList.toggle("active", x === b));
      if (sid) {
        renderOutput();
        await renderLayers();
        await renderSpecialBlock();
      }
    });
  });
  $$("#topkSwitch .seg-btn").forEach((b) => {
    b.addEventListener("click", () => {
      topK = Number(b.dataset.k);
      $$("#topkSwitch .seg-btn").forEach((x) => x.classList.toggle("active", x === b));
      renderOutput();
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
  $("#btnReset").addEventListener("click", () => {
    $("#fileInput").value = "";
    runSampleInfer($("#sampleSelect").value);
  });
  $("#specialLoad").addEventListener("click", renderSpecialBlock);
  $("#specialBlockSelect").addEventListener("change", renderSpecialBlock);

  init().catch((err) => setStatus("初始化失败：" + err.message, "err"));
})();
