(function () {
  const D = window.CVDL_DATA.exp2;
  const $ = (s) => document.querySelector(s);
  const $$ = (s) => Array.from(document.querySelectorAll(s));

  // Theme toggle
  if (localStorage.getItem("cvdl-theme") === "dark") document.documentElement.setAttribute("data-theme", "dark");
  const themeBtn = $("#themeToggle");
  const syncTheme = () => {
    themeBtn.textContent = document.documentElement.getAttribute("data-theme") === "dark" ? "☀️ 浅色" : "🌙 深色";
  };
  syncTheme();
  themeBtn.addEventListener("click", () => {
    const dark = document.documentElement.getAttribute("data-theme") === "dark";
    if (dark) { document.documentElement.removeAttribute("data-theme"); localStorage.setItem("cvdl-theme", "light"); }
    else { document.documentElement.setAttribute("data-theme", "dark"); localStorage.setItem("cvdl-theme", "dark"); }
    syncTheme();
  });

  const STOP = new Set(["a", "an", "the", "of", "in", "on", "at", "to", "with", "and", "is", "are", "for", "by", "from", "as", "into", "near", "beside"]);
  const tokenize = (s) => (s || "").toLowerCase().replace(/[^a-z0-9\s]/g, "").split(/\s+/).filter(Boolean);

  let filtered = D.own_captions.slice();
  let current = D.own_captions[0];
  let step = 0;
  let maxStep = 1;
  let timer = null;

  const getRefContentWords = (item) => {
    const set = new Set();
    item.all_references.forEach((r) => tokenize(r).forEach((w) => { if (!STOP.has(w)) set.add(w); }));
    return set;
  };

  const countPrecision = (tokens, refWords) => {
    const content = tokens.filter((w) => !STOP.has(w));
    if (!content.length) return "0%";
    const hits = content.filter((w) => refWords.has(w)).length;
    return `${Math.round((hits / content.length) * 100)}% (${hits}/${content.length})`;
  };

  const renderTokens = (el, tokens, refWords) => {
    el.innerHTML = tokens.map((w, i) => {
      const cls = ["tok"];
      if (i > step) cls.push("dim");
      else if (i === step) cls.push("cur");
      else {
        const isRep = i > 0 && tokens[i - 1] === w;
        if (isRep) cls.push("rep");
        else if (!STOP.has(w) && refWords.has(w)) cls.push("hit");
      }
      return `<span class="${cls.join(" ")}">${w}</span>`;
    }).join("");
  };

  const updateStage = () => {
    const rnnToks = tokenize(current.rnn_greedy);
    const lstmToks = tokenize(current.lstm_greedy);
    const beamToks = tokenize(current.lstm_beam3);
    const refWords = getRefContentWords(current);

    $("#stepLabel").textContent = `Step ${Math.min(step + 1, maxStep)} / ${maxStep}`;
    $("#stepSlider").max = Math.max(0, maxStep - 1);
    $("#stepSlider").value = step;

    renderTokens($("#tokRnn"), rnnToks, refWords);
    renderTokens($("#tokLstm"), lstmToks, refWords);
    renderTokens($("#tokBeam"), beamToks, refWords);

    $("#scoreRnn").textContent = `关键词命中率：${countPrecision(rnnToks, refWords)}`;
    $("#scoreLstm").textContent = `关键词命中率：${countPrecision(lstmToks, refWords)}`;
    $("#scoreBeam").textContent = `关键词命中率：${countPrecision(beamToks, refWords)}`;
  };

  const stopPlay = () => {
    if (timer) { clearInterval(timer); timer = null; }
    $("#btnPlay").textContent = "▶ 逐词播放";
  };

  const togglePlay = () => {
    if (timer) { stopPlay(); return; }
    if (step >= maxStep - 1) step = 0;
    $("#btnPlay").textContent = "⏸ 暂停";
    updateStage();
    timer = setInterval(() => {
      if (step < maxStep - 1) {
        step++;
        updateStage();
      } else {
        stopPlay();
      }
    }, 420);
  };

  const selectItem = (item) => {
    stopPlay();
    current = item;
    $("#stageImg").src = `assets/exp2/own_thumbs/${item.file_name}`;
    $("#stageImg").alt = item.file_name;
    $("#stageTitle").textContent = item.file_name;
    $("#stageMeta").innerHTML = `
      <span class="pill ${item.split}">${item.split}</span>
      <span class="pill">${item.category}</span>
      <span class="pill ${item.difficulty === "hard" ? "hard" : ""}">${item.difficulty}</span>
      <span class="pill">${item.lighting || ""}</span>
    `;
    $("#refList").innerHTML = item.all_references.map((r) => `<li>${r}</li>`).join("");

    maxStep = Math.max(
      1,
      tokenize(item.rnn_greedy).length,
      tokenize(item.lstm_greedy).length,
      tokenize(item.lstm_beam3).length
    );
    step = maxStep - 1;
    updateStage();
    if (window.setRnnVizCaption) window.setRnnVizCaption(item.rnn_greedy, item.lstm_greedy, item.file_name);
    $$(".e2-pick").forEach((b) => b.classList.toggle("active", b.dataset.file === item.file_name));
  };

  // Populate category filter
  const cats = Array.from(new Set(D.own_captions.map((c) => c.category))).sort();
  cats.forEach((c) => {
    const opt = document.createElement("option");
    opt.value = c; opt.textContent = c;
    $("#e2Cat").appendChild(opt);
  });

  const renderList = () => {
    const sp = $("#e2Split").value;
    const cat = $("#e2Cat").value;
    filtered = D.own_captions.filter((it) => {
      if (sp !== "all" && it.split !== sp) return false;
      if (cat !== "all" && it.category !== cat) return false;
      return true;
    });
    $("#e2PickCount").textContent = `${filtered.length} 张`;
    $("#e2List").innerHTML = filtered.map((it) => `
      <button type="button" class="e2-pick ${it.file_name === current.file_name ? "active" : ""}" data-file="${it.file_name}">
        <img src="assets/exp2/own_thumbs/${it.file_name}" alt="${it.file_name}" loading="lazy">
        <span>${it.file_name}</span>
      </button>
    `).join("");
    $$(".e2-pick").forEach((btn) => {
      btn.addEventListener("click", () => {
        const it = D.own_captions.find((x) => x.file_name === btn.dataset.file);
        if (it) selectItem(it);
      });
    });
  };

  $("#e2Split").addEventListener("change", renderList);
  $("#e2Cat").addEventListener("change", renderList);
  $("#btnPlay").addEventListener("click", togglePlay);
  $("#btnPrev").addEventListener("click", () => { stopPlay(); step = Math.max(0, step - 1); updateStage(); });
  $("#btnNext").addEventListener("click", () => { stopPlay(); step = Math.min(maxStep - 1, step + 1); updateStage(); });
  $("#btnReset").addEventListener("click", () => { stopPlay(); step = 0; updateStage(); });
  $("#btnAll").addEventListener("click", () => { stopPlay(); step = maxStep - 1; updateStage(); });
  $("#stepSlider").addEventListener("input", (e) => { stopPlay(); step = Number(e.target.value); updateStage(); });
  $("#btnRandomE2").addEventListener("click", () => {
    if (!filtered.length) return;
    selectItem(filtered[Math.floor(Math.random() * filtered.length)]);
  });

  renderList();
  selectItem(D.own_captions[0]);

  // === Live browser custom-image captioning via quantized ONNX ===
  const e2Sessions = {};
  let itos = null;
  const START_IDX = 2;
  const END_IDX = 3;
  const MAX_LEN = 30;
  const MEAN = [0.485, 0.456, 0.406];
  const STD = [0.229, 0.224, 0.225];

  const setCustomStatus = (msg, cls = "") => {
    const el = $("#e2CustomStatus");
    el.textContent = msg;
    el.className = "status-bar " + cls;
  };

  async function ensureE2Models() {
    if (!window.ort) throw new Error("ONNX Runtime Web 未加载成功，请检查网络连接。");
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
    if (!itos) {
      setCustomStatus("正在加载词表 itos.json (15,949 词元)...");
      const r = await fetch("models/exp2/itos.json");
      if (!r.ok) throw new Error("itos.json 加载失败");
      itos = await r.json();
    }
    const defs = [
      ["enc", "models/exp2/resnet50_enc.onnx", "ResNet50 图像编码器"],
      ["ri", "models/exp2/rnn_init.onnx", "Vanilla RNN 初始化"],
      ["rs", "models/exp2/rnn_step.onnx", "Vanilla RNN 解码器"],
      ["li", "models/exp2/lstm_init.onnx", "LSTM 初始化"],
      ["ls", "models/exp2/lstm_step.onnx", "LSTM 解码器"],
    ];
    for (const [k, url, label] of defs) {
      if (!e2Sessions[k]) {
        setCustomStatus(`正在加载 ${label}（首次运行后将缓存在浏览器）...`);
        e2Sessions[k] = await ort.InferenceSession.create(url, { executionProviders: ["wasm"] });
      }
    }
  }

  function imgToResNetTensor(imgEl) {
    const cv = document.createElement("canvas");
    cv.width = 224; cv.height = 224;
    const ctx = cv.getContext("2d");
    ctx.drawImage(imgEl, 0, 0, 224, 224);
    const data = ctx.getImageData(0, 0, 224, 224).data;
    const out = new Float32Array(3 * 224 * 224);
    const plane = 224 * 224;
    for (let i = 0; i < plane; i++) {
      out[i] = (data[i * 4] / 255 - MEAN[0]) / STD[0];
      out[plane + i] = (data[i * 4 + 1] / 255 - MEAN[1]) / STD[1];
      out[2 * plane + i] = (data[i * 4 + 2] / 255 - MEAN[2]) / STD[2];
    }
    return new ort.Tensor("float32", out, [1, 3, 224, 224]);
  }

  function argmax(arr) {
    let bi = 0, bv = arr[0];
    for (let i = 1; i < arr.length; i++) {
      if (arr[i] > bv) { bv = arr[i]; bi = i; }
    }
    return bi;
  }

  function logSoftmaxTopK(logits, k) {
    let mx = -Infinity;
    for (let i = 0; i < logits.length; i++) if (logits[i] > mx) mx = logits[i];
    let sumExp = 0;
    for (let i = 0; i < logits.length; i++) sumExp += Math.exp(logits[i] - mx);
    const logZ = mx + Math.log(sumExp);
    const top = [];
    for (let i = 0; i < logits.length; i++) {
      const lp = logits[i] - logZ;
      if (top.length < k || lp > top[top.length - 1].lp) {
        top.push({ id: i, lp });
        top.sort((a, b) => b.lp - a.lp);
        if (top.length > k) top.pop();
      }
    }
    return top;
  }

  async function decodeRnnGreedy(featTensor) {
    const t0 = performance.now();
    let { h0 } = await e2Sessions.ri.run({ features: featTensor });
    let h = h0;
    let tok = new ort.Tensor("int64", BigInt64Array.from([BigInt(START_IDX)]), [1]);
    const words = [];
    for (let s = 0; s < MAX_LEN; s++) {
      const out = await e2Sessions.rs.run({ token: tok, h });
      const nid = argmax(out.logits.data);
      if (nid === END_IDX) break;
      words.push(itos[nid] || "<unk>");
      h = out.h_next;
      tok = new ort.Tensor("int64", BigInt64Array.from([BigInt(nid)]), [1]);
    }
    return { text: words.join(" "), ms: performance.now() - t0 };
  }

  async function decodeLstmGreedy(featTensor) {
    const t0 = performance.now();
    let { h0, c0 } = await e2Sessions.li.run({ features: featTensor });
    let h = h0, c = c0;
    let tok = new ort.Tensor("int64", BigInt64Array.from([BigInt(START_IDX)]), [1]);
    const words = [];
    for (let s = 0; s < MAX_LEN; s++) {
      const out = await e2Sessions.ls.run({ token: tok, h, c });
      const nid = argmax(out.logits.data);
      if (nid === END_IDX) break;
      words.push(itos[nid] || "<unk>");
      h = out.h_next;
      c = out.c_next;
      tok = new ort.Tensor("int64", BigInt64Array.from([BigInt(nid)]), [1]);
    }
    return { text: words.join(" "), ms: performance.now() - t0 };
  }

  async function decodeLstmBeam(featTensor, width = 3) {
    const t0 = performance.now();
    const { h0, c0 } = await e2Sessions.li.run({ features: featTensor });
    let beams = [{ ids: [], logP: 0, h: h0, c: c0, lastTok: START_IDX, done: false }];
    for (let s = 0; s < MAX_LEN; s++) {
      const nextBeams = [];
      let allDone = true;
      for (const b of beams) {
        if (b.done) { nextBeams.push(b); continue; }
        allDone = false;
        const tok = new ort.Tensor("int64", BigInt64Array.from([BigInt(b.lastTok)]), [1]);
        const out = await e2Sessions.ls.run({ token: tok, h: b.h, c: b.c });
        const top = logSoftmaxTopK(out.logits.data, width);
        for (const cand of top) {
          if (cand.id === END_IDX) {
            nextBeams.push({ ids: b.ids.slice(), logP: b.logP + cand.lp, h: out.h_next, c: out.c_next, lastTok: cand.id, done: true });
          } else {
            nextBeams.push({ ids: b.ids.concat(cand.id), logP: b.logP + cand.lp, h: out.h_next, c: out.c_next, lastTok: cand.id, done: false });
          }
        }
      }
      if (allDone) break;
      nextBeams.sort((a, b) => (b.logP / Math.pow(Math.max(1, b.ids.length), 0.7)) - (a.logP / Math.pow(Math.max(1, a.ids.length), 0.7)));
      beams = nextBeams.slice(0, width);
    }
    const best = beams[0];
    return { text: best.ids.map((id) => itos[id] || "<unk>").join(" "), ms: performance.now() - t0 };
  }

  $("#e2UploadBtn").addEventListener("click", () => $("#e2FileInput").click());
  $("#e2FileInput").addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const btn = $("#e2UploadBtn");
    btn.disabled = true;
    const url = URL.createObjectURL(file);
    try {
      const imgEl = $("#e2CustomImg");
      await new Promise((res, rej) => {
        imgEl.onload = res;
        imgEl.onerror = rej;
        imgEl.src = url;
      });
      $("#e2CustomResult").style.display = "flex";
      await ensureE2Models();

      setCustomStatus("正在运行 ResNet50 特征提取与 RNN / LSTM / Beam-3 解码...");
      const tEnc = performance.now();
      const encOut = await e2Sessions.enc.run({ input: imgToResNetTensor(imgEl) });
      const encMs = performance.now() - tEnc;
      const feat = encOut.features;

      const rnnRes = await decodeRnnGreedy(feat);
      const lstmRes = await decodeLstmGreedy(feat);
      const beamRes = await decodeLstmBeam(feat, 3);

      $("#e2CustomRnn").textContent = rnnRes.text || "(empty)";
      $("#e2CustomRnnTime").textContent = `${rnnRes.ms.toFixed(0)} ms`;
      $("#e2CustomLstm").textContent = lstmRes.text || "(empty)";
      $("#e2CustomLstmTime").textContent = `${lstmRes.ms.toFixed(0)} ms`;
      $("#e2CustomBeam").textContent = beamRes.text || "(empty)";
      $("#e2CustomBeamTime").textContent = `${beamRes.ms.toFixed(0)} ms`;
      if (window.setRnnVizCaption) window.setRnnVizCaption(rnnRes.text, lstmRes.text, `上传图片 (${file.name})`);
      setCustomStatus(`推理完成！（ResNet50 编码耗时 ${encMs.toFixed(0)} ms）`, "ok");
    } catch (err) {
      console.error(err);
      setCustomStatus("推理出错：" + err.message, "error");
    } finally {
      btn.disabled = false;
      URL.revokeObjectURL(url);
    }
  });
})();
