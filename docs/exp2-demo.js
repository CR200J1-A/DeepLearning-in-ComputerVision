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
})();
