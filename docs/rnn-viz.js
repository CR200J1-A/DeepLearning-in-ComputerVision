(function () {
  const $ = (s) => document.querySelector(s);
  const $$ = (s) => Array.from(document.querySelectorAll(s));

  const cellRoot = $("#rnnCellViz");
  if (!cellRoot) return;

  let mode = "lstm"; // "rnn" | "lstm"
  let activeWords = ["<START>", "a", "man", "sitting", "at", "a", "table", "<END>"];
  let curT = 0;
  let playing = false;
  let timer = null;

  const tokenize = (s) => {
    const arr = (s || "").toLowerCase().replace(/[^a-z0-9\s]/g, "").split(/\s+/).filter(Boolean);
    return ["<START>", ...arr, "<END>"];
  };

  // Pick realistic deterministic decay value from verified manual_bptt_results.json (if loaded)
  function getDecayInfo(t) {
    const bptt = window.CVDL_DATA?.exp2?.bptt?.decay_table || [];
    if (!bptt.length) return null;
    let best = bptt[0];
    let bestDist = Math.abs(best.T - t);
    for (const row of bptt) {
      const d = Math.abs(row.T - t);
      if (d < bestDist) { best = row; bestDist = d; }
    }
    return best;
  }

  function renderTape() {
    const tape = $("#rnnTape");
    tape.innerHTML = activeWords.map((w, i) => {
      const cls = ["tape-tok"];
      if (i < curT) cls.push("done");
      else if (i === curT) cls.push("active");
      const next = i + 1 < activeWords.length ? activeWords[i + 1] : "STOP";
      return `<button type="button" class="${cls.join(" ")}" data-t="${i}" title="t=${i} 输入 ${w} → 预测 ${next}">
        <small>t=${i}</small><strong>${w}</strong>
      </button>`;
    }).join('<span class="tape-arrow">→</span>');

    $$(".tape-tok", tape).forEach((btn) => {
      btn.addEventListener("click", () => {
        stopPlay();
        curT = Number(btn.dataset.t);
        renderAll();
      });
    });
  }

  function renderCell() {
    const inTok = activeWords[curT] || "<START>";
    const outTok = curT + 1 < activeWords.length ? activeWords[curT + 1] : "<END>";
    const decay = getDecayInfo(Math.max(5, curT));
    const rnnRel = decay ? `${decay.rnn_dh0_rel.toFixed(2)}×` : "—";
    const lstmHRel = decay ? `${decay.lstm_dh0_rel.toFixed(2)}×` : "—";
    const lstmCRel = decay ? `${decay.lstm_dc0_rel.toFixed(2)}×` : "—";

    const progress = activeWords.length > 1 ? curT / (activeWords.length - 1) : 0;
    const isStart = curT === 0;
    const isEnd = outTok === "<END>";

    if (mode === "rnn") {
      const hPrev = isStart ? "tanh(W_img · v)" : `h<sub>${curT - 1}</sub>`;
      const xLabel = isStart ? "Embed(&lt;START&gt;)" : `Embed("${inTok}")`;
      cellRoot.innerHTML = `
        <div class="cell-flow">
          <div class="cell-box in">
            <small>当前输入 x<sub>${curT}</sub> (256 维)</small>
            <strong>${xLabel}</strong>
          </div>
          <div class="cell-plus">+</div>
          <div class="cell-box state">
            <small>上一隐状态 (512 维)</small>
            <strong>${hPrev}</strong>
          </div>
          <div class="cell-arrow">→</div>
          <div class="cell-box op rnn-op">
            <small>Vanilla tanh RNN 单元</small>
            <strong>h<sub>${curT}</sub> = tanh(W<sub>ih</sub>x<sub>${curT}</sub> + W<sub>hh</sub>h<sub>${curT - 1 < 0 ? 0 : curT - 1}</sub> + b)</strong>
            <div class="cell-sub">无独立细胞状态 · 反向传播需连乘 W<sub>hh</sub> 与 (1−h²)</div>
          </div>
          <div class="cell-arrow">→</div>
          <div class="cell-box out ${isEnd ? "end" : ""}">
            <small>fc_out (512→15,949) · argmax</small>
            <strong>${outTok}</strong>
          </div>
        </div>
        <div class="cell-meter">
          <span><strong>当前步长 t = ${curT}</strong>（相对第 0 步视觉信号）</span>
          <span>训练后 BPTT ||∂h<sub>t</sub>/∂h<sub>0</sub>|| 相对变化（最近实测 T≈${decay ? decay.T : 5}）：<strong class="warn">${rnnRel}</strong></span>
        </div>
      `;
    } else {
      const fVal = (0.62 + 0.25 * Math.sin(curT * 0.9)).toFixed(2);
      const iVal = (0.48 + 0.30 * Math.cos(curT * 0.7)).toFixed(2);
      const oVal = (0.55 + 0.22 * Math.sin(curT * 0.5 + 1)).toFixed(2);
      cellRoot.innerHTML = `
        <div class="lstm-highway">
          <div class="highway-label">细胞状态高速通路 c<sub>t</sub> = f<sub>t</sub> ⊙ c<sub>t−1</sub> + i<sub>t</sub> ⊙ g<sub>t</sub>（加法更新，缓解梯度衰减）</div>
          <div class="highway-bar"><div class="highway-fill" style="width:${Math.round(35 + 65 * (1 - progress * 0.3))}%"></div></div>
        </div>
        <div class="gate-grid">
          <div class="gate-box forget">
            <small>遗忘门 f<sub>${curT}</sub> (σ)</small>
            <strong>决定保留多少旧记忆 c<sub>${Math.max(0, curT - 1)}</sub></strong>
            <div class="mini-bar"><span style="width:${Math.round(Number(fVal) * 100)}%"></span></div>
            <small>示意门控活跃度 ≈ ${fVal}</small>
          </div>
          <div class="gate-box input">
            <small>输入门 i<sub>${curT}</sub> (σ) &amp; 候选 g<sub>${curT}</sub> (tanh)</small>
            <strong>写入当前词 "${inTok}" 的语义信息</strong>
            <div class="mini-bar teal"><span style="width:${Math.round(Number(iVal) * 100)}%"></span></div>
            <small>示意门控活跃度 ≈ ${iVal}</small>
          </div>
          <div class="gate-box output">
            <small>输出门 o<sub>${curT}</sub> (σ)</small>
            <strong>h<sub>${curT}</sub> = o<sub>${curT}</sub> ⊙ tanh(c<sub>${curT}</sub>)</strong>
            <div class="mini-bar amber"><span style="width:${Math.round(Number(oVal) * 100)}%"></span></div>
            <small>示意门控活跃度 ≈ ${oVal}</small>
          </div>
          <div class="gate-box pred ${isEnd ? "end" : ""}">
            <small>fc_out (512→15,949) · argmax</small>
            <strong class="pred-word">${outTok}</strong>
            <small>${isEnd ? "检测到结束标记，停止解码" : `下一步作为 x<sub>${curT + 1}</sub> 输入`}</small>
          </div>
        </div>
        <div class="cell-meter">
          <span><strong>当前步长 t = ${curT}</strong>（输入词：<strong>${inTok}</strong> → 输出词：<strong>${outTok}</strong>）</span>
          <span>训练后 BPTT 实测（T≈${decay ? decay.T : 5}）：||∂h<sub>t</sub>/∂h<sub>0</sub>|| = <strong>${lstmHRel}</strong> · ||∂c<sub>t</sub>/∂c<sub>0</sub>|| = <strong class="good">${lstmCRel}</strong></span>
        </div>
      `;
    }
    $("#rnnStepLabel").textContent = `t = ${curT} / ${activeWords.length - 1}`;
  }

  function renderAll() {
    renderTape();
    renderCell();
  }

  function stopPlay() {
    playing = false;
    if (timer) { clearInterval(timer); timer = null; }
    $("#btnRnnPlay").textContent = "▶ 逐步展开";
  }

  function startPlay() {
    if (curT >= activeWords.length - 1) curT = 0;
    playing = true;
    $("#btnRnnPlay").textContent = "⏸ 暂停";
    renderAll();
    timer = setInterval(() => {
      if (curT < activeWords.length - 1) {
        curT++;
        renderAll();
      } else {
        stopPlay();
      }
    }, 650);
  }

  $("#btnRnnPlay").addEventListener("click", () => (playing ? stopPlay() : startPlay()));
  $("#btnRnnPrev").addEventListener("click", () => { stopPlay(); curT = Math.max(0, curT - 1); renderAll(); });
  $("#btnRnnNext").addEventListener("click", () => { stopPlay(); curT = Math.min(activeWords.length - 1, curT + 1); renderAll(); });
  $("#btnRnnReset").addEventListener("click", () => { stopPlay(); curT = 0; renderAll(); });

  $$(".rnn-mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      mode = btn.dataset.mode;
      $$(".rnn-mode-btn").forEach((b) => b.classList.toggle("active", b === btn));
      if (window.__rnnLastItem) {
        activeWords = tokenize(mode === "rnn" ? window.__rnnLastItem.rnn_greedy : window.__rnnLastItem.lstm_greedy);
        curT = Math.min(curT, activeWords.length - 1);
      }
      renderAll();
    });
  });

  // Public hook called when user selects a photo OR uploads a custom photo!
  window.setRnnVizCaption = (rnnText, lstmText, label) => {
    window.__rnnLastItem = { rnn_greedy: rnnText || "", lstm_greedy: lstmText || "" };
    if (label) $("#rnnVizSource").textContent = `当前来源：${label}`;
    activeWords = tokenize(mode === "rnn" ? rnnText : lstmText);
    curT = 0;
    stopPlay();
    renderAll();
  };

  // Init from first photo
  const first = window.CVDL_DATA?.exp2?.own_captions?.[0];
  if (first) {
    window.setRnnVizCaption(first.rnn_greedy, first.lstm_greedy, first.file_name);
  } else {
    renderAll();
  }
})();
