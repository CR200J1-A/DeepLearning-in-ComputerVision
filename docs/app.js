(function () {
  const D = window.CVDL_DATA;
  const $ = (s, root = document) => root.querySelector(s);
  const $$ = (s, root = document) => Array.from(root.querySelectorAll(s));

  // Theme toggle
  const savedTheme = localStorage.getItem("cvdl-theme");
  if (savedTheme === "dark") document.documentElement.setAttribute("data-theme", "dark");
  const themeBtn = $("#themeToggle");
  const updateThemeBtn = () => {
    const dark = document.documentElement.getAttribute("data-theme") === "dark";
    themeBtn.textContent = dark ? "☀️ 浅色" : "🌙 深色";
  };
  updateThemeBtn();
  themeBtn.addEventListener("click", () => {
    const dark = document.documentElement.getAttribute("data-theme") === "dark";
    if (dark) {
      document.documentElement.removeAttribute("data-theme");
      localStorage.setItem("cvdl-theme", "light");
    } else {
      document.documentElement.setAttribute("data-theme", "dark");
      localStorage.setItem("cvdl-theme", "dark");
    }
    updateThemeBtn();
  });

  // Tab switching per section
  $$(".exp-section").forEach((sec) => {
    const btns = $$(".tab-btn", sec);
    const panels = $$(".tab-panel", sec);
    btns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.tab;
        btns.forEach((b) => b.classList.toggle("active", b === btn));
        panels.forEach((p) => p.classList.toggle("active", p.id === target));
      });
    });
  });

  // Lightbox
  const lb = $("#lightbox");
  const lbImg = $("#lightboxImg");
  const lbCap = $("#lightboxCap");
  const openLightbox = (src, cap) => {
    lbImg.src = src;
    lbCap.textContent = cap || "";
    lb.classList.add("open");
  };
  const closeLightbox = () => lb.classList.remove("open");
  $("#lightboxClose").addEventListener("click", closeLightbox);
  lb.addEventListener("click", (e) => { if (e.target === lb) closeLightbox(); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeLightbox(); });
  document.addEventListener("click", (e) => {
    const box = e.target.closest("[data-zoom]");
    if (box) {
      const img = box.querySelector("img");
      if (img) openLightbox(img.src, box.dataset.caption || img.alt);
    }
  });

  // Populate Exp 1 tables
  const e1Body = $("#exp1ModelTable");
  if (e1Body) {
    e1Body.innerHTML = D.exp1.models.map((m) => `
      <tr>
        <td class="td-left"><strong>${m.name}</strong></td>
        <td>${m.params.toLocaleString()}</td>
        <td>${m.best_epoch}</td>
        <td>${m.train_sec.toLocaleString()} s</td>
        <td>${m.infer_ms.toFixed(3)} ms</td>
        <td>${m.pub_val.toFixed(2)}%</td>
        <td>${m.hw_val.toFixed(2)}%</td>
        <td class="${m.name === "SmallResNet" ? "highlight" : ""}">${m.pub_test.toFixed(2)}% (${m.pub_test_correct.toLocaleString()})</td>
        <td class="${m.name === "BasicCNN" ? "good" : m.name === "SmallResNet" ? "warn" : ""}">${m.hw_test.toFixed(2)}% (${m.hw_test_correct}/${m.hw_test_total})</td>
        <td>${m.old_pub_test.toFixed(2)}% / ${m.old_hw_test.toFixed(2)}% (Ep ${m.old_epoch})</td>
      </tr>
    `).join("");
  }

  const e1Bars = $("#exp1Bars");
  if (e1Bars) {
    e1Bars.innerHTML = D.exp1.models.map((m) => `
      <div class="bar-row">
        <span><strong>${m.name}</strong></span>
        <div class="bar-track"><div class="bar-fill" style="width:${m.pub_test}%"></div></div>
        <span>${m.pub_test.toFixed(2)}%</span>
      </div>
    `).join("");
  }

  const e1HwBars = $("#exp1HwBars");
  if (e1HwBars) {
    e1HwBars.innerHTML = D.exp1.models.map((m) => `
      <div class="bar-row">
        <span><strong>${m.name}</strong></span>
        <div class="bar-track"><div class="bar-fill ${m.name === "SmallResNet" ? "amber" : "teal"}" style="width:${m.hw_test}%"></div></div>
        <span>${m.hw_test.toFixed(2)}%</span>
      </div>
    `).join("");
  }

  $("#exp1FinetuneTable").innerHTML = D.exp1.finetune.map((r) => `
    <tr>
      <td class="td-left"><strong>${r.model}</strong></td>
      <td>${r.strategy}</td>
      <td class="${r.strategy === "全参数微调" ? "good" : ""}">${r.hw_test.toFixed(2)}%</td>
      <td>${r.delta}</td>
      <td>${r.casia10k.toFixed(2)}%</td>
      <td>${r.forget}</td>
    </tr>
  `).join("");

  $("#exp1NormTable").innerHTML = D.exp1.norm_ablation.map((r) => `
    <tr>
      <td>${r.id}</td>
      <td><strong>${r.norm}</strong></td>
      <td>${r.bs}</td>
      <td class="${r.norm === "BN" ? "good" : ""}">${r.val}</td>
      <td>${r.test}</td>
      <td>${r.best_ep}</td>
      <td>${r.sec.toFixed(3)}</td>
      <td>${r.mem.toFixed(2)}</td>
      <td>${r.lat.toFixed(4)}</td>
    </tr>
  `).join("");

  $("#exp1OcrTable").innerHTML = D.exp1.ocr.map((r) => `
    <tr>
      <td class="td-left"><strong>${r.page}</strong></td>
      <td>${r.p}</td><td>${r.r}</td><td class="highlight">${r.f1}</td>
      <td>${r.rec}</td><td class="good">${r.top1}</td><td class="good">${r.cer}</td><td>${r.sec} s</td>
    </tr>
  `).join("");

  $("#exp1GradTable").innerHTML = D.exp1.manual_grad.map((r) => `
    <tr>
      <td class="td-left"><strong>${r.obj}</strong></td>
      <td class="td-left">${r.qty}</td>
      <td><code>${r.pytorch}</code></td>
      <td><code>${r.num}</code></td>
    </tr>
  `).join("");

  // Populate Exp 2 tables
  const r = D.exp2.rnn;
  const l = D.exp2.lstm;
  $("#exp2MainTable").innerHTML = `
    <tr><td class="td-left">参数量</td><td>${r.param_count.toLocaleString()}</td><td>${l.param_count.toLocaleString()}</td></tr>
    <tr><td class="td-left">最佳验证轮次</td><td>Epoch ${r.best_epoch}</td><td>Epoch ${l.best_epoch}</td></tr>
    <tr><td class="td-left">最佳验证 Loss</td><td>${r.best_val_loss.toFixed(4)}</td><td class="good">${l.best_val_loss.toFixed(4)}</td></tr>
    <tr><td class="td-left">最佳词元准确率</td><td>${r.best_val_acc.toFixed(2)}%</td><td class="good">${l.best_val_acc.toFixed(2)}%</td></tr>
    <tr><td class="td-left">平均每轮训练耗时</td><td class="good">${r.avg_epoch_time_sec.toFixed(2)} s</td><td>${l.avg_epoch_time_sec.toFixed(2)} s</td></tr>
    <tr><td class="td-left">单图平均推理耗时</td><td class="good">${r.inference_ms_per_image.toFixed(3)} ms</td><td>${l.inference_ms_per_image.toFixed(3)} ms</td></tr>
    <tr><td class="td-left">语料级 BLEU-1</td><td>${r.overall_bleu["BLEU-1"].toFixed(2)}%</td><td class="highlight">${l.overall_bleu["BLEU-1"].toFixed(2)}%</td></tr>
    <tr><td class="td-left">语料级 BLEU-2</td><td>${r.overall_bleu["BLEU-2"].toFixed(2)}%</td><td class="highlight">${l.overall_bleu["BLEU-2"].toFixed(2)}%</td></tr>
    <tr><td class="td-left">语料级 BLEU-3</td><td>${r.overall_bleu["BLEU-3"].toFixed(2)}%</td><td class="highlight">${l.overall_bleu["BLEU-3"].toFixed(2)}%</td></tr>
    <tr><td class="td-left">语料级 BLEU-4</td><td>${r.overall_bleu["BLEU-4"].toFixed(2)}%</td><td class="highlight">${l.overall_bleu["BLEU-4"].toFixed(2)}%</td></tr>
  `;

  const buckets = [
    ["short_1_10", "短句 (1–10 词)"],
    ["medium_11_20", "中句 (11–20 词)"],
    ["long_21_30", "长句 (21–30 词)"],
  ];
  $("#exp2BucketTable").innerHTML = buckets.map(([k, label]) => {
    const rb = r.length_buckets[k];
    const lb = l.length_buckets[k];
    return `
      <tr>
        <td class="td-left"><strong>${label}</strong></td>
        <td>${rb.count.toLocaleString()}</td>
        <td>${rb["BLEU-1"].toFixed(2)}%</td>
        <td class="highlight">${lb["BLEU-1"].toFixed(2)}%</td>
        <td>${rb["BLEU-4"].toFixed(2)}%</td>
        <td class="${lb["BLEU-4"] >= rb["BLEU-4"] ? "highlight" : "warn"}">${lb["BLEU-4"].toFixed(2)}%</td>
      </tr>
    `;
  }).join("");

  const ob = D.exp2.own_test_bleu;
  const ov = D.exp2.own_val_bleu;
  $("#exp2OwnBleuTable").innerHTML = `
    <tr><td class="td-left"><strong>RNN Greedy</strong></td><td>${ov.rnn_greedy["BLEU-1"].toFixed(2)}% / ${ov.rnn_greedy["BLEU-4"].toFixed(2)}%</td><td>${ob.rnn_greedy["BLEU-1"].toFixed(2)}% / ${ob.rnn_greedy["BLEU-4"].toFixed(2)}%</td><td>—</td></tr>
    <tr><td class="td-left"><strong>LSTM Greedy</strong></td><td>${ov.lstm_greedy["BLEU-1"].toFixed(2)}% / ${ov.lstm_greedy["BLEU-4"].toFixed(2)}%</td><td>${ob.lstm_greedy["BLEU-1"].toFixed(2)}% / ${ob.lstm_greedy["BLEU-4"].toFixed(2)}%</td><td>${D.exp2.own_avg_latency_ms.lstm_greedy.toFixed(3)} ms</td></tr>
    <tr><td class="td-left"><strong>LSTM Beam (k=3)</strong></td><td>${ov.lstm_beam3["BLEU-1"].toFixed(2)}% / ${ov.lstm_beam3["BLEU-4"].toFixed(2)}%</td><td>${ob.lstm_beam3["BLEU-1"].toFixed(2)}% / ${ob.lstm_beam3["BLEU-4"].toFixed(2)}%</td><td>${D.exp2.own_avg_latency_ms.lstm_beam3.toFixed(3)} ms</td></tr>
  `;

  // Attention table
  const na = D.exp2.attention.no_attention;
  const sa = D.exp2.attention.spatial_attention;
  $("#exp2AttnTable").innerHTML = `
    <tr><td class="td-left"><strong>LSTM (无注意力)</strong></td><td>${na.param_count.toLocaleString()}</td><td>${na.best_val_loss.toFixed(4)}</td><td>${na.test_bleu["BLEU-1"].toFixed(2)}%</td><td>${na.test_bleu["BLEU-4"].toFixed(2)}%</td><td>${na.inference_ms_per_image.toFixed(3)} ms</td></tr>
    <tr><td class="td-left"><strong>LSTM + 空间注意力</strong></td><td>${sa.param_count.toLocaleString()}</td><td>${sa.best_val_loss.toFixed(4)}</td><td>${sa.test_bleu["BLEU-1"].toFixed(2)}%</td><td class="good">${sa.test_bleu["BLEU-4"].toFixed(2)}%</td><td>${sa.inference_ms_per_image.toFixed(3)} ms</td></tr>
  `;

  // BPTT table
  $("#exp2BpttMeta").textContent = `float64 对 PyTorch 最大绝对误差：${D.exp2.bptt.float64_max_err.toExponential(2)} | 数值梯度误差：${D.exp2.bptt.float64_num_err.toExponential(2)} | 训练后最大奇异值：RNN ${D.exp2.bptt.rnn_sv} vs LSTM ${D.exp2.bptt.lstm_sv}`;
  $("#exp2BpttTable").innerHTML = D.exp2.bptt.decay_table.map((row) => `
    <tr>
      <td><strong>T = ${row.T}</strong></td>
      <td>${row.rnn_dh0_norm.toFixed(2)}</td>
      <td class="${row.rnn_dh0_rel > 2 ? "warn" : ""}">${row.rnn_dh0_rel.toFixed(2)}×</td>
      <td>${row.lstm_dh0_norm.toFixed(2)}</td>
      <td>${row.lstm_dh0_rel.toFixed(2)}×</td>
      <td>${row.lstm_dc0_norm.toFixed(2)}</td>
      <td class="good">${row.lstm_dc0_rel.toFixed(2)}×</td>
    </tr>
  `).join("");

  // Interactive 31-photo self-captured gallery
  const cats = Array.from(new Set(D.exp2.own_captions.map((c) => c.category))).sort();
  const catSel = $("#filterCat");
  cats.forEach((c) => {
    const opt = document.createElement("option");
    opt.value = c;
    opt.textContent = c;
    catSel.appendChild(opt);
  });

  const renderGallery = () => {
    const split = $("#filterSplit").value;
    const cat = catSel.value;
    const diff = $("#filterDiff").value;
    const q = $("#filterSearch").value.trim().toLowerCase();
    const list = D.exp2.own_captions.filter((item) => {
      if (split !== "all" && item.split !== split) return false;
      if (cat !== "all" && item.category !== cat) return false;
      if (diff !== "all" && item.difficulty !== diff) return false;
      if (q) {
        const hay = [item.file_name, item.category, item.reference_1, item.rnn_greedy, item.lstm_greedy, item.lstm_beam3].join(" ").toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
    $("#galleryCount").textContent = `显示 ${list.length} / ${D.exp2.own_captions.length} 张照片`;
    $("#ownGallery").innerHTML = list.map((item) => `
      <article class="photo-card">
        <div class="photo-thumb" data-zoom data-caption="${item.file_name} | Ref: ${item.reference_1}">
          <img src="assets/exp2/own_thumbs/${item.file_name}" alt="${item.file_name}" loading="lazy">
        </div>
        <div class="photo-body">
          <div class="photo-meta">
            <strong>${item.file_name}</strong>
            <span class="pill ${item.split}">${item.split}</span>
            <span class="pill">${item.category}</span>
            <span class="pill ${item.difficulty === "hard" ? "hard" : ""}">${item.difficulty}</span>
          </div>
          <div class="cap-line"><strong>Ref 1:</strong> ${item.reference_1}</div>
          <div class="cap-line"><strong>RNN:</strong> ${item.rnn_greedy}</div>
          <div class="cap-line"><strong>LSTM:</strong> ${item.lstm_greedy}</div>
          <div class="cap-line"><strong>Beam-3:</strong> ${item.lstm_beam3}</div>
          <details class="cap-refs">
            <summary>查看全部 5 条英文参考句</summary>
            <ol>${item.all_references.map((x) => `<li>${x}</li>`).join("")}</ol>
          </details>
        </div>
      </article>
    `).join("");
  };
  ["#filterSplit", "#filterCat", "#filterDiff"].forEach((s) => $(s).addEventListener("change", renderGallery));
  $("#filterSearch").addEventListener("input", renderGallery);
  renderGallery();

  // Active nav highlight on scroll
  const navLinks = $$(".nav a[href^='#']");
  const sections = navLinks.map((a) => $(a.getAttribute("href"))).filter(Boolean);
  window.addEventListener("scroll", () => {
    const pos = window.scrollY + 110;
    let activeId = sections[0]?.id;
    sections.forEach((s) => { if (s.offsetTop <= pos) activeId = s.id; });
    navLinks.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === "#" + activeId));
  }, { passive: true });
})();
