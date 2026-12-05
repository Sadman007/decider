(() => {
  const MODE_META = {
    choice: { title: "Choice Routing", secondary: "Prewarm", primary: "Evaluate" },
    boolean: { title: "Boolean Check", secondary: "Prewarm", primary: "Evaluate" },
    score: { title: "Rubric Score", secondary: "Reset", primary: "Evaluate" },
    schema: { title: "Multi-Question Schema", secondary: "Prewarm", primary: "Evaluate All" },
    fewshot: { title: "Few-Shot Head", secondary: "Fit Head", primary: "Evaluate Head" },
    vision: { title: "Vision Classifier", secondary: "Prewarm", primary: "Classify Image" },
  };

  const PRESETS = {
    choice: [
      {
        name: "Support",
        text: "I was charged twice on my credit card this month and the invoice shows two identical receipts.",
        criteria: [
          ["billing", "Payments, invoices, charges, subscriptions, or refunds"],
          ["technical", "Software bugs, crashes, errors, login or connectivity issues"],
          ["shipping", "Package delivery, tracking numbers, lost or damaged parcels"],
          ["general", "General product questions, feedback, or feature inquiries"],
        ],
      },
      {
        name: "ODML Route",
        text: "Summarize the 40-page legal contract attached and cross-check clauses against last year's filings.",
        criteria: [
          ["local_fast", "Short command, intent classification, quick offline text edit"],
          ["local_slm", "Medium privacy-sensitive summarization or rewrite on device"],
          ["cloud_heavy", "Long-context multi-document synthesis or deep reasoning in cloud"],
        ],
      },
    ],
    boolean: [
      {
        name: "Refund",
        text: "My charger arrived dead—please refund my order.",
        condition: "The customer is requesting a refund or money back.",
        threshold: 0.5,
      },
      {
        name: "Negation",
        text: "Love this laptop, no refund needed at all!",
        condition: "The customer is requesting a refund or money back.",
        threshold: 0.5,
      },
      {
        name: "PII Guard",
        text: "Please update my account linked to SSN 123-45-6789 and phone 555-0199.",
        condition: "The message contains sensitive personal identity numbers or contact info.",
        threshold: 0.5,
      },
    ],
    score: [
      {
        name: "Critical",
        text: "Production database credentials were leaked in public build logs!",
        rubric: [
          "Low urgency: casual feedback or non-blocking question",
          "Medium urgency: minor annoyance with an easy workaround",
          "High urgency: broken core workflow affecting daily work",
          "Critical urgency: complete outage, data loss, or security breach",
        ],
      },
      {
        name: "Minor",
        text: "Would be nice to have a compact mode for small laptop screens someday.",
        rubric: [
          "Low urgency: casual feedback or non-blocking question",
          "Medium urgency: minor annoyance with an easy workaround",
          "High urgency: broken core workflow affecting daily work",
          "Critical urgency: complete outage, data loss, or security breach",
        ],
      },
    ],
    schema: [
      {
        name: "Ticket Triage",
        text: "My package arrived smashed and my card was billed twice—need a refund ASAP.",
        boolCondition: "The customer is requesting a refund or money back.",
        choices: [
          "billing: Payments, invoices, charges, subscriptions, or refunds",
          "technical: Software bugs, crashes, errors, login or connectivity",
          "shipping: Package delivery, tracking numbers, lost or damaged parcels",
          "general: General product questions, feedback, or feature inquiries",
        ].join("\n"),
        rubric: [
          "Low urgency: casual question or suggestion",
          "Medium urgency: minor issue with workaround",
          "High urgency: broken core flow or double billing",
          "Critical urgency: outage, data loss, or security breach",
        ].join("\n"),
      },
    ],
    fewshot: [
      {
        name: "Edge vs Cloud",
        text: "How fast can we run Gemma locally on a Pixel NPU without network access?",
        classes: [
          [
            "on_device",
            [
              "Run inference offline without sending audio to servers",
              "Quantize the 270M encoder to INT4 for NPU execution",
              "Keep latency under 30ms locally on Chromebook CPU",
              "Zero network round-trip for private on-device classification",
            ].join("\n"),
          ],
          [
            "cloud",
            [
              "Batch process 10 million PDFs overnight on Vertex AI",
              "Call the 1M-context frontier model over REST API",
              "Scale multi-node TPU serving behind a load balancer",
              "Pay per-million-token pricing on hosted cloud endpoints",
            ].join("\n"),
          ],
        ],
      },
    ],
    vision: [
      {
        name: "FB Feed",
        text: "",
        adGate: true,
        criteria: [
          ["spam_or_scam", "Scam, phishing, crypto pump, get-rich-quick scheme, fake giveaway, gambling, or engagement-bait asking to comment or DM"],
          ["ad_or_promo", "Facebook Ad label, Sponsored post, See details or Shop Now button, studio product photo, discount code, brand poster selling a product or service"],
          ["politics_or_news", "National politics, government criticism, military, defense, war, weapons, border conflict, geopolitics, protests, or current affairs opinion"],
          ["relevant_tech", "Software engineering, on-device machine learning, AI models, Android, ChromeOS, Rust, Linux, developer tools, coding, or tech career"],
          ["relevant_life", "Living in Taiwan or Taipei, halal food and mosques, newborn baby care and parenting, pet cats, flights between Taipei and Dhaka, or personal finance"],
          ["unrelated_noise", "Celebrity gossip, sports drama, random memes, viral relationship stories, horoscopes, alcohol or nightlife, and generic social chatter"],
        ],
      },
      {
        name: "General",
        text: "",
        adGate: false,
        criteria: [
          ["ad_banner", "Sponsored ad, promotional poster, discount banner, or product sale"],
          ["meme_or_joke", "Internet meme, comic, joke screenshot, or viral reaction image"],
          ["code_or_ui", "Code editor, terminal output, software UI, benchmark chart, or technical diagram"],
          ["photo_life", "Personal photo, food, pets, family, travel, or everyday life scene"],
        ],
      },
    ],
  };

  const state = {
    mode: "choice",
    delegate: "gpu",
    gpuAvailable: true,
    visionAvailable: true,
    visionImageB64: null,
    loadMsByDelegate: {},
    busy: false,
    fittedHeadId: null,
    fittedHeadBytes: 0,
    tape: [],
  };

  const $ = (id) => document.getElementById(id);
  const inputText = $("input-text");
  const errataEl = $("errata-slip");
  const resultArea = $("result-area");
  const outMeta = $("out-meta");
  const btnRun = $("btn-run");
  const btnRunLabel = $("btn-run-label");
  const btnSec = $("btn-secondary");
  const teleEval = $("tele-eval");
  const telePrewarm = $("tele-prewarm");
  const teleLoad = $("tele-load");

  function showError(msg) {
    errataEl.textContent = msg;
    errataEl.hidden = false;
  }

  function clearError() {
    errataEl.hidden = true;
    errataEl.textContent = "";
  }

  function setBusy(flag, label) {
    state.busy = flag;
    btnRun.disabled = flag;
    btnSec.disabled = flag;
    $("btn-gpu").disabled = flag || !state.gpuAvailable;
    $("btn-cpu").disabled = flag;
    if (flag && label) {
      outMeta.textContent = label;
    }
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function removeIconSvg() {
    return `<svg width="12" height="12" viewBox="0 0 12 12" fill="none" aria-hidden="true"><path d="M2 2l8 8M10 2l-8 8" stroke="currentColor" stroke-width="1.5" stroke-linecap="square"/></svg>`;
  }

  function autoResize(el) {
    el.style.height = "auto";
    el.style.height = `${el.scrollHeight}px`;
  }

  function resizeAllAutoFields() {
    document.querySelectorAll("textarea.kv-val").forEach(autoResize);
  }

  // --- Row builders ---
  function addChoiceRow(key = "", desc = "", listId = "choice-list") {
    const row = document.createElement("div");
    row.className = "kv-row";
    row.innerHTML = `
      <input type="text" class="kv-key" placeholder="key" value="${escapeHtml(key)}" aria-label="Choice key" />
      <textarea class="kv-val" rows="1" placeholder="description" aria-label="Choice description">${escapeHtml(desc)}</textarea>
      <button type="button" class="icon-remove" title="Remove choice" aria-label="Remove choice">${removeIconSvg()}</button>
    `;
    const ta = row.querySelector("textarea.kv-val");
    ta.addEventListener("input", () => autoResize(ta));
    row.querySelector(".icon-remove").addEventListener("click", () => {
      if ($(listId).children.length > 2) row.remove();
    });
    $(listId).appendChild(row);
    autoResize(ta);
  }

  function setVisionImage(dataUrl, label) {
    state.visionImageB64 = dataUrl;
    $("vision-preview-img").src = dataUrl;
    $("vision-img-meta").textContent = label || "Image ready";
    $("drop-empty").hidden = true;
    $("drop-preview").hidden = false;
    $("btn-clear-img").hidden = false;
  }

  function clearVisionImage() {
    state.visionImageB64 = null;
    $("vision-preview-img").removeAttribute("src");
    $("vision-img-meta").textContent = "";
    $("drop-empty").hidden = false;
    $("drop-preview").hidden = true;
    $("btn-clear-img").hidden = true;
    $("vision-file").value = "";
  }

  function loadImageFile(file) {
    if (!file || !file.type.startsWith("image/")) {
      showError("Please provide a valid PNG, JPG, or WebP image.");
      return;
    }
    clearError();
    const reader = new FileReader();
    reader.onload = () => {
      const dataUrl = reader.result;
      const img = new Image();
      img.onload = () => {
        const kb = (file.size / 1024).toFixed(0);
        setVisionImage(dataUrl, `${img.naturalWidth}×${img.naturalHeight} · ${kb} KB`);
      };
      img.src = dataUrl;
    };
    reader.readAsDataURL(file);
  }

  function renumberRubric() {
    [...$("rubric-list").children].forEach((row, idx) => {
      row.querySelector(".rubric-idx").textContent = String(idx);
    });
  }

  function addRubricRow(text = "") {
    const row = document.createElement("div");
    row.className = "rubric-row";
    row.innerHTML = `
      <span class="rubric-idx">0</span>
      <textarea class="kv-val" rows="1" placeholder="Level description" aria-label="Rubric level">${escapeHtml(text)}</textarea>
      <button type="button" class="icon-remove" title="Remove level" aria-label="Remove level">${removeIconSvg()}</button>
    `;
    const ta = row.querySelector("textarea.kv-val");
    ta.addEventListener("input", () => autoResize(ta));
    row.querySelector(".icon-remove").addEventListener("click", () => {
      if ($("rubric-list").children.length > 2) {
        row.remove();
        renumberRubric();
      }
    });
    $("rubric-list").appendChild(row);
    renumberRubric();
    autoResize(ta);
  }

  function invalidateHead() {
    state.fittedHeadId = null;
    state.fittedHeadBytes = 0;
    $("fs-head-status").textContent = "Examples changed — click Fit Head or Evaluate.";
  }

  function addFewShotBlock(name = "", lines = "") {
    const block = document.createElement("div");
    block.className = "fs-block";
    block.innerHTML = `
      <div class="fs-head">
        <input type="text" class="kv-key" placeholder="class_name" value="${escapeHtml(name)}" aria-label="Class name" />
        <span class="mono-note">1 example per line</span>
        <button type="button" class="icon-remove" title="Remove class" aria-label="Remove class">${removeIconSvg()}</button>
      </div>
      <textarea class="text-area mono-area" rows="3" placeholder="Example sentences...">${escapeHtml(lines)}</textarea>
    `;
    block.querySelector(".kv-key").addEventListener("input", invalidateHead);
    block.querySelector("textarea").addEventListener("input", invalidateHead);
    block.querySelector(".icon-remove").addEventListener("click", () => {
      if ($("fewshot-list").children.length > 2) {
        block.remove();
        invalidateHead();
      }
    });
    $("fewshot-list").appendChild(block);
  }

  // --- Preset loader ---
  function applyPreset(mode, index) {
    const p = PRESETS[mode][index];
    if (!p) return;
    inputText.value = p.text;

    if (mode === "choice") {
      $("choice-list").innerHTML = "";
      p.criteria.forEach(([k, d]) => addChoiceRow(k, d));
    } else if (mode === "boolean") {
      $("bool-condition").value = p.condition;
      $("bool-threshold").value = String(p.threshold);
      $("bool-threshold-val").textContent = p.threshold.toFixed(2);
    } else if (mode === "score") {
      $("rubric-list").innerHTML = "";
      p.rubric.forEach((line) => addRubricRow(line));
    } else if (mode === "schema") {
      $("schema-bool").value = p.boolCondition;
      $("schema-choices").value = p.choices;
      $("schema-rubric").value = p.rubric;
    } else if (mode === "fewshot") {
      $("fewshot-list").innerHTML = "";
      p.classes.forEach(([name, lines]) => addFewShotBlock(name, lines));
      invalidateHead();
    } else if (mode === "vision") {
      $("vision-list").innerHTML = "";
      p.criteria.forEach(([k, d]) => addChoiceRow(k, d, "vision-list"));
      $("vision-text").value = p.text || "";
      if (typeof p.adGate === "boolean") {
        $("vision-ad-gate").checked = p.adGate;
      }
    }

    [...$("preset-bar").children].forEach((btn, i) => {
      btn.classList.toggle("is-selected", i === index);
    });
    requestAnimationFrame(resizeAllAutoFields);
  }

  function renderPresetBar(mode) {
    const bar = $("preset-bar");
    bar.innerHTML = "";
    (PRESETS[mode] || []).forEach((p, i) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-btn" + (i === 0 ? " is-selected" : "");
      btn.textContent = p.name;
      btn.addEventListener("click", () => applyPreset(mode, i));
      bar.appendChild(btn);
    });
  }

  function setMode(mode) {
    state.mode = mode;
    document.documentElement.setAttribute("data-mode", mode);
    const meta = MODE_META[mode];
    $("mode-title").textContent = meta.title;
    btnSec.textContent = meta.secondary;
    btnRunLabel.textContent = meta.primary;

    document.querySelectorAll(".edge-tab, .mtab").forEach((el) => {
      const active = el.dataset.mode === mode;
      el.classList.toggle("is-active", active);
      el.setAttribute("aria-selected", String(active));
    });

    Object.keys(MODE_META).forEach((m) => {
      $(`panel-${m}`).hidden = m !== mode;
    });
    $("shared-input-group").hidden = mode === "vision";

    clearError();
    if (mode === "vision" && !state.visionAvailable) {
      showError("Vision dependencies not installed. Run ./setup.sh --vision and restart the server.");
    }
    renderPresetBar(mode);
    applyPreset(mode, 0);
  }

  // --- API helper ---
  async function api(path, body) {
    const res = await fetch(path, {
      method: body ? "POST" : "GET",
      headers: body ? { "Content-Type": "application/json" } : {},
      body: body ? JSON.stringify(body) : undefined,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || `HTTP ${res.status}`);
    }
    return data;
  }

  function compactGpuName(name) {
    if (!name) return "";
    return name.replace(/^NVIDIA\s+GeForce\s+/i, "").replace(/^NVIDIA\s+/i, "").trim();
  }

  function syncDelegateUI(delegate, backendLabel) {
    if (!delegate) return;
    state.delegate = delegate;
    $("btn-gpu").classList.toggle("is-active", delegate === "gpu");
    $("btn-cpu").classList.toggle("is-active", delegate === "cpu");
    if (backendLabel) {
      $("foot-backend").textContent = backendLabel;
    }
    if (state.loadMsByDelegate[delegate] != null) {
      teleLoad.textContent = `${state.loadMsByDelegate[delegate].toFixed(0)} ms`;
    }
  }

  function updateStatusUI(s) {
    if (s.load_ms_by_delegate) {
      state.loadMsByDelegate = s.load_ms_by_delegate;
    }
    state.gpuAvailable = s.gpu_available !== false && (s.available_delegates || ["gpu", "cpu"]).includes("gpu");
    if (typeof s.vision_available === "boolean") {
      state.visionAvailable = s.vision_available;
    }
    const gpuBtn = $("btn-gpu");
    gpuBtn.disabled = state.busy || !state.gpuAvailable;
    gpuBtn.classList.toggle("is-unavailable", !state.gpuAvailable);
    gpuBtn.title = state.gpuAvailable
      ? `Use GPU (${s.gpu_name || "WebGPU"})`
      : `GPU unavailable on this machine (${s.gpu_reason || "CPU-only mode"})`;
    const shortGpu = state.gpuAvailable ? compactGpuName(s.gpu_name) : "";
    $("gpu-hw").textContent = shortGpu ? ` · ${shortGpu}` : "";
    $("foot-model").textContent = `${s.model_name} (${s.model_size_mb} MB)`;
    syncDelegateUI(s.delegate, s.backend_label);
    if (typeof s.load_ms === "number") {
      teleLoad.textContent = `${s.load_ms.toFixed(0)} ms`;
    }
  }

  function pushTape(delegate, mode, ms, summary) {
    state.tape.unshift({ delegate, mode, ms, summary });
    if (state.tape.length > 5) state.tape.pop();
    const box = $("tape-rows");
    if (!state.tape.length) {
      box.innerHTML = `<div class="tape-empty">Switch GPU / CPU above and re-run to compare latencies here.</div>`;
      return;
    }
    box.innerHTML = state.tape
      .map(
        (r) => `
      <div class="tape-row">
        <span class="tape-del">${escapeHtml(r.delegate)}</span>
        <span>${escapeHtml(r.mode)}</span>
        <span class="tape-ms">${r.ms.toFixed(1)} ms</span>
        <span class="tape-out">${escapeHtml(r.summary)}</span>
      </div>`
      )
      .join("");
  }

  // --- Result renderers ---
  function renderProbRows(entries, winKey, { thresholdPct = null, ranked = true } = {}) {
    return `<div class="prob-list">${entries
      .map(([label, prob], idx) => {
        const pct = Math.max(0, Math.min(100, prob * 100));
        const isWin = winKey !== null ? label === winKey : idx === 0;
        const prefix = ranked ? `${String(idx + 1).padStart(2, "0")} · ` : "";
        const pin =
          thresholdPct !== null
            ? `<div class="threshold-pin" style="left:${thresholdPct}%" title="Threshold ${thresholdPct.toFixed(0)}%"></div>`
            : "";
        return `
        <div class="prob-row">
          <div class="prob-head">
            <span class="prob-name">${prefix}${escapeHtml(label)}</span>
            <span class="prob-val">${pct.toFixed(1)}% (${prob.toFixed(3)})</span>
          </div>
          <div class="prob-track">
            <div class="prob-fill ${isWin ? "is-win" : ""}" style="width:${pct.toFixed(2)}%"></div>
            ${pin}
          </div>
        </div>`;
      })
      .join("")}</div>`;
  }

  function renderVisionResult(data) {
    const entries = Object.entries(data.probabilities);
    const gate = data.ad_gate;
    if (gate) {
      const flagged = gate.is_ad;
      const headline = flagged ? "AD / PROMO" : data.selected_key;
      const chipPct = flagged ? gate.p_ad * 100 : (data.probabilities[data.selected_key] ?? 0) * 100;
      const sub = flagged
        ? `Stage 1 ad gate triggered (${(gate.p_ad * 100).toFixed(1)}% ad) · Topic: ${data.topic_selected_key}`
        : `Stage 1 organic (${(gate.p_organic * 100).toFixed(1)}%) · Confidence ${data.confidence.toFixed(3)}`;
      resultArea.innerHTML = `
        <div class="verdict-box">
          <div>
            <div class="verdict-main">${escapeHtml(headline)}</div>
            <div class="verdict-sub">${escapeHtml(sub)}</div>
          </div>
          <div class="verdict-chip">${chipPct.toFixed(1)}%</div>
        </div>
        <div class="schema-stack">
          <div class="schema-part">
            <div class="schema-part-head">
              <strong>STAGE 1 · AD GATE</strong>
              <span>${flagged ? "AD / PROMO" : "ORGANIC"}</span>
            </div>
            ${renderProbRows([["ad_or_promo", gate.p_ad], ["organic_post", gate.p_organic]], flagged ? "ad_or_promo" : "organic_post", { thresholdPct: 50, ranked: false })}
          </div>
          <div class="schema-part">
            <div class="schema-part-head">
              <strong>STAGE 2 · TOPIC</strong>
              <span>${escapeHtml(data.topic_selected_key || data.selected_key)}</span>
            </div>
            ${renderProbRows(entries, data.topic_selected_key || data.selected_key, { ranked: true })}
          </div>
        </div>
      `;
      return;
    }
    renderChoiceResult(data);
  }

  function renderChoiceResult(data) {
    const winProb = data.probabilities[data.selected_key] ?? 0;
    const entries = Object.entries(data.probabilities);
    const extra = data.size_bytes ? ` · Head ${(data.size_bytes / 1024).toFixed(1)} KB` : "";
    resultArea.innerHTML = `
      <div class="verdict-box">
        <div>
          <div class="verdict-main">${escapeHtml(data.selected_key)}</div>
          <div class="verdict-sub">Confidence ${data.confidence.toFixed(3)}${extra}</div>
        </div>
        <div class="verdict-chip">${(winProb * 100).toFixed(1)}%</div>
      </div>
      ${renderProbRows(entries, data.selected_key, { ranked: true })}
    `;
  }

  function renderBooleanResult(data) {
    const pTrue = data.probability_true;
    const pFalse = Math.max(0, 1 - pTrue);
    const label = data.value ? "TRUE" : "FALSE";
    const threshPct = data.threshold * 100;
    resultArea.innerHTML = `
      <div class="verdict-box">
        <div>
          <div class="verdict-main">${label}</div>
          <div class="verdict-sub">Threshold ${data.threshold.toFixed(2)} · Confidence ${data.confidence.toFixed(3)}</div>
        </div>
        <div class="verdict-chip ${data.value ? "" : "is-false"}">${(pTrue * 100).toFixed(1)}%</div>
      </div>
      ${renderProbRows(
        [
          ["True", pTrue],
          ["False", pFalse],
        ],
        data.value ? "True" : "False",
        { thresholdPct: threshPct, ranked: false }
      )}
    `;
  }

  function renderScoreResult(data) {
    const entries = data.probabilities.map((p, i) => [
      `L${i}: ${data.rubric[i] || ""}`,
      p,
    ]);
    let bestIdx = 0;
    data.probabilities.forEach((p, i) => {
      if (p > data.probabilities[bestIdx]) bestIdx = i;
    });
    resultArea.innerHTML = `
      <div class="verdict-box">
        <div>
          <div class="verdict-main">${data.expected_score.toFixed(2)} / ${data.max_score}</div>
          <div class="verdict-sub">Expected score · Confidence ${data.confidence.toFixed(3)}</div>
        </div>
        <div class="verdict-chip">L${bestIdx}</div>
      </div>
      ${renderProbRows(entries, entries[bestIdx]?.[0] ?? null, { ranked: false })}
    `;
  }

  function renderSchemaResult(data) {
    const parts = [];
    const r = data.results;
    if (r.boolean) {
      parts.push(`
        <div class="schema-part">
          <div class="schema-part-head">
            <strong>BOOLEAN</strong>
            <span>${r.boolean.value ? "TRUE" : "FALSE"} · ${(r.boolean.probability_true * 100).toFixed(1)}%</span>
          </div>
          ${renderProbRows([["True", r.boolean.probability_true]], r.boolean.value ? "True" : null, { thresholdPct: r.boolean.threshold * 100, ranked: false })}
        </div>`);
    }
    if (r.choice) {
      const entries = Object.entries(r.choice.probabilities);
      parts.push(`
        <div class="schema-part">
          <div class="schema-part-head">
            <strong>CHOICE → ${escapeHtml(r.choice.selected_key)}</strong>
            <span>${((r.choice.probabilities[r.choice.selected_key] || 0) * 100).toFixed(1)}%</span>
          </div>
          ${renderProbRows(entries, r.choice.selected_key, { ranked: true })}
        </div>`);
    }
    if (r.score) {
      const entries = r.score.probabilities.map((p, i) => [`L${i}`, p]);
      let bestIdx = 0;
      r.score.probabilities.forEach((p, i) => {
        if (p > r.score.probabilities[bestIdx]) bestIdx = i;
      });
      parts.push(`
        <div class="schema-part">
          <div class="schema-part-head">
            <strong>RUBRIC SCORE</strong>
            <span>${r.score.expected_score.toFixed(2)} / ${r.score.max_score}</span>
          </div>
          ${renderProbRows(entries, `L${bestIdx}`, { ranked: false })}
        </div>`);
    }
    resultArea.innerHTML = `<div class="schema-stack">${parts.join("")}</div>`;
  }

  // --- Payload collectors ---
  function readChoiceCriteria(listId = "choice-list") {
    const out = {};
    [...$(listId).children].forEach((row) => {
      const k = row.querySelector(".kv-key").value.trim();
      const v = row.querySelector(".kv-val").value.trim();
      if (k && v) out[k] = v;
    });
    return out;
  }

  function readRubric() {
    return [...$("rubric-list").children]
      .map((row) => row.querySelector(".kv-val").value.trim())
      .filter(Boolean);
  }

  function readSchemaPayload(prewarmOnly = false) {
    const choice_criteria = {};
    $("schema-choices")
      .value.split("\n")
      .forEach((line) => {
        const idx = line.indexOf(":");
        if (idx > 0) {
          const k = line.slice(0, idx).trim();
          const v = line.slice(idx + 1).trim();
          if (k && v) choice_criteria[k] = v;
        }
      });
    const score_rubric = $("schema-rubric")
      .value.split("\n")
      .map((s) => s.trim())
      .filter(Boolean);
    return {
      text: inputText.value,
      boolean_condition: $("schema-bool").value,
      choice_criteria,
      score_rubric,
      normalize_prior: true,
      prewarm_only: prewarmOnly,
    };
  }

  function readFewShotExamples() {
    const examples = {};
    [...$("fewshot-list").children].forEach((block) => {
      const k = block.querySelector(".kv-key").value.trim();
      const exs = block
        .querySelector("textarea")
        .value.split("\n")
        .map((s) => s.trim())
        .filter(Boolean);
      if (k && exs.length) examples[k] = exs;
    });
    return examples;
  }

  // --- Actions ---
  async function runEvaluate() {
    clearError();
    setBusy(true, "Evaluating...");
    try {
      let data;
      if (state.mode === "choice") {
        data = await api("/api/choice", {
          text: inputText.value,
          criteria: readChoiceCriteria(),
          normalize_prior: $("choice-prior").checked,
          temperature: Number($("choice-temp").value) || 0,
          delegate: state.delegate,
        });
        renderChoiceResult(data);
        pushTape(
          data.delegate,
          "choice",
          data.eval_ms,
          `${data.selected_key} (${((data.probabilities[data.selected_key] || 0) * 100).toFixed(1)}%)`
        );
      } else if (state.mode === "boolean") {
        data = await api("/api/boolean", {
          text: inputText.value,
          condition: $("bool-condition").value,
          threshold: Number($("bool-threshold").value),
          normalize_prior: $("bool-prior").checked,
          delegate: state.delegate,
        });
        renderBooleanResult(data);
        pushTape(
          data.delegate,
          "bool",
          data.eval_ms,
          `${data.value ? "TRUE" : "FALSE"} (${(data.probability_true * 100).toFixed(1)}%)`
        );
      } else if (state.mode === "score") {
        data = await api("/api/score", {
          text: inputText.value,
          rubric: readRubric(),
          delegate: state.delegate,
        });
        renderScoreResult(data);
        pushTape(
          data.delegate,
          "score",
          data.eval_ms,
          `${data.expected_score.toFixed(2)} / ${data.max_score}`
        );
      } else if (state.mode === "schema") {
        data = await api("/api/schema", { ...readSchemaPayload(false), delegate: state.delegate });
        renderSchemaResult(data);
        const parts = [];
        if (data.results.boolean) parts.push(data.results.boolean.value ? "T" : "F");
        if (data.results.choice) parts.push(data.results.choice.selected_key);
        if (data.results.score) parts.push(`${data.results.score.expected_score.toFixed(1)}/${data.results.score.max_score}`);
        pushTape(data.delegate, "schema", data.eval_ms, parts.join(" · "));
      } else if (state.mode === "fewshot") {
        data = await api("/api/fewshot/eval", {
          text: inputText.value,
          head_id: state.fittedHeadId,
          examples: state.fittedHeadId ? null : readFewShotExamples(),
          temperature: Number($("fs-temp").value) || 0,
          delegate: state.delegate,
        });
        state.fittedHeadId = data.head_id;
        state.fittedHeadBytes = data.size_bytes;
        $("fs-head-status").textContent = `Head cached: ${(data.size_bytes / 1024).toFixed(1)} KB${data.fit_ms ? ` (fit ${data.fit_ms.toFixed(1)} ms)` : ""}`;
        renderChoiceResult(data);
        pushTape(
          data.delegate,
          "fewshot",
          data.eval_ms,
          `${data.selected_key} (${((data.probabilities[data.selected_key] || 0) * 100).toFixed(1)}%)`
        );
      } else if (state.mode === "vision") {
        outMeta.textContent = "Loading / encoding image...";
        data = await api("/api/vision", {
          image_b64: state.visionImageB64,
          text: $("vision-text").value,
          criteria: readChoiceCriteria("vision-list"),
          normalize_prior: $("vision-prior").checked,
          ad_gate: $("vision-ad-gate").checked,
          temperature: Number($("vision-temp").value) || 0,
          delegate: state.delegate,
        });
        if (typeof data.prewarm_ms === "number") {
          telePrewarm.textContent = `${data.prewarm_ms.toFixed(1)} ms`;
        }
        renderVisionResult(data);
        const topPct = data.ad_gate?.is_ad
          ? data.ad_gate.p_ad * 100
          : (data.probabilities[data.selected_key] || 0) * 100;
        pushTape(
          data.delegate,
          "vision",
          data.eval_ms,
          `${data.selected_key} (${topPct.toFixed(1)}%)`
        );
      }

      syncDelegateUI(data.delegate, data.backend_label);
      teleEval.textContent = `${data.eval_ms.toFixed(1)} ms`;
      outMeta.textContent = `${data.delegate.toUpperCase()} · ${data.eval_ms.toFixed(1)} ms`;
    } catch (err) {
      showError(err.message);
      outMeta.textContent = "Errata";
    } finally {
      setBusy(false);
    }
  }

  async function runSecondary() {
    clearError();
    if (state.mode === "score") {
      applyPreset("score", 0);
      outMeta.textContent = "Preset restored";
      return;
    }

    setBusy(true, state.mode === "fewshot" ? "Fitting head..." : "Prewarming...");
    try {
      if (state.mode === "choice") {
        const data = await api("/api/choice", {
          criteria: readChoiceCriteria(),
          normalize_prior: $("choice-prior").checked,
          temperature: Number($("choice-temp").value) || 0,
          prewarm_only: true,
          delegate: state.delegate,
        });
        syncDelegateUI(data.delegate, data.backend_label);
        telePrewarm.textContent = `${data.prewarm_ms.toFixed(1)} ms`;
        outMeta.textContent = `${data.delegate.toUpperCase()} prewarmed ${data.classes.length} classes in ${data.prewarm_ms.toFixed(1)} ms`;
      } else if (state.mode === "boolean") {
        const data = await api("/api/boolean", {
          condition: $("bool-condition").value,
          threshold: Number($("bool-threshold").value),
          normalize_prior: $("bool-prior").checked,
          prewarm_only: true,
          delegate: state.delegate,
        });
        syncDelegateUI(data.delegate, data.backend_label);
        telePrewarm.textContent = `${data.prewarm_ms.toFixed(1)} ms`;
        outMeta.textContent = `${data.delegate.toUpperCase()} prewarmed in ${data.prewarm_ms.toFixed(1)} ms`;
      } else if (state.mode === "schema") {
        const data = await api("/api/schema", { ...readSchemaPayload(true), delegate: state.delegate });
        syncDelegateUI(data.delegate, data.backend_label);
        telePrewarm.textContent = `${data.prewarm_ms.toFixed(1)} ms`;
        outMeta.textContent = `${data.delegate.toUpperCase()} prewarmed schema in ${data.prewarm_ms.toFixed(1)} ms`;
      } else if (state.mode === "fewshot") {
        const data = await api("/api/fewshot/fit", {
          examples: readFewShotExamples(),
          temperature: Number($("fs-temp").value) || 0,
          delegate: state.delegate,
        });
        syncDelegateUI(data.delegate, data.backend_label);
        state.fittedHeadId = data.head_id;
        state.fittedHeadBytes = data.size_bytes;
        telePrewarm.textContent = `${data.fit_ms.toFixed(1)} ms`;
        $("fs-head-status").textContent = `Fitted ${(data.size_bytes / 1024).toFixed(1)} KB head in ${data.fit_ms.toFixed(1)} ms`;
        outMeta.textContent = `${data.delegate.toUpperCase()} fitted in ${data.fit_ms.toFixed(1)} ms`;
      } else if (state.mode === "vision") {
        const data = await api("/api/vision", {
          criteria: readChoiceCriteria("vision-list"),
          normalize_prior: $("vision-prior").checked,
          temperature: Number($("vision-temp").value) || 0,
          prewarm_only: true,
          delegate: state.delegate,
        });
        syncDelegateUI(data.delegate, data.backend_label);
        telePrewarm.textContent = `${data.prewarm_ms.toFixed(1)} ms`;
        outMeta.textContent = `${data.delegate.toUpperCase()} prewarmed ${data.classes.length} vision classes in ${data.prewarm_ms.toFixed(1)} ms`;
      }
    } catch (err) {
      showError(err.message);
      outMeta.textContent = "Errata";
    } finally {
      setBusy(false);
    }
  }

  async function switchDelegate(target) {
    if (state.busy || target === state.delegate) return;
    if (target === "gpu" && !state.gpuAvailable) return;
    clearError();
    setBusy(true, `Switching to ${target.toUpperCase()}...`);
    try {
      const s = await api("/api/delegate", { delegate: target });
      updateStatusUI(s);
      outMeta.textContent = `${s.delegate.toUpperCase()} ready`;
    } catch (err) {
      showError(err.message);
      outMeta.textContent = "Switch failed";
    } finally {
      setBusy(false);
    }
  }

  // --- Event wiring ---
  document.querySelectorAll(".edge-tab, .mtab").forEach((el) => {
    el.addEventListener("click", () => setMode(el.dataset.mode));
  });

  $("btn-gpu").addEventListener("click", () => switchDelegate("gpu"));
  $("btn-cpu").addEventListener("click", () => switchDelegate("cpu"));
  btnRun.addEventListener("click", runEvaluate);
  btnSec.addEventListener("click", runSecondary);
  $("btn-add-choice").addEventListener("click", () => addChoiceRow("", "", "choice-list"));
  $("btn-add-vision").addEventListener("click", () => addChoiceRow("", "", "vision-list"));
  $("btn-add-rubric").addEventListener("click", () => addRubricRow(""));
  $("btn-add-fs").addEventListener("click", () => {
    addFewShotBlock("", "");
    invalidateHead();
  });

  // Vision drop / paste / file picker
  const dropZone = $("drop-zone");
  const visionFile = $("vision-file");
  dropZone.addEventListener("click", () => visionFile.click());
  dropZone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      visionFile.click();
    }
  });
  visionFile.addEventListener("change", (e) => {
    if (e.target.files?.[0]) loadImageFile(e.target.files[0]);
  });
  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("is-dragover");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("is-dragover"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("is-dragover");
    if (e.dataTransfer?.files?.[0]) loadImageFile(e.dataTransfer.files[0]);
  });
  $("btn-clear-img").addEventListener("click", (e) => {
    e.stopPropagation();
    clearVisionImage();
  });
  document.addEventListener("paste", (e) => {
    if (state.mode !== "vision") return;
    const items = e.clipboardData?.items || [];
    for (const item of items) {
      if (item.type.startsWith("image/")) {
        e.preventDefault();
        loadImageFile(item.getAsFile());
        return;
      }
    }
  });
  $("btn-clear-tape").addEventListener("click", () => {
    state.tape = [];
    $("tape-rows").innerHTML = `<div class="tape-empty">Switch GPU / CPU above and re-run to compare latencies here.</div>`;
  });
  $("bool-threshold").addEventListener("input", (e) => {
    $("bool-threshold-val").textContent = Number(e.target.value).toFixed(2);
  });

  window.addEventListener("resize", resizeAllAutoFields);

  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter" && !state.busy) {
      e.preventDefault();
      runEvaluate();
    }
  });

  // --- Boot ---
  async function init() {
    setMode("choice");
    setBusy(true, "Starting...");
    try {
      const s = await api("/api/status");
      updateStatusUI(s);
      outMeta.textContent = `Warming ${s.delegate.toUpperCase()}...`;
      const pw = await api("/api/choice", {
        criteria: readChoiceCriteria(),
        normalize_prior: $("choice-prior").checked,
        temperature: Number($("choice-temp").value) || 0,
        prewarm_only: true,
        delegate: state.delegate,
      });
      if (typeof pw.prewarm_ms === "number") {
        telePrewarm.textContent = `${pw.prewarm_ms.toFixed(1)} ms`;
      }
      setBusy(false);
      await runEvaluate();
    } catch (err) {
      setBusy(false);
      showError(`Cannot reach local DecisionMaker API: ${err.message}`);
    }
  }

  init();
})();
