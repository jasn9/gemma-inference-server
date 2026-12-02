/* Gemma Inference Lab — Client logic for SSE streaming, token inspection,
   continuous batching visualization, and KV cache latency benchmarking. */

(() => {
  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  let activeAbortController = null;
  let streamedTokens = [];
  let selectedTokenIdx = -1;

  /* ---------- Tab navigation ---------- */
  $$(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      $$(".tab-btn").forEach((b) => {
        b.classList.toggle("active", b === btn);
        b.setAttribute("aria-selected", String(b === btn));
      });
      $$(".tab-panel").forEach((p) => {
        p.classList.toggle("active", p.id === `panel-${target}`);
      });
    });
  });

  /* ---------- Quick prompt chips ---------- */
  $$(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      $("#prompt-input").value = chip.dataset.prompt;
    });
  });

  /* ---------- Range slider readouts ---------- */
  const bindSlider = (inputId, outputId, fmt) => {
    const input = $(inputId);
    const out = $(outputId);
    const update = () => {
      out.textContent = fmt(Number(input.value));
    };
    input.addEventListener("input", update);
    update();
  };

  bindSlider("#ctrl-temp", "#val-temp", (v) => v.toFixed(2));
  bindSlider("#ctrl-top-p", "#val-top-p", (v) => v.toFixed(2));
  bindSlider("#ctrl-top-k", "#val-top-k", (v) => String(v));
  bindSlider("#ctrl-max-tokens", "#val-max-tokens", (v) => String(v));

  /* ---------- Engine metadata & live header polling ---------- */
  function formatParams(n) {
    if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
    if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
    if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
    return String(n);
  }

  async function pollMetrics() {
    try {
      const res = await fetch("/v1/engine/metrics");
      if (!res.ok) return;
      const data = await res.json();
      const m = data.model;
      const s = data.scheduler;

      $("#model-subtitle").textContent = `${m.name} · ${m.num_layers}L · GQA ${m.num_attention_heads}Q/${m.num_kv_heads}KV · ${m.device}`;
      $("#hdr-batch").textContent = `${s.active_batch_size}/${s.max_batch_size}`;
      $("#hdr-queue").textContent = String(s.queue_depth);
      $("#hdr-kv").textContent = `${data.kv_cache.used_kb.toFixed(1)} KB`;

      $("#spec-name").textContent = m.name;
      $("#spec-mode").textContent = m.mode;
      $("#spec-params").textContent = formatParams(m.parameter_count);
      $("#spec-layers").textContent = `${m.num_layers} layers · ${m.hidden_size}d`;
      $("#spec-heads").textContent = `${m.num_attention_heads}Q / ${m.num_kv_heads}KV (${m.head_dim}d)`;
      $("#spec-device").textContent = `${m.device} · ${m.dtype}`;
      $("#b-max-slots").textContent = `${s.max_batch_size} slots`;
    } catch {
      // Server temporarily busy
    }
  }

  pollMetrics();
  setInterval(pollMetrics, 1500);

  /* ---------- Gemma Chat Template Inspector ---------- */
  $("#btn-inspect-tokens").addEventListener("click", async () => {
    const prompt = $("#prompt-input").value.trim();
    if (!prompt) return;
    const panel = $("#template-panel");
    const res = await fetch("/v1/debug/tokenize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ messages: [{ role: "user", content: prompt }] }),
    });
    if (!res.ok) return;
    const data = await res.json();
    panel.classList.remove("hidden");
    $("#template-token-count").textContent = `${data.token_count} prompt tokens`;
    $("#template-raw").textContent = data.formatted_prompt;

    const ribbon = $("#template-tokens");
    ribbon.innerHTML = "";
    data.tokens.forEach((t) => {
      const chip = document.createElement("span");
      const isSpecial = t.text.startsWith("<") && t.text.endsWith(">");
      chip.className = `tok-chip${isSpecial ? " special" : ""}`;
      const printable = t.text === "\n" ? "\\n" : t.text.replace(/ /g, "·");
      chip.innerHTML = `<span>${escapeHtml(printable)}</span><span class="tok-id">${t.id}</span>`;
      ribbon.appendChild(chip);
    });
  });

  /* ---------- Token Probability Inspector ---------- */
  function showTokenInspector(idx) {
    const detail = streamedTokens[idx];
    if (!detail) return;
    selectedTokenIdx = idx;

    $$("#output-stream .gen-token").forEach((el, i) => {
      el.classList.toggle("selected", i === idx);
    });

    const box = $("#token-inspector");
    box.classList.remove("hidden");
    const badge = $("#insp-phase");
    badge.textContent = (detail.phase || "decode").toUpperCase();
    badge.className = `inspector-badge${detail.phase === "prefill" ? " prefill" : ""}`;

    $("#insp-token").textContent = JSON.stringify(detail.text);
    $("#insp-meta").textContent = `id=${detail.token_id} · ${(detail.prob * 100).toFixed(1)}% · ${detail.step_ms} ms`;

    const bars = $("#insp-candidates");
    bars.innerHTML = "";
    (detail.top_candidates || []).forEach((c) => {
      const pct = Math.max(0, Math.min(100, c.prob * 100));
      const row = document.createElement("div");
      row.className = "cand-row";
      row.innerHTML = `
        <span class="cand-label" title="${escapeHtml(c.token)}">${escapeHtml(JSON.stringify(c.token))}</span>
        <div class="cand-track"><div class="cand-fill" style="width:${pct.toFixed(1)}%"></div></div>
        <span class="cand-pct">${pct.toFixed(1)}%</span>
      `;
      bars.appendChild(row);
    });
  }

  $("#btn-close-inspector").addEventListener("click", () => {
    $("#token-inspector").classList.add("hidden");
    $$("#output-stream .gen-token.selected").forEach((el) => el.classList.remove("selected"));
    selectedTokenIdx = -1;
  });

  function appendTokenSpan(detail) {
    const streamEl = $("#output-stream");
    const idx = streamedTokens.length;
    streamedTokens.push(detail);

    const span = document.createElement("span");
    span.className = `gen-token ${detail.phase || "decode"}`;
    span.textContent = detail.text;
    span.title = `${detail.phase} · prob ${(detail.prob * 100).toFixed(1)}% · ${detail.step_ms} ms`;
    span.addEventListener("click", () => showTokenInspector(idx));
    streamEl.appendChild(span);
  }

  function updateRequestMetrics(metrics) {
    if (!metrics) return;
    $("#m-ttft").textContent = `${metrics.ttft_ms} ms`;
    $("#m-itl").textContent = `${metrics.avg_itl_ms} ms`;
    $("#m-tps").textContent = `${metrics.tokens_per_sec} tok/s`;
    $("#m-tokens").textContent = `${metrics.prompt_tokens} / ${metrics.completion_tokens}`;
    $("#m-total").textContent = `${metrics.total_ms} ms`;
  }

  /* ---------- Generate (Streaming SSE or Non-Streaming) ---------- */
  async function runGeneration() {
    const prompt = $("#prompt-input").value.trim();
    if (!prompt) return;

    if (activeAbortController) {
      activeAbortController.abort();
    }
    activeAbortController = new AbortController();

    const streamEl = $("#output-stream");
    streamEl.innerHTML = "";
    streamedTokens = [];
    selectedTokenIdx = -1;
    $("#token-inspector").classList.add("hidden");

    const useStream = $("#ctrl-stream").checked;
    const payload = {
      model: $("#spec-name").textContent || "tiny-gemma-from-scratch",
      messages: [{ role: "user", content: prompt }],
      temperature: Number($("#ctrl-temp").value),
      top_p: Number($("#ctrl-top-p").value),
      top_k: Number($("#ctrl-top-k").value),
      max_tokens: Number($("#ctrl-max-tokens").value),
      use_kv_cache: $("#ctrl-kv-cache").checked,
      stream: useStream,
      include_token_details: true,
    };

    $("#btn-generate").disabled = true;
    $("#btn-stop").disabled = false;
    $("#stream-state").textContent = useStream ? "Streaming SSE…" : "Running request…";

    try {
      const res = await fetch("/v1/chat/completions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: activeAbortController.signal,
      });

      if (!res.ok) {
        streamEl.textContent = `HTTP ${res.status}: ${await res.text()}`;
        return;
      }

      if (!useStream) {
        const data = await res.json();
        (data.token_details || []).forEach(appendTokenSpan);
        if (!streamedTokens.length) {
          streamEl.textContent = data.choices?.[0]?.message?.content || "";
        }
        updateRequestMetrics(data.inference_metrics);
        $("#stream-state").textContent = "Completed";
        pollMetrics();
        return;
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const lines = buffer.split("\n");
        buffer = lines.pop() || "";

        for (const line of lines) {
          if (!line.startsWith("data: ")) continue;
          const raw = line.slice(6).trim();
          if (!raw || raw === "[DONE]") continue;
          const chunk = JSON.parse(raw);

          if (chunk.token_detail) {
            appendTokenSpan(chunk.token_detail);
          } else {
            const delta = chunk.choices?.[0]?.delta?.content;
            if (delta) {
              appendTokenSpan({
                token_id: -1,
                text: delta,
                prob: 1,
                step_ms: 0,
                phase: streamedTokens.length === 0 ? "prefill" : "decode",
                top_candidates: [],
              });
            }
          }

          if (chunk.inference_metrics) {
            updateRequestMetrics(chunk.inference_metrics);
          }
        }
      }
      $("#stream-state").textContent = "Completed (SSE [DONE])";
      pollMetrics();
    } catch (err) {
      if (err.name === "AbortError") {
        $("#stream-state").textContent = "Cancelled";
      } else {
        $("#stream-state").textContent = `Error: ${err.message}`;
      }
    } finally {
      $("#btn-generate").disabled = false;
      $("#btn-stop").disabled = true;
      activeAbortController = null;
    }
  }

  $("#btn-generate").addEventListener("click", runGeneration);
  $("#btn-stop").addEventListener("click", () => {
    if (activeAbortController) activeAbortController.abort();
  });

  $("#prompt-input").addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      runGeneration();
    }
  });

  /* ---------- Continuous Batching Simulator ---------- */
  $("#btn-run-batch").addEventListener("click", async () => {
    const btn = $("#btn-run-batch");
    const concurrency = Number($("#batch-concurrency").value);
    btn.disabled = true;
    btn.textContent = "Running Burst…";

    try {
      const res = await fetch("/v1/benchmark/batch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ concurrency, temperature: 0.2 }),
      });
      const data = await res.json();

      $("#b-max-slots").textContent = `${data.max_batch_size} slots`;
      $("#b-wall").textContent = `${data.wall_time_ms} ms`;
      $("#b-tokens").textContent = `${data.total_completion_tokens} tok`;
      $("#b-tps").textContent = `${data.aggregate_tokens_per_sec} tok/s`;

      const gantt = $("#batch-gantt");
      gantt.innerHTML = "";
      const maxEnd = Math.max(data.wall_time_ms, 1);

      data.requests.forEach((r) => {
        const waitPct = (r.admitted_offset_ms / maxEnd) * 100;
        const prefillStart = waitPct;
        const prefillW = Math.max(((r.first_token_offset_ms - r.admitted_offset_ms) / maxEnd) * 100, 1.5);
        const decodeStart = Math.min(prefillStart + prefillW, 100);
        const decodeW = Math.max(((r.finished_offset_ms - r.first_token_offset_ms) / maxEnd) * 100, 1.5);

        const row = document.createElement("div");
        row.className = "gantt-row";
        row.title = `${r.prompt}\nQueued: ${r.admitted_offset_ms}ms | TTFT: ${r.metrics.ttft_ms}ms | Total: ${r.finished_offset_ms}ms`;
        row.innerHTML = `
          <span class="gantt-id">${escapeHtml(r.request_id)}</span>
          <div class="gantt-track">
            ${waitPct > 0.3 ? `<div class="gantt-seg wait" style="left:0;width:${waitPct.toFixed(1)}%"></div>` : ""}
            <div class="gantt-seg prefill" style="left:${prefillStart.toFixed(1)}%;width:${prefillW.toFixed(1)}%"></div>
            <div class="gantt-seg decode" style="left:${decodeStart.toFixed(1)}%;width:${Math.min(decodeW, 100 - decodeStart).toFixed(1)}%"></div>
          </div>
          <span class="gantt-meta">${r.metrics.completion_tokens} tok · ${Math.round(r.finished_offset_ms)}ms</span>
        `;
        gantt.appendChild(row);
      });

      const tbody = $("#batch-trace-body");
      tbody.innerHTML = "";
      data.scheduler_trace.forEach((s) => {
        const tr = document.createElement("tr");
        tr.innerHTML = `
          <td>#${s.step_id}</td>
          <td><span class="phase-tag ${s.phase}">${s.phase}</span></td>
          <td>${s.batch_size}/${data.max_batch_size}</td>
          <td>${escapeHtml(s.request_ids.join(", "))}</td>
          <td>${s.queue_depth}</td>
          <td>${s.duration_ms} ms</td>
        `;
        tbody.appendChild(tr);
      });
      pollMetrics();
    } finally {
      btn.disabled = false;
      btn.textContent = "Launch Concurrent Burst";
    }
  });

  /* ---------- KV Cache Scaling Lab ---------- */
  $("#btn-run-kv").addEventListener("click", async () => {
    const btn = $("#btn-run-kv");
    const prompt = $("#kv-prompt").value.trim() || "Explain how the KV cache works in LLM inference.";
    const numTokens = Number($("#kv-tokens").value);
    btn.disabled = true;
    btn.textContent = "Benchmarking…";

    try {
      const res = await fetch("/v1/benchmark/kv-cache", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt, num_tokens: numTokens }),
      });
      const data = await res.json();

      $("#kv-on-ms").textContent = `${data.cached_total_ms} ms`;
      $("#kv-off-ms").textContent = `${data.uncached_total_ms} ms`;
      $("#kv-speedup").textContent = `${data.speedup}x faster`;
      $("#kv-match").textContent = data.outputs_match ? "Exact Match" : "Diverged";
      $("#kv-mem").textContent = `${data.kv_cache.used_kb} KB`;

      $("#kv-formula-box").classList.remove("hidden");
      $("#kv-formula-text").textContent = `${data.kv_cache.formula} = ${data.kv_cache.used_bytes.toLocaleString()} bytes (${data.kv_cache.used_kb} KB)`;

      renderKVChart(data.cached_step_ms, data.uncached_step_ms);
    } finally {
      btn.disabled = false;
      btn.textContent = "Run KV Benchmark";
    }
  });

  function renderKVChart(cachedMs, uncachedMs) {
    const W = 760;
    const H = 260;
    const pad = { top: 24, right: 24, bottom: 38, left: 54 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const n = Math.max(cachedMs.length, uncachedMs.length, 2);
    const maxY = Math.max(...cachedMs, ...uncachedMs, 0.5) * 1.15;

    const xAt = (i) => pad.left + (i / (n - 1)) * plotW;
    const yAt = (v) => pad.top + plotH - (v / maxY) * plotH;

    const toPath = (arr) =>
      arr.map((v, i) => `${i === 0 ? "M" : "L"}${xAt(i).toFixed(1)},${yAt(v).toFixed(1)}`).join(" ");

    const yTicks = 4;
    let gridSvg = "";
    for (let i = 0; i <= yTicks; i++) {
      const val = (maxY / yTicks) * i;
      const y = yAt(val);
      gridSvg += `
        <line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="#e5e2d8" stroke-dasharray="3,3" />
        <text x="${pad.left - 8}" y="${y + 4}" text-anchor="end" font-size="11" font-family="IBM Plex Mono" fill="#7e848d">${val.toFixed(1)}</text>
      `;
    }

    const svg = `
      <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Per-token decode latency with and without KV cache">
        ${gridSvg}
        <line x1="${pad.left}" y1="${pad.top + plotH}" x2="${W - pad.right}" y2="${pad.top + plotH}" stroke="#cbc6b8" />
        <line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${pad.top + plotH}" stroke="#cbc6b8" />

        <path d="${toPath(uncachedMs)}" fill="none" stroke="#c24926" stroke-width="2.4" />
        <path d="${toPath(cachedMs)}" fill="none" stroke="#0d6b66" stroke-width="2.4" />

        <text x="${pad.left + plotW / 2}" y="${H - 6}" text-anchor="middle" font-size="11" font-family="Instrument Sans" fill="#5a6069">Generated Token Step (1 → ${n})</text>
        <text x="14" y="${pad.top + plotH / 2}" text-anchor="middle" font-size="11" font-family="Instrument Sans" fill="#5a6069" transform="rotate(-90 14 ${pad.top + plotH / 2})">Step Latency (ms)</text>

        <g transform="translate(${pad.left + 12}, ${pad.top + 4})">
          <rect x="0" y="0" width="12" height="3" fill="#c24926" />
          <text x="18" y="5" font-size="11" font-family="Instrument Sans" fill="#1a1c1e">KV Cache OFF — recomputes full prefix O(t)</text>
          <rect x="0" y="16" width="12" height="3" fill="#0d6b66" />
          <text x="18" y="21" font-size="11" font-family="Instrument Sans" fill="#1a1c1e">KV Cache ON — projects 1 token O(1)</text>
        </g>
      </svg>
    `;

    $("#kv-chart-box").innerHTML = svg;
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }
})();
