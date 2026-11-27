/* Visual labs built from the trained M1c-1 / M1b weights (window.MODEL_DATA, exported by rebuilding the notebook's model). */
(function () {
  const D = window.MODEL_DATA;
  const h = (tag, attrs, ...kids) => {
    const el = document.createElement(tag);
    if (attrs) for (const [k, v] of Object.entries(attrs)) {
      if (v == null || v === false) continue;
      if (k === "class") el.className = v; else if (k === "text") el.textContent = v; else if (k === "html") el.innerHTML = v;
      else if (k.startsWith("on")) el.addEventListener(k.slice(2), v); else el.setAttribute(k, v === true ? "" : v);
    }
    for (const kid of kids.flat()) if (kid != null) el.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
    return el;
  };
  const clear = (el) => { while (el.firstChild) el.removeChild(el.firstChild); };
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const show = (t) => (t === "" ? "·pad" : t);

  // Parse a CSS color into rgb via a 1px canvas (works for hex, rgb() and named colors).
  const ctx1 = document.createElement("canvas").getContext("2d");
  function rgb(color) { ctx1.fillStyle = "#000"; ctx1.fillStyle = color; const s = ctx1.fillStyle; if (s.startsWith("#")) { const n = parseInt(s.slice(1), 16); return [n >> 16, (n >> 8) & 255, n & 255]; } const m = s.match(/\d+/g) || [0, 0, 0]; return m.slice(0, 3).map(Number); }
  const mix = (a, b, t) => `rgb(${a.map((x, i) => Math.round(x + (b[i] - x) * t)).join(",")})`;

  /** Draw a matrix as a canvas heatmap. mode "seq": 0..1 weights; "div": signed values. Returns {el, canvas}. */
  function heatmap(M, opt) {
    const rows = M.length, cols = M[0].length;
    const cw = opt.cw || 14, ch = opt.ch || 14, padL = opt.rowLabels ? (opt.labelW || 78) : 0, padT = opt.colLabels ? (opt.labelH || 64) : 0;
    const W = padL + cols * cw, H = padT + rows * ch;
    const cv = h("canvas", { class: "hm", role: "img", "aria-label": opt.aria || "heatmap" });
    const dpr = window.devicePixelRatio || 1; cv.width = W * dpr; cv.height = H * dpr; cv.style.width = W + "px"; cv.style.height = H + "px";
    const c = cv.getContext("2d"); c.scale(dpr, dpr);
    const bg = rgb(css("--surface")), pos = rgb(css("--accent")), neg = rgb(css("--teal")), ink = css("--ink"), muted = css("--muted"), line = css("--line");
    let amax = opt.max; if (amax == null) { amax = 0; for (const r of M) for (const v of r) amax = Math.max(amax, Math.abs(v)); amax = amax || 1; }
    for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) {
      const v = M[i][j];
      c.fillStyle = opt.mode === "div" ? (v >= 0 ? mix(bg, pos, Math.min(1, v / amax)) : mix(bg, neg, Math.min(1, -v / amax))) : mix(bg, pos, Math.min(1, Math.max(0, v) / amax));
      c.fillRect(padL + j * cw, padT + i * ch, cw - (cw > 6 ? 1 : 0), ch - (ch > 6 ? 1 : 0));
      if (opt.values && cw >= 30) { c.fillStyle = Math.abs(v) / amax > 0.55 ? css("--accent-ink") : ink; c.font = "10px " + css("--f-mono"); c.textAlign = "center"; c.textBaseline = "middle"; c.fillText(v.toFixed(2), padL + j * cw + cw / 2, padT + i * ch + ch / 2); }
    }
    c.font = "11px " + css("--f-mono"); c.fillStyle = ink;
    if (opt.rowLabels) { c.textAlign = "right"; c.textBaseline = "middle"; opt.rowLabels.forEach((t, i) => { c.fillStyle = t === "" ? muted : ink; c.fillText(show(t).slice(0, 11), padL - 6, padT + i * ch + ch / 2); }); }
    if (opt.colLabels) { opt.colLabels.forEach((t, j) => { c.save(); c.translate(padL + j * cw + cw / 2, padT - 6); c.rotate(-Math.PI / 2.6); c.textAlign = "left"; c.textBaseline = "middle"; c.fillStyle = t === "" ? muted : ink; c.fillText(show(t).slice(0, 11), 0, 0); c.restore(); }); }
    if (opt.outline) { c.strokeStyle = line; c.strokeRect(padL - .5, padT - .5, cols * cw, rows * ch); }
    const read = h("div", { class: "hmread fine", text: opt.hint || "Hover or tap a cell to read its value." });
    const pick = (e) => {
      const r = cv.getBoundingClientRect(); const x = e.clientX - r.left - padL, y = e.clientY - r.top - padT;
      const j = Math.floor(x / cw), i = Math.floor(y / ch);
      if (i >= 0 && j >= 0 && i < rows && j < cols) read.textContent = opt.describe ? opt.describe(i, j, M[i][j]) : `row ${i}, col ${j}: ${M[i][j].toFixed(3)}`;
    };
    cv.addEventListener("pointermove", pick); cv.addEventListener("pointerdown", pick);
    const legend = h("div", { class: "hmlegend fine" });
    if (opt.mode === "div") legend.append(h("span", {}, h("i", { class: "sw", style: `background:${css("--teal")}` }), ` −${amax.toFixed(2)}`), h("span", { text: " 0 " }), h("span", {}, h("i", { class: "sw", style: `background:${css("--accent")}` }), ` +${amax.toFixed(2)}`));
    else legend.append(h("span", { text: "0" }), h("i", { class: "ramp" }), h("span", { text: amax.toFixed(2) }));
    return h("figure", { class: "hmfig" }, opt.title ? h("figcaption", {}, h("b", { text: opt.title }), opt.shape ? h("span", { class: "shape", text: opt.shape }) : null) : null, h("div", { class: "scroll-x" }, cv), legend, read);
  }
  const sel = (id, label, options, value) => {
    const s = h("select", { id, class: "field narrow" }, ...options.map(([v, t]) => h("option", { value: v, text: t })));
    s.value = value; return [h("label", { for: id, class: "ctl" }, label + " ", s), s];
  };
  const exampleOptions = () => D.examples.map((e, i) => [String(i), e.italian]);
  const provenance = () => h("p", { class: "fine prov", text: `Real values from your trained weights. The rebuilt model reproduced ${D.report.m1c1_verify.replace(" translations", "")} saved M1c-1 test translations exactly.` });

  // ---------- Lab: one forward pass as matrices ----------
  const forward = {
    title: "One forward pass, as matrices",
    blurb: "Follow \"Hai finito di lavare i piatti?\" through the encoder's first attention head with your trained weights: embeddings, positions, their sum, the query and key matrices, the scores, and the softmax weights.",
    mount(root) {
      const M = D.matrices, L = M.len, toks = M.tokens.slice(0, M.tok.length);
      const dims = Array.from({ length: 256 }, (_, j) => (j % 32 === 0 ? String(j) : ""));
      const strip = (title, mat, shape, note) => h("div", { class: "fstep" },
        heatmap(mat, { mode: "div", cw: 3, ch: 18, rowLabels: toks, title, shape, describe: (i, j, v) => `${show(toks[i])}, dimension ${j}: ${v.toFixed(3)}` }), note ? h("p", { class: "fine", html: note }) : null);
      root.append(provenance(),
        strip("1 · Token embeddings", M.tok, `(${toks.length}, 256)`, "Each row is one word's learned 256-number vector, looked up from the 15,000 × 256 Italian table. Padding rows (id 0) still get a vector; masks make sure nothing attends to them."),
        strip("2 · Position embeddings", M.pos, `(${toks.length}, 256)`, "One learned vector per position 0, 1, 2… The same for every sentence."),
        strip("3 · Sum = encoder input X", M.x, `(${toks.length}, 256)`, "Token + position, element by element. This is what self-attention reads."),
        strip("4 · Queries, head 1: Q = X·W<sub>Q</sub> + b", M.q_head0, `(${toks.length}, 256)`, `W<sub>Q</sub> for all heads has shape (${M.kernel_shape.join(", ")}): 256 inputs → 4 heads × 256. This is head 1's slice.`),
        strip("5 · Keys, head 1: K = X·W<sub>K</sub> + b", M.k_head0, `(${toks.length}, 256)`, "Same idea with a different learned matrix. A query and a key that point the same way give a high score."),
        h("div", { class: "fstep two" },
          heatmap(M.scores_head0, { mode: "div", cw: 46, ch: 30, values: true, rowLabels: toks, colLabels: toks, title: "6 · Scores QKᵀ / √256", shape: `(${toks.length}, ${toks.length})`, describe: (i, j, v) => `${show(toks[i])} · ${show(toks[j])} / 16 = ${v.toFixed(3)}` }),
          heatmap(M.weights_head0, { mode: "seq", max: 1, cw: 46, ch: 30, values: true, rowLabels: toks, colLabels: toks, title: "7 · Softmax weights (masked)", shape: `(${toks.length}, ${toks.length})`, describe: (i, j, v) => `${show(toks[i])} attends to ${show(toks[j])} with weight ${v.toFixed(3)}` })),
        h("p", { class: "fine", html: `Read step 7 row by row: each real word spreads weight 1.0 over the <b>${L} real words</b> only; padding columns get 0 because the key mask sets their scores to −∞. The padding <i>rows</i> are all 0: a padding position attends to nothing, so its output carries no information about the sentence. The weights match Keras's own output to within 0.0000002.` }));
    }
  };

  // ---------- Lab: real attention maps ----------
  const attnmaps = {
    title: "Real attention maps",
    blurb: "Every head of every attention layer in your trained model, for real sentences. Cross-attention shows the causal triangle from the mask bug, and M1b's weight on Italian padding.",
    mount(root) {
      const [exL, ex] = sel("am-ex", "Sentence", exampleOptions(), "0");
      const [lyL, ly] = sel("am-ly", "Layer", [["cross", "Cross-attention (English → Italian)"], ["enc_self", "Encoder self-attention"], ["dec_self", "Decoder self-attention"]], "cross");
      const [hdL, hd] = sel("am-hd", "Head", [["avg", "Average of 4"], ["0", "Head 1"], ["1", "Head 2"], ["2", "Head 3"], ["3", "Head 4"]], "avg");
      const [mdL, md] = sel("am-md", "Model", [["m1c1", "M1c-1"], ["m1b", "M1b"]], "m1c1");
      const out = h("div");
      function render() {
        const e = D.examples[+ex.value], layer = ly.value;
        md.disabled = layer !== "cross"; mdL.classList.toggle("dim", layer !== "cross");
        const A = layer === "cross" && md.value === "m1b" ? e.attn_m1b_cross : e.attn[layer];
        const nS = e.src_tokens.filter((t) => t !== "").length, nT = e.steps.length; // [start] + generated words
        const qTok = layer === "enc_self" ? e.src_tokens : e.tgt_tokens, kTok = layer === "dec_self" ? e.tgt_tokens : e.src_tokens;
        const qn = layer === "enc_self" ? Math.min(nS + 2, 20) : nT, kn = layer === "dec_self" ? nT : Math.min(nS + 3, 20);
        const pickHead = (i, j) => hd.value === "avg" ? (A[0][i][j] + A[1][i][j] + A[2][i][j] + A[3][i][j]) / 4 : A[+hd.value][i][j];
        const Mx = Array.from({ length: qn }, (_, i) => Array.from({ length: kn }, (_, j) => pickHead(i, j)));
        const qLabels = qTok.slice(0, qn).map((t, i) => (layer === "enc_self" ? t : i === 0 ? "[start]" : t));
        const kLabels = kTok.slice(0, kn);
        clear(out);
        out.append(heatmap(Mx, { mode: "seq", max: 1, cw: 34, ch: 26, values: true, rowLabels: qLabels, colLabels: kLabels, labelW: 92,
          title: { cross: "Rows: English position (query) · Columns: Italian word (key)", enc_self: "Rows and columns: Italian positions", dec_self: "Rows: English position · Columns: earlier English words" }[layer],
          describe: (i, j, v) => `${show(qLabels[i])} → ${show(kLabels[j])}: ${v.toFixed(3)}` }));
        let pad = 0; if (layer === "cross") for (let i = 0; i < nT; i++) for (let j = nS; j < 20; j++) pad += pickHead(i, j);
        const notes = [];
        if (layer === "cross") {
          notes.push("No causal limit: early English positions can look at later Italian words (look above the diagonal). The decoder's hand-built mask never runs in Keras 3.");
          notes.push(md.value === "m1b" ? `M1b: ${(100 * pad / nT).toFixed(1)}% of this sentence's cross-attention lands on Italian padding (only the first 3 padding columns are drawn). Across 1,000 test sentences: ${(100 * D.report.m1b_cross_on_padding).toFixed(1)}%.` : "M1c-1: padding columns are exactly 0. Its encoder passes the Italian mask through, the only mask its cross-attention gets.");
          notes.push("Each row looks at the Italian word for the word it is about to write. In the first sentence (M1c-1, average of heads), the row reading \"the\" puts 0.99 on \"piatti\" and predicts \"dishes\"; in \"Loro hanno pranzato assieme\", the row reading \"had\" puts 0.96 on \"pranzato\" and predicts \"lunch\". Attention often behaves like a soft word alignment, though it isn't guaranteed to.");
        } else if (layer === "enc_self") notes.push("Real words spread their weight over real words only. Padding rows are all 0: a padding position gathers nothing from the sentence.");
        else notes.push("The lower triangle is the causal mask working as intended: each English position sees itself and earlier words only.");
        out.append(h("ul", { class: "notice" }, ...notes.map((t) => h("li", { text: t }))),
          h("p", { class: "fine", text: `Model output: "${e.translation}"` }));
      }
      [ex, ly, hd, md].forEach((s) => s.addEventListener("input", render));
      root.append(provenance(), h("div", { class: "controls" }, exL, lyL, hdL, mdL), out);
      render();
    }
  };

  // ---------- Lab: output layer ----------
  const output = {
    title: "Output layer: next-word probabilities",
    blurb: "At every position the decoder's 256-number vector is multiplied by a 256 × 15,000 matrix and turned into probabilities with softmax. These are your model's real top-8 candidates at each step of greedy decoding.",
    mount(root) {
      const [exL, ex] = sel("ol-ex", "Sentence", exampleOptions(), "5");
      let step = 0;
      const out = h("div");
      const prev = h("button", { type: "button", class: "btn ghost", text: "← Previous", onclick: () => { step = Math.max(0, step - 1); render(); } });
      const next = h("button", { type: "button", class: "btn", text: "Next word →", onclick: () => { step++; render(); } });
      ex.addEventListener("input", () => { step = 0; render(); });
      function render() {
        const e = D.examples[+ex.value]; step = Math.min(step, e.steps.length - 1);
        const s = e.steps[step];
        const sofar = ["[start]", ...e.translation.split(" ")].slice(0, step + 1);
        clear(out);
        out.append(h("p", {}, h("span", { class: "fine", text: "Italian: " }), h("b", { text: e.italian })),
          h("div", { class: "tokcells" }, ...sofar.map((w, i) => h("div", { class: "tok" + (i === step ? " fresh" : "") + (w.startsWith("[") ? " marker" : "") }, h("span", { class: "tok-w", text: w }), h("span", { class: "tok-pos", text: String(i) })))),
          h("p", { class: "fine", text: `Position ${step} reads "${sofar[step]}" (and everything before it). Dense(15,000) → softmax gives a probability for every English vocabulary slot. Top 8:` }));
        const bars = h("div", { class: "bars" });
        s.top.forEach(([w, p], i) => bars.append(h("div", { class: "bar" + (i === 0 ? " win" : "") },
          h("span", { class: "bw mono", text: w }), h("span", { class: "bt" }, h("span", { class: "bf", style: `width:${(100 * p).toFixed(1)}%` })), h("span", { class: "bp mono", text: (100 * p).toFixed(1) + "%" }))));
        const top = s.top[0], second = s.top[1];
        out.append(bars, h("p", { class: "fine", text: `Greedy picks "${top[0]}". ${top[1] - second[1] < 0.2 ? `Close call: "${second[0]}" was only ${(100 * (top[1] - second[1])).toFixed(1)} points behind. Beam search would keep both alternatives alive.` : "A confident choice."}` }));
        if (+ex.value === 5) out.append(h("div", { class: "callout warn", text: "\"So a malapena nuotare\" means \"I can hardly swim\". The model reads \"So\" (I know) and drops \"a malapena\" (barely), producing \"i know how to swim\": the opposite meaning. Your paper's M1b example got this sentence right." }));
        prev.disabled = step === 0; next.disabled = step >= e.steps.length - 1;
      }
      root.append(provenance(), h("div", { class: "controls" }, exL), h("div", { class: "controls" }, prev, next), out,
        h("p", { class: "fine", text: `The output matrix is ${D.report.output_kernel_shape.join(" × ")}, but only 13,760 English words exist: ${D.report.output_unused_columns.toLocaleString("en-US")} columns can never be a correct answer.` }));
      render();
    }
  };

  // ---------- Lab: positional embeddings ----------
  const positional = {
    title: "What the position vectors learned",
    blurb: "Your model learned its own 20 position vectors. Cosine similarity between them shows whether nearby positions ended up looking alike.",
    mount(root) {
      const P = D.positional, labels = Array.from({ length: 20 }, (_, i) => String(i));
      const [wL, w] = sel("pe-w", "Table", [["enc", "Encoder (Italian)"], ["dec", "Decoder (English)"]], "enc");
      const out = h("div");
      function render() {
        clear(out);
        const M = w.value === "enc" ? P.enc_cos : P.dec_cos;
        out.append(heatmap(M, { mode: "div", max: 1, cw: 22, ch: 22, rowLabels: labels, colLabels: labels, labelW: 30, labelH: 24, title: "Cosine similarity between position vectors", shape: "(20, 20)", describe: (i, j, v) => `position ${i} vs position ${j}: ${v.toFixed(3)}` }));
        let near = 0, far = 0, nn = 0, nf = 0; for (let i = 0; i < 20; i++) for (let j = 0; j < 20; j++) { if (i === j) continue; if (Math.abs(i - j) === 1) { near += M[i][j]; nn++; } else if (Math.abs(i - j) >= 8) { far += M[i][j]; nf++; } }
        out.append(h("p", { class: "fine", text: `Average similarity of neighbouring positions: ${(near / nn).toFixed(3)}; positions 8 or more apart: ${(far / nf).toFixed(3)}. Most sentences are short, so the high positions (12–19) were rarely trained on real tokens.` }));
        if (w.value === "enc") out.append(heatmap(P.enc_table, { mode: "div", cw: 3, ch: 14, rowLabels: labels, labelW: 30, title: "The encoder's position table", shape: "(20, 256)", describe: (i, j, v) => `position ${i}, dimension ${j}: ${v.toFixed(3)}` }));
      }
      w.addEventListener("input", render);
      root.append(provenance(), h("div", { class: "controls" }, wL), out);
      render();
    }
  };

  // ---------- Lab: embedding space (3-D projection of 256-d vectors) ----------
  const embspace = {
    title: "Embedding space",
    blurb: "Each word is a point in 256 dimensions. This shows the 1,500 most frequent words projected to 3-D with PCA. Drag to rotate; search a word to see its true nearest neighbours, measured in all 256 dimensions.",
    mount(root) {
      const [lgL, lg] = sel("es-lg", "Language", [["italian", "Italian (encoder table)"], ["english", "English (decoder table)"]], "italian");
      const q = h("input", { id: "es-q", class: "field narrow", type: "search", placeholder: "Find a word, e.g. casa", list: "es-words" });
      const words = h("datalist", { id: "es-words" });
      const cv = h("canvas", { class: "space", role: "img", "aria-label": "3-D scatter of word embeddings" });
      const info = h("div", { class: "readout" });
      const varNote = h("p", { class: "fine" });
      let yaw = 0.6, pitch = 0.35, zoom = 1, focus = -1, hover = -1, pts = [], S = null;
      const chipsBox = h("div", { class: "chips" });
      function load() {
        S = D.emb[lg.value]; focus = -1;
        let m = 0; for (const p of S.xyz) m = Math.max(m, Math.hypot(...p)); pts = S.xyz.map((p) => p.map((x) => x / m));
        clear(words); S.words.slice(0, 1500).forEach((w) => words.append(h("option", { value: w })));
        varNote.textContent = `These 3 directions keep only ${(100 * (S.var[0] + S.var[1] + S.var[2])).toFixed(1)}% of the variation in the 256-d vectors (the first 10 keep ${(100 * S.var10).toFixed(1)}%). Meaning is spread across many dimensions, so two words can look close here and be far apart in 256-d. Trust the neighbour list, not the picture.`;
        clear(chipsBox); chipsBox.append(h("span", { class: "fine", text: "Try:" }));
        (lg.value === "italian" ? ["casa", "cane", "lunedì", "rosso", "mangiare", "lui", "perché", "tre"] : ["house", "dog", "monday", "red", "eat", "he", "why", "three"])
          .forEach((w) => chipsBox.append(h("button", { type: "button", class: "chip", text: w, onclick: () => { q.value = w; find(); } })));
        q.placeholder = "Find a word, e.g. " + (lg.value === "italian" ? "casa" : "house");
        draw(); describe();
      }
      function project(p) {
        const [x, y, z] = p; const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
        const x1 = cy * x + sy * z, z1 = -sy * x + cy * z; const y1 = cp * y - sp * z1, z2 = sp * y + cp * z1;
        const W = cv.clientWidth, H = cv.clientHeight, s = Math.min(W, H) * 0.42 * zoom, persp = 1 / (1.8 - z2 * 0.5);
        return [W / 2 + x1 * s * persp, H / 2 - y1 * s * persp, z2];
      }
      function draw() {
        if (!S) return;
        const dpr = window.devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
        cv.width = W * dpr; cv.height = H * dpr; const c = cv.getContext("2d"); c.scale(dpr, dpr);
        c.fillStyle = css("--code"); c.fillRect(0, 0, W, H);
        const accent = rgb(css("--accent")), bg = rgb(css("--code")), ink = css("--ink"), teal = css("--teal");
        // axes
        c.strokeStyle = css("--line"); c.lineWidth = 1;
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]].forEach((a, k) => { const o = project([0, 0, 0]), e = project(a.map((v) => v * 0.9)); c.beginPath(); c.moveTo(o[0], o[1]); c.lineTo(e[0], e[1]); c.stroke(); c.fillStyle = css("--muted"); c.font = "11px " + css("--f-mono"); c.fillText("PC" + (k + 1), e[0] + 3, e[1]); });
        const P = pts.map((p, i) => [...project(p), i]).sort((a, b) => a[2] - b[2]);
        const nbr = focus >= 0 ? new Set(S.nn[focus]) : null;
        for (const [x, y, z, i] of P) {
          const rank = i / pts.length; const depth = (z + 1) / 2;
          c.fillStyle = mix(bg, accent, 0.25 + 0.6 * (1 - rank) * (0.5 + depth / 2));
          const r = 1.4 + 2.2 * (1 - rank);
          c.beginPath(); c.arc(x, y, r, 0, 7); c.fill();
        }
        const label = (i, color, bold) => { const [x, y] = project(pts[i]); c.fillStyle = color; c.font = (bold ? "600 " : "") + "12px " + css("--f-body"); c.fillText(S.words[i], x + 5, y - 4); c.beginPath(); c.arc(x, y, bold ? 5 : 3.5, 0, 7); c.fill(); };
        if (focus < 0) for (let i = 0; i < 18; i++) label(i, ink, false);
        if (focus >= 0) {
          const f = project(pts[focus]);
          S.nn[focus].forEach((w) => { const j = S.words.indexOf(w); if (j >= 0) { const p = project(pts[j]); c.strokeStyle = teal; c.beginPath(); c.moveTo(f[0], f[1]); c.lineTo(p[0], p[1]); c.stroke(); label(j, teal, false); } });
          label(focus, css("--accent"), true);
        }
        if (hover >= 0 && hover !== focus) label(hover, ink, false);
      }
      function describe() {
        clear(info);
        if (focus < 0) { info.append(h("p", { text: "Search for a word or click a point. Bigger, brighter points are more frequent words." })); return; }
        info.append(h("p", {}, h("b", { text: S.words[focus] }), h("span", { class: "fine", text: `  frequency rank ${focus + 1} · vector length ${S.norm[focus]}` })),
          h("p", { class: "fine", text: "Nearest neighbours by cosine similarity in all 256 dimensions (the teal lines):" }),
          h("div", { class: "chips" }, ...S.nn[focus].map((w, k) => {
            const inTop = S.words.indexOf(w) >= 0;
            return h("button", { type: "button", class: "chip", disabled: !inTop || null, title: inTop ? "" : "outside the 1,500 shown", onclick: () => { focus = S.words.indexOf(w); draw(); describe(); } }, `${w} `, h("span", { class: "mono fine", text: S.nnsim[focus][k].toFixed(2) }));
          })));
      }
      function find() {
        const w = q.value.trim().toLowerCase(); const i = S.words.indexOf(w);
        if (i >= 0) { focus = i; draw(); describe(); } else if (w) { clear(info); info.append(h("p", { text: `"${w}" isn't among the 1,500 most frequent ${lg.value === "italian" ? "Italian" : "English"} words.` })); }
      }
      q.addEventListener("change", find); q.addEventListener("keydown", (e) => { if (e.key === "Enter") find(); });
      lg.addEventListener("input", () => { q.value = ""; load(); });
      let drag = null;
      cv.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY, moved: false }; cv.setPointerCapture(e.pointerId); });
      cv.addEventListener("pointermove", (e) => {
        if (drag) { const dx = e.clientX - drag.x, dy = e.clientY - drag.y; if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true; yaw += dx * 0.01; pitch = Math.max(-1.4, Math.min(1.4, pitch + dy * 0.01)); drag.x = e.clientX; drag.y = e.clientY; draw(); return; }
        const r = cv.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top; let best = -1, bd = 64;
        pts.forEach((p, i) => { const [x, y] = project(p); const d = (x - mx) ** 2 + (y - my) ** 2; if (d < bd) { bd = d; best = i; } });
        if (best !== hover) { hover = best; draw(); }
      });
      cv.addEventListener("pointerup", () => { if (drag && !drag.moved && hover >= 0) { focus = hover; describe(); draw(); } drag = null; });
      cv.addEventListener("pointerleave", () => { hover = -1; draw(); });
      const zin = h("button", { type: "button", class: "btn ghost small", text: "Zoom in", onclick: () => { zoom = Math.min(4, zoom * 1.3); draw(); } });
      const zout = h("button", { type: "button", class: "btn ghost small", text: "Zoom out", onclick: () => { zoom = Math.max(0.5, zoom / 1.3); draw(); } });
      const reset = h("button", { type: "button", class: "btn ghost small", text: "Reset view", onclick: () => { yaw = 0.6; pitch = 0.35; zoom = 1; focus = -1; draw(); describe(); } });
      root.append(provenance(), h("div", { class: "controls" }, lgL, h("label", { for: "es-q", class: "ctl" }, "Word ", q), words), chipsBox,
        h("div", { class: "spacewrap" }, cv), h("div", { class: "controls" }, zin, zout, reset), varNote, info);
      new ResizeObserver(() => draw()).observe(cv);
      load();
    }
  };

  Object.assign(window.LABS, { forward, attnmaps, output, positional, embspace });
  window.LAB_ORDER.splice(0, window.LAB_ORDER.length, "tokenizer", "shift", "embspace", "positional", "forward", "attention", "attnmaps", "masks", "shapes", "output", "greedy", "bleu");
})();
