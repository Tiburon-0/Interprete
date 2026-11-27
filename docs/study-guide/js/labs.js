/* Interactive labs. Each lab: {title, blurb, mount(root)}. All user text is set with textContent. */
(function () {
  const h = (tag, attrs, ...kids) => {
    const el = document.createElement(tag);
    if (attrs) for (const [k, v] of Object.entries(attrs)) {
      if (k === "class") el.className = v;
      else if (k === "text") el.textContent = v;
      else if (k === "html") el.innerHTML = v; // only ever passed static strings written in this file
      else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
      else el.setAttribute(k, v);
    }
    for (const kid of kids.flat()) if (kid != null) el.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
    return el;
  };
  const clear = (el) => { while (el.firstChild) el.removeChild(el.firstChild); };
  const fmt = (n) => n.toLocaleString("en-US");

  // ---------- Text standardization exactly as the notebook does it ----------
  const PY_PUNCT = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";      // string.punctuation
  const asciiLower = (s) => s.replace(/[A-Z]/g, (c) => c.toLowerCase()); // tf.strings.lower default
  const stripChars = (s, chars) => [...s].filter((c) => !chars.includes(c)).join("");
  const italianStd = (s) => stripChars(asciiLower(s), PY_PUNCT);           // Keras default standardizer
  const englishStd = (s) => stripChars(asciiLower(s), PY_PUNCT.replace("[", "").replace("]", ""));
  const KNOWN_EN = { "": 0, "[UNK]": 1, "[start]": 2, "[end]": 3, you: 4, tom: 5, i: 6, to: 7 };
  const KNOWN_IT = { "": 0, "[UNK]": 1, tom: 2, non: 3, di: 4, a: 5, "è": 6, che: 7 };

  function tokenRow(tokens, len, known, label) {
    const row = h("div", { class: "tokrow" }, h("div", { class: "tokrow-label", text: label }));
    const cells = h("div", { class: "tokcells" });
    for (let i = 0; i < len; i++) {
      const t = tokens[i];
      const pad = t === undefined;
      const id = pad ? 0 : (t in known ? known[t] : null);
      cells.append(h("div", { class: "tok" + (pad ? " pad" : "") + (t && /^\[.*\]$/.test(t) ? " marker" : "") },
        h("span", { class: "tok-w", text: pad ? "·" : t }),
        h("span", { class: "tok-id", text: pad ? "0" : id === null ? "id" : String(id) }),
        h("span", { class: "tok-pos", text: String(i) })));
    }
    if (tokens.length > len) cells.append(h("div", { class: "tok cut" }, h("span", { class: "tok-w", text: `+${tokens.length - len} cut` })));
    row.append(cells);
    return row;
  }

  // ---------- Lab: Tokenizer ----------
  const tokenizer = {
    title: "Tokenizer",
    blurb: "Type any sentence. It's cleaned exactly as your notebook's TextVectorization layers clean it, then padded or cut to the fixed length.",
    mount(root) {
      const it = h("input", { id: "tok-it", class: "field", value: "È vero che l'uomo dell'acqua non ha figli?" });
      const en = h("input", { id: "tok-en", class: "field", value: "It's true that the water man doesn't have children." });
      const out = h("div");
      const render = () => {
        clear(out);
        const itStd = italianStd(it.value), enStd = englishStd("[start] " + en.value + " [end]");
        const itT = itStd.split(/\s+/).filter(Boolean), enT = enStd.split(/\s+/).filter(Boolean);
        out.append(
          h("div", { class: "kv" }, h("span", { text: "Italian after cleanup" }), h("code", { text: itStd })),
          tokenRow(itT, 20, KNOWN_IT, "Italian (20)"),
          h("div", { class: "kv" }, h("span", { text: "English after cleanup" }), h("code", { text: enStd })),
          tokenRow(enT, 21, KNOWN_EN, "English (21)"),
          h("p", { class: "fine", html: "Ids shown are real for the most frequent entries of your vocabularies (0–7). Other words show <code>id</code>: their exact id depends on frequency rank in your training split." })
        );
        const notes = [];
        if (/[ÀÈÉÌÒÙ]/.test(it.value)) notes.push("A capital accented vowel survived lowercasing (TensorFlow lowercases only A–Z). It becomes a separate token from its lowercase form.");
        if (/\w'\w/.test(it.value)) notes.push("Apostrophes were deleted, merging words: e.g. l'uomo → luomo. Each merged form is a separate vocabulary entry.");
        if (itT.length > 20 || enT.length > 21) notes.push("This sentence is longer than the cap, so the end is cut. Only ~0.1% of your data is.");
        for (const n of notes) out.append(h("div", { class: "callout warn", text: n }));
      };
      it.addEventListener("input", render); en.addEventListener("input", render);
      root.append(h("label", { for: "tok-it", class: "lbl", text: "Italian (source)" }), it,
        h("label", { for: "tok-en", class: "lbl", text: "English (target, markers added automatically)" }), en, out);
      render();
    }
  };

  // ---------- Lab: Teacher-forcing shift ----------
  const shift = {
    title: "Teacher-forcing shift",
    blurb: "One English sentence becomes two aligned sequences. Each column is one training example: given the top word (and everything left of it), predict the bottom word.",
    mount(root) {
      const en = h("input", { id: "shift-en", class: "field", value: "Have you finished washing the dishes?" });
      const out = h("div");
      const render = () => {
        clear(out);
        const toks = englishStd("[start] " + en.value + " [end]").split(/\s+/).filter(Boolean).slice(0, 21);
        while (toks.length < 21) toks.push(undefined);
        const inp = toks.slice(0, 20), tgt = toks.slice(1);
        const grid = h("div", { class: "shiftgrid" });
        grid.append(h("div", { class: "sg-h", text: "position" }), h("div", { class: "sg-h", text: "decoder input  english[:, :-1]" }), h("div", { class: "sg-h", text: "target  english[:, 1:]" }), h("div", { class: "sg-h", text: "in the loss?" }));
        inp.forEach((w, i) => {
          const live = tgt[i] !== undefined;
          grid.append(h("div", { class: "sg-c mono", text: String(i) }),
            h("div", { class: "sg-c" + (w === undefined ? " dim" : "") , text: w ?? "· (0)" }),
            h("div", { class: "sg-c" + (live ? " strong" : " dim"), text: tgt[i] ?? "· (0)" }),
            h("div", { class: "sg-c " + (live ? "yes" : "no"), text: live ? "yes" : "masked" }));
        });
        const n = tgt.filter((t) => t !== undefined).length;
        out.append(h("div", { class: "scroll-x" }, grid),
          h("p", { class: "fine", text: `${n} of 20 positions are trained on. The other ${20 - n} targets are padding, which the loss ignores. Across your data the median English sentence is 7 tokens with markers, so most positions are padding.` }));
      };
      en.addEventListener("input", render);
      root.append(h("label", { for: "shift-en", class: "lbl", text: "English sentence" }), en, out);
      render();
    }
  };

  // ---------- Lab: Mask explorer ----------
  const masks = {
    title: "Mask explorer",
    blurb: "Rows are English positions (queries). Columns are the keys each row may attend to. Click a row to read it out. Compare what each model's cross-attention actually does with what the decoder's unused mask code would have done.",
    mount(root) {
      const it = h("input", { id: "mask-it", class: "field", value: "Hai finito di lavare i piatti?" });
      const en = h("input", { id: "mask-en", class: "field", value: "Have you finished washing the dishes?" });
      const modes = [
        ["self", "Decoder self-attention (causal)"],
        ["m1b", "Cross-attention: M1b (as it runs)"],
        ["m1c", "Cross-attention: M1c-1 (as it runs)"],
        ["dead", "If decoder lines 26–30 had run"]
      ];
      let mode = "m1b", sel = 3;
      const seg = h("div", { class: "seg", role: "tablist" });
      const btns = modes.map(([k, label]) => {
        const b = h("button", { class: "seg-b", type: "button", text: label, onclick: () => { mode = k; render(); } });
        seg.append(b); return [k, b];
      });
      const gridWrap = h("div", { class: "scroll-x" });
      const read = h("div", { class: "readout" });
      const stats = h("div", { class: "fine" });
      const legend = h("div", { class: "legend" },
        h("span", {}, h("i", { class: "sw ok" }), "allowed, real word"),
        h("span", {}, h("i", { class: "sw padok" }), "allowed, but it's padding"),
        h("span", {}, h("i", { class: "sw no" }), "blocked"),
        h("span", {}, h("i", { class: "sw idle" }), "padding query (ignored)"));

      function render() {
        for (const [k, b] of btns) b.setAttribute("aria-pressed", String(k === mode));
        const itT = italianStd(it.value).split(/\s+/).filter(Boolean).slice(0, 20);
        const enT = englishStd("[start] " + en.value + " [end]").split(/\s+/).filter(Boolean).slice(0, 20);
        const Lit = itT.length, Len = enT.length;
        const keys = mode === "self" ? enT : itT, Lk = mode === "self" ? Len : Lit;
        const allowed = (i, j) => {
          if (mode === "self") return j <= i;
          if (mode === "m1b") return true;                       // no key mask reaches M1b's cross-attention
          if (mode === "m1c") return j < Lit;                    // Italian padding mask via supports_masking
          return j <= i && j < Len && j < Lit;                   // the hand-built padding_mask, had Keras passed `mask`
        };
        clear(gridWrap);
        const g = h("div", { class: "maskgrid" });
        g.append(h("div", { class: "mg-corner", text: "q \\ k" }));
        for (let j = 0; j < 20; j++) g.append(h("div", { class: "mg-colh" + (j >= Lk ? " dim" : ""), title: keys[j] ?? "padding", text: keys[j] ?? "·" }));
        let padAllowed = 0, totalAllowed = 0;
        for (let i = 0; i < 20; i++) {
          const qPad = i >= Len;
          const rh = h("button", { class: "mg-rowh" + (i === sel ? " sel" : "") + (qPad ? " dim" : ""), type: "button", text: enT[i] ?? "·", onclick: () => { sel = i; render(); } });
          g.append(rh);
          for (let j = 0; j < 20; j++) {
            const a = allowed(i, j), kPad = j >= Lk;
            let cls = qPad ? "idle" : a ? (kPad ? "padok" : "ok") : "no";
            if (!qPad && a) { totalAllowed++; if (kPad) padAllowed++; }
            g.append(h("div", { class: "mg-c " + cls + (i === sel ? " rowsel" : ""), title: `${enT[i] ?? "pad"} → ${keys[j] ?? "pad"}` }));
          }
        }
        gridWrap.append(g);
        clear(read);
        if (sel >= Len) read.append(h("p", { text: `Row ${sel} is a padding position in the English input. Its output is never scored, so its mask doesn't matter.` }));
        else {
          const vis = [], hid = [];
          for (let j = 0; j < 20; j++) (allowed(sel, j) ? vis : hid).push(j);
          const name = (j) => (keys[j] ?? "pad") + "@" + j;
          const realVis = vis.filter((j) => j < Lk), padVis = vis.filter((j) => j >= Lk), realHid = hid.filter((j) => j < Lk);
          read.append(h("p", {}, h("b", { text: `English position ${sel} ("${enT[sel]}")` }), document.createTextNode(` predicts the next word.`)));
          read.append(h("p", { text: `Can see ${realVis.length} real ${mode === "self" ? "English" : "Italian"} token(s): ${realVis.map(name).join(", ") || "none"}.` }));
          if (padVis.length) read.append(h("p", { class: "warnline", text: `Also sees ${padVis.length} padding position(s): ${padVis.join(", ")}.` }));
          if (realHid.length && mode !== "self") read.append(h("p", { class: "badline", text: `Blocked from ${realHid.length} real Italian word(s): ${realHid.map(name).join(", ")}.` }));
          if (realHid.length && mode === "self") read.append(h("p", { text: `Correctly blocked from future English words: ${realHid.map(name).join(", ")}.` }));
        }
        stats.textContent = mode === "self" ? "Causal self-attention: each English position sees itself and everything before it. This is correct."
          : `Of the ${totalAllowed} allowed (query, key) pairs for real English positions, ${padAllowed} point at Italian padding. ` +
            (mode === "m1c" ? "M1c-1 as it actually runs: every English position sees the whole Italian sentence and no padding. This is the correct cross-attention mask."
              : mode === "m1b" ? "M1b as it actually runs: no mask reaches cross-attention, so every position can also attend to all the padding. Measured on the trained model: 25.7% of its weight goes there."
              : "Never happens in your models: Keras 3 doesn't pass `mask` to a call with two tensor inputs. Had it run, early English positions couldn't see later Italian words.");
      }
      it.addEventListener("input", render); en.addEventListener("input", render);
      root.append(
        h("div", { class: "two" },
          h("div", {}, h("label", { for: "mask-it", class: "lbl", text: "Italian (keys for cross-attention)" }), it),
          h("div", {}, h("label", { for: "mask-en", class: "lbl", text: "English (queries)" }), en)),
        seg, legend, gridWrap, stats, read);
      render();
    }
  };

  // ---------- Lab: Attention calculator ----------
  function rng(seedStr) {
    let s = 2166136261;
    for (const c of seedStr) s = Math.imul(s ^ c.charCodeAt(0), 16777619);
    return () => { s = Math.imul(s ^ (s >>> 15), 2246822507); s = Math.imul(s ^ (s >>> 13), 3266489909); s ^= s >>> 16; return ((s >>> 0) / 4294967296) * 2 - 1; };
  }
  const attention = {
    title: "Attention, step by step",
    blurb: "softmax(QKᵀ/√d)·V with real arithmetic. The vectors are random stand-ins (not your trained weights), so focus on the mechanics: how scores become weights, what scaling and masks do.",
    mount(root) {
      const words = h("input", { id: "att-w", class: "field", value: "tom non mangia la pizza" });
      const dIn = h("input", { id: "att-d", type: "range", min: "2", max: "256", step: "1", value: "16" });
      const dLbl = h("span", { class: "mono" });
      const scaleCb = h("input", { id: "att-s", type: "checkbox", checked: "" });
      const causalCb = h("input", { id: "att-c", type: "checkbox" });
      let sel = 1;
      const out = h("div");
      function render() {
        const toks = words.value.trim().split(/\s+/).filter(Boolean).slice(0, 8);
        const d = +dIn.value; dLbl.textContent = `d = ${d}` + (d === 256 ? " (your head width)" : d === 64 ? " (Vaswani head width)" : "");
        if (sel >= toks.length) sel = 0;
        const vec = (tag, w) => { const r = rng(tag + w); return Array.from({ length: d }, () => r()); };
        const Q = toks.map((w) => vec("q", w)), K = toks.map((w) => vec("k", w));
        const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
        const raw = Q.map((q) => K.map((k) => dot(q, k)));
        const scale = scaleCb.checked ? 1 / Math.sqrt(d) : 1;
        const W = raw.map((row, i) => {
          const z = row.map((x, j) => (causalCb.checked && j > i ? -Infinity : x * scale));
          const m = Math.max(...z); const e = z.map((x) => (x === -Infinity ? 0 : Math.exp(x - m))); const s = e.reduce((a, b) => a + b, 0);
          return e.map((x) => x / s);
        });
        clear(out);
        const tbl = h("table", { class: "heat" });
        const hr = h("tr", {}, h("th", { text: "query ↓  key →" }));
        toks.forEach((t) => hr.append(h("th", { text: t })));
        tbl.append(hr);
        W.forEach((row, i) => {
          const tr = h("tr", { class: i === sel ? "sel" : "" }, h("th", {}, h("button", { type: "button", class: "linkbtn", text: toks[i], onclick: () => { sel = i; render(); } })));
          row.forEach((w) => { const td = h("td", { text: w.toFixed(2) }); td.style.setProperty("--w", w.toFixed(3)); tr.append(td); });
          tbl.append(tr);
        });
        const maxw = W.map((r) => Math.max(...r)); const avgMax = maxw.reduce((a, b) => a + b, 0) / maxw.length;
        out.append(h("div", { class: "scroll-x" }, tbl),
          h("p", { class: "fine", text: `Average largest weight per row: ${avgMax.toFixed(2)}. Near 1.00 means softmax has saturated: each word attends to one other word and gradients through the rest vanish. Untick scaling and drag d up to watch it happen.` }));
        const r = raw[sel];
        const steps = h("table", { class: "steps" }, h("tr", {}, ...["key", "q·k", scaleCb.checked ? `÷√${d} = ×${scale.toFixed(3)}` : "unscaled", "mask", "softmax weight"].map((t) => h("th", { text: t }))));
        toks.forEach((t, j) => {
          const masked = causalCb.checked && j > sel;
          steps.append(h("tr", {}, h("td", { text: t }), h("td", { class: "mono", text: r[j].toFixed(2) }), h("td", { class: "mono", text: (r[j] * scale).toFixed(3) }),
            h("td", { text: masked ? "−∞" : "—" }), h("td", { class: "mono strong", text: W[sel][j].toFixed(3) })));
        });
        out.append(h("h4", { text: `Row "${toks[sel]}" in detail` }), h("div", { class: "scroll-x" }, steps),
          h("p", { class: "fine", text: "The output for this query is Σ weight × value vector: a weighted average of the values, using exactly these weights." }));
      }
      [words, dIn, scaleCb, causalCb].forEach((el) => el.addEventListener("input", render));
      root.append(h("label", { for: "att-w", class: "lbl", text: "Tokens (up to 8)" }), words,
        h("div", { class: "controls" },
          h("label", { for: "att-d", class: "ctl" }, "Head width ", dIn, dLbl),
          h("label", { for: "att-s", class: "ctl" }, scaleCb, " scale by 1/√d"),
          h("label", { for: "att-c", class: "ctl" }, causalCb, " causal mask")),
        out);
      render();
    }
  };

  // ---------- Lab: Shape tracer ----------
  const shapes = {
    title: "Shape & parameter tracer",
    blurb: "Follow one batch through your model. Change the batch size or the per-head width; parameter counts are computed from the layer formulas and reproduce your model summary.",
    mount(root) {
      const bIn = h("input", { id: "sh-b", type: "range", min: "1", max: "512", value: "512" });
      const kd = h("select", { id: "sh-kd", class: "field narrow" }, h("option", { value: "256", text: "256 (your code: key_dim = embed_dim)" }), h("option", { value: "64", text: "64 (Vaswani: d_model / heads)" }));
      const out = h("div");
      const V = 15000, T = 20, D = 256, H = 4, F = 256;
      function render() {
        const B = +bIn.value, k = +kd.value;
        const mha = 3 * (D * H * k + H * k) + (H * k * D + D);
        const emb = V * D + T * D, ffn = (D * F + F) + (F * D + D), ln = 2 * D, out_ = D * V + V;
        const rows = [
          ["Encoder", null, null, null],
          ["encoder_inputs", `(${B}, 20)`, 0, "Italian token ids, int64"],
          ["PositionalEmbedding", `(${B}, 20, 256)`, emb, "15,000×256 token table + 20×256 position table, added"],
          ["  Q, K, V projections", `(${B}, 20, 4, ${k}) each`, null, `one ${D}×(4×${k}) kernel each, part of the attention below`],
          ["  scores QKᵀ/√" + k, `(${B}, 4, 20, 20)`, null, `scale 1/√${k} = ${(1 / Math.sqrt(k)).toFixed(4)}; Italian padding keys masked`],
          ["  self-attention output", `(${B}, 20, 256)`, mha, "weighted values, heads concatenated, projected back to 256"],
          ["  Add & Norm", `(${B}, 20, 256)`, ln, "LayerNorm(x + attention)"],
          ["  feed-forward", `(${B}, 20, 256)`, ffn, "Dense 256 ReLU → Dense 256"],
          ["  Add & Norm", `(${B}, 20, 256)`, ln, "encoder output"],
          ["Decoder", null, null, null],
          ["decoder_inputs", `(${B}, 20)`, 0, "English so far: [start] w1 w2 …"],
          ["PositionalEmbedding", `(${B}, 20, 256)`, emb, "its own 15,000×256 + 20×256 tables"],
          ["  masked self-attention", `(${B}, 20, 256)`, mha, `scores (${B}, 4, 20, 20) with the causal mask`],
          ["  Add & Norm", `(${B}, 20, 256)`, ln, ""],
          ["  cross-attention", `(${B}, 20, 256)`, mha, "Q from English, K/V from the encoder output"],
          ["  Add & Norm", `(${B}, 20, 256)`, ln, ""],
          ["  feed-forward", `(${B}, 20, 256)`, ffn, "Dense 256 ReLU → Dense 256"],
          ["  Add & Norm", `(${B}, 20, 256)`, ln, ""],
          ["Dropout(0.5)", `(${B}, 20, 256)`, 0, "only during training"],
          ["Dense softmax", `(${B}, 20, 15000)`, out_, "a probability for every English vocabulary slot, at every position"]
        ];
        let total = 0;
        const tbl = h("table", { class: "shapes" }, h("tr", {}, ...["layer", "output shape", "parameters", "what happens"].map((t) => h("th", { text: t }))));
        for (const [name, shape, p, note] of rows) {
          if (shape === null) { tbl.append(h("tr", { class: "sect" }, h("td", { colspan: "4", text: name }))); continue; }
          if (p) total += p;
          tbl.append(h("tr", {}, h("td", { class: name.startsWith("  ") ? "ind" : "", text: name.trim() }), h("td", {}, h("span", { class: "shape", text: shape })),
            h("td", { class: "mono num", text: p ? fmt(p) : p === 0 ? "0" : "" }), h("td", { class: "fine", text: note })));
        }
        tbl.append(h("tr", { class: "total" }, h("td", { text: "Total" }), h("td"), h("td", { class: "mono num", text: fmt(total) }), h("td", { class: "fine", text: k === 256 ? "= your model summary (14,966,680)" : "−2,366,208 vs your model" })));
        clear(out);
        const scoreFloats = B * H * T * T * 3;
        out.append(h("div", { class: "scroll-x" }, tbl),
          h("p", { class: "fine", text: `Attention score tensors for this batch: 3 layers × ${fmt(B * H * T * T)} = ${fmt(scoreFloats)} numbers. Attention memory grows with batch × heads × length², which is why doubling sequence_length quadruples it.` }));
      }
      [bIn, kd].forEach((el) => el.addEventListener("input", render));
      root.append(h("div", { class: "controls" }, h("label", { for: "sh-b", class: "ctl" }, "Batch size ", bIn), h("label", { for: "sh-kd", class: "ctl" }, "Per-head width ", kd)), out);
      render();
    }
  };

  // ---------- Lab: Greedy decoding stepper ----------
  const EXAMPLES = [
    { it: "Hai finito di lavare i piatti?", ref: "have you finished washing the dishes", out: ["have", "you", "finished", "washing", "the", "dishes", "[end]"] },
    { it: "Per lui finirla in un giorno sarebbe impossibile.", ref: "for him to finish it in a day would be impossible", out: ["to", "finish", "it", "in", "a", "day", "it", "would", "be", "impossible", "[end]"] },
    { it: "Loro hanno pranzato assieme.", ref: "they ate lunch together", out: ["they", "had", "lunch", "together", "[end]"] }
  ];
  const greedy = {
    title: "Greedy decoding, step by step",
    blurb: "Replays translate_batch for one sentence. The outputs are your M1c-1's real translations from the notebook; each step writes argmax(predictions[:, i, :]) into column i + 1.",
    mount(root) {
      let ex = 0, step = 0;
      const pick = h("select", { id: "gr-ex", class: "field" }, ...EXAMPLES.map((e, i) => h("option", { value: String(i), text: e.it })));
      const out = h("div");
      const next = h("button", { type: "button", class: "btn", text: "Next step", onclick: () => { step = Math.min(step + 1, EXAMPLES[ex].out.length); render(); } });
      const reset = h("button", { type: "button", class: "btn ghost", text: "Reset", onclick: () => { step = 0; render(); } });
      pick.addEventListener("input", () => { ex = +pick.value; step = 0; render(); });
      function render() {
        const e = EXAMPLES[ex];
        const target = ["[start]", ...e.out.slice(0, step)];
        clear(out);
        const row = h("div", { class: "tokcells" });
        for (let i = 0; i < 20; i++) {
          const w = target[i];
          row.append(h("div", { class: "tok" + (w === undefined ? " pad" : "") + (i === step && step > 0 ? " fresh" : "") + (w && /^\[/.test(w) ? " marker" : "") },
            h("span", { class: "tok-w", text: w ?? "0" }), h("span", { class: "tok-pos", text: String(i) })));
        }
        const done = step >= e.out.length;
        out.append(h("div", { class: "scroll-x" }, row));
        if (step === 0) out.append(h("p", { text: "Step 0: target = [start] followed by 19 zeros. Run the model on (Italian, target); read predictions[:, 0, :]." }));
        else out.append(h("p", {}, h("span", { text: `Step ${step}: the model ran on the target above minus this new word; argmax at position ${step - 1} = ` }), h("b", { text: e.out[step - 1] }), h("span", { text: ` → written into column ${step}.` })));
        if (done) {
          out.append(h("div", { class: "callout" }, h("div", { text: `Translation: ${e.out.filter((w) => w !== "[end]").join(" ")}` }), h("div", { text: `Reference:   ${e.ref}` })));
          out.append(h("p", { class: "fine", text: `The loop keeps running all 19 steps for the batch; everything after [end] is ignored when converting back to words. ${step} useful forward passes here, 19 in the batched code.` }));
        }
        next.disabled = done;
      }
      root.append(h("label", { for: "gr-ex", class: "lbl", text: "Test sentence" }), pick, h("div", { class: "controls" }, next, reset), out);
      render();
    }
  };

  // ---------- Lab: BLEU / chrF ----------
  function ngrams(tokens, n) { const m = new Map(); for (let i = 0; i + n <= tokens.length; i++) { const g = tokens.slice(i, i + n).join("\u0001"); m.set(g, (m.get(g) || 0) + 1); } return m; }
  function bleu(hyp, refs) {
    const ht = hyp.split(/\s+/).filter(Boolean); const rts = refs.map((r) => r.split(/\s+/).filter(Boolean));
    const rows = []; let logSum = 0, eff = 0, smooth = 1;
    for (let n = 1; n <= 4; n++) {
      const hg = ngrams(ht, n); const maxRef = new Map();
      for (const rt of rts) for (const [g, c] of ngrams(rt, n)) maxRef.set(g, Math.max(maxRef.get(g) || 0, c));
      let match = 0, total = 0; for (const [g, c] of hg) { total += c; match += Math.min(c, maxRef.get(g) || 0); }
      let p = null;
      if (total > 0) { eff++; if (match === 0) { smooth *= 2; p = 1 / (smooth * total); } else p = match / total; logSum += Math.log(p); }
      rows.push({ n, match, total, p });
    }
    const hl = ht.length; const rl = rts.map((r) => r.length).reduce((best, l) => (Math.abs(l - hl) < Math.abs(best - hl) || (Math.abs(l - hl) === Math.abs(best - hl) && l < best) ? l : best), rts[0]?.length || 0);
    const bp = hl === 0 ? 0 : hl < rl ? Math.exp(1 - rl / hl) : 1;
    const score = eff === 0 ? 0 : 100 * bp * Math.exp(logSum / eff);
    return { rows, bp, hl, rl, score };
  }
  function charGrams(s, n) { const t = s.replace(/\s+/g, ""); const m = new Map(); for (let i = 0; i + n <= t.length; i++) { const g = t.slice(i, i + n); m.set(g, (m.get(g) || 0) + 1); } return m; }
  function chrf(hyp, ref, beta = 2) {
    let P = 0, R = 0, eff = 0;
    for (let n = 1; n <= 6; n++) {
      const hg = charGrams(hyp, n), rg = charGrams(ref, n);
      let ht = 0, rt = 0, m = 0; for (const c of hg.values()) ht += c; for (const c of rg.values()) rt += c;
      for (const [g, c] of hg) m += Math.min(c, rg.get(g) || 0);
      if (ht > 0 && rt > 0) { P += m / ht; R += m / rt; eff++; }
    }
    if (!eff) return 0; P /= eff; R /= eff; const b2 = beta * beta;
    return P + R === 0 ? 0 : 100 * (1 + b2) * P * R / (b2 * P + R);
  }
  const PRESETS = [
    ["Paraphrase: barely / hardly", "i can barely swim", "i can hardly swim"],
    ["Paraphrase: had / ate", "they had lunch together", "they ate lunch together"],
    ["Omission: 'for him' dropped", "to finish it in a day it would be impossible", "for him to finish it in a day would be impossible"],
    ["Two references", "they had lunch together", "they ate lunch together\nthey had lunch together"]
  ];
  const bleuLab = {
    title: "BLEU & chrF calculator",
    blurb: "Sentence-level scores computed the way sacreBLEU does (BLEU with exponential smoothing, chrF2 on characters 1–6). Your paper's numbers are corpus-level, pooled over 5,000 sentences.",
    mount(root) {
      const hyp = h("input", { id: "bl-h", class: "field" });
      const ref = h("textarea", { id: "bl-r", class: "field", rows: "3" });
      const norm = h("input", { id: "bl-n", type: "checkbox", checked: "" });
      const out = h("div");
      const presetRow = h("div", { class: "chips" });
      const load = (p) => { hyp.value = p[1]; ref.value = p[2]; render(); };
      PRESETS.forEach((p) => presetRow.append(h("button", { type: "button", class: "chip", text: p[0], onclick: () => load(p) })));
      const normalize = (s) => stripChars(s.toLowerCase(), PY_PUNCT).split(/\s+/).filter(Boolean).join(" ");
      function render() {
        let H = hyp.value, Rs = ref.value.split("\n").map((s) => s.trim()).filter(Boolean);
        if (norm.checked) { H = normalize(H); Rs = Rs.map(normalize); }
        clear(out);
        if (!H || !Rs.length) { out.append(h("p", { class: "fine", text: "Enter a hypothesis and at least one reference." })); return; }
        const b = bleu(H, Rs); const c = Math.max(...Rs.map((r) => chrf(H, r)));
        out.append(h("div", { class: "scores" },
          h("div", { class: "score" }, h("span", { class: "score-n", text: b.score.toFixed(1) }), h("span", { class: "score-l", text: "BLEU" })),
          h("div", { class: "score" }, h("span", { class: "score-n", text: c.toFixed(1) }), h("span", { class: "score-l", text: "chrF2" }))));
        const t = h("table", { class: "steps" }, h("tr", {}, ...["n-gram", "matched / total", "precision"].map((x) => h("th", { text: x }))));
        b.rows.forEach((r) => t.append(h("tr", {}, h("td", { text: `${r.n}-gram` }), h("td", { class: "mono", text: `${r.match} / ${r.total}` }),
          h("td", { class: "mono", text: r.p === null ? "n/a (no n-grams)" : (r.match === 0 ? `${(100 * r.p).toFixed(2)} (smoothed)` : (100 * r.p).toFixed(1)) }))));
        out.append(h("div", { class: "scroll-x" }, t),
          h("p", { class: "fine", text: `Brevity penalty ${b.bp.toFixed(3)} (hypothesis ${b.hl} words, closest reference ${b.rl}). One different word breaks every n-gram that contains it: watch how much more 4-gram precision drops than chrF.` }));
      }
      [hyp, ref, norm].forEach((el) => el.addEventListener("input", render));
      root.append(presetRow, h("label", { for: "bl-h", class: "lbl", text: "Hypothesis (model output)" }), hyp,
        h("label", { for: "bl-r", class: "lbl", text: "Reference(s), one per line" }), ref,
        h("label", { for: "bl-n", class: "ctl" }, norm, " normalize like the notebook (lowercase, strip punctuation)"), out);
      load(PRESETS[0]);
    }
  };

  window.LABS = { tokenizer, shift, masks, attention, shapes, greedy, bleu: bleuLab };
  window.LAB_ORDER = ["tokenizer", "shift", "masks", "attention", "shapes", "greedy", "bleu"];
  window.LAB_METRICS = { bleu, chrf };
})();
