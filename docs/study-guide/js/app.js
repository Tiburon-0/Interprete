(function () {
  "use strict";
  const $ = (sel, el = document) => el.querySelector(sel);
  const h = (tag, attrs, ...kids) => {
    const el = document.createElement(tag);
    if (attrs) for (const [k, v] of Object.entries(attrs)) {
      if (v == null || v === false) continue;
      if (k === "class") el.className = v;
      else if (k === "text") el.textContent = v;
      else if (k === "html") el.innerHTML = v; // static content authored in this artifact's own files only
      else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
      else el.setAttribute(k, v === true ? "" : v);
    }
    for (const kid of kids.flat()) if (kid != null) el.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
    return el;
  };
  const clear = (el) => { while (el.firstChild) el.removeChild(el.firstChild); };

  const CELLS = Object.fromEntries(window.NB_CELLS.map((c) => [c.id, c]));
  const CELL_ORDER = window.WALK_GROUPS.flatMap((g) => g.cells);
  const CONCEPT = Object.fromEntries(window.CONCEPTS.map((c) => [c.id, c]));

  // ---------------- State + persistence ----------------
  const state = { notes: {}, progress: { done: {}, conf: {}, road: {}, cards: {}, quiz: {} }, store: "pending", canWrite: true, loaded: false };
  let db = null, writeChain = Promise.resolve();
  const LS = "tsg-v1";
  const lsGet = () => { try { return JSON.parse(localStorage.getItem(LS) || "null"); } catch { return null; } };
  const lsSet = () => { try { localStorage.setItem(LS, JSON.stringify({ notes: state.notes, progress: state.progress })); } catch { /* storage unavailable */ } };

  function queueWrite(fn) {
    writeChain = writeChain.then(fn).catch((e) => {
      if (e && e.code === "invalid_argument") { state.canWrite = false; setStatus("Read-only: only the owner can save here."); refreshEditable(); }
      else if (e && e.code === "quota_exceeded") setStatus("Storage is full. Delete some notes to save new ones.");
      else setStatus("Couldn't save just now. Your text is still on screen; edit again to retry.");
    });
    return writeChain;
  }
  function saveNote(key, title, text) {
    state.notes[key] = { text, title, updatedAt: new Date().toISOString() };
    if (state.store === "db") queueWrite(() => db.collection("notes").doc(key).set({ text, title, updatedAt: state.notes[key].updatedAt })).then(() => setStatus("Saved"));
    else { lsSet(); setStatus("Saved in this browser"); }
  }
  let progTimer = null;
  function saveProgress() {
    clearTimeout(progTimer);
    progTimer = setTimeout(() => {
      const body = JSON.parse(JSON.stringify(state.progress));
      if (state.store === "db") queueWrite(() => db.doc("progress/main").set(body));
      else lsSet();
    }, 600);
  }
  function setStatus(t) { const s = $("#savestatus"); if (s) { s.textContent = t; s.dataset.t = Date.now(); } }

  async function initStore() {
    const local = lsGet();
    const fallback = () => {
      state.store = "local";
      if (local) { state.notes = local.notes || {}; Object.assign(state.progress, local.progress || {}); }
      state.loaded = true; setStatus("Notes save in this browser only"); render();
    };
    if (!window.claude || typeof window.claude.use !== "function") return fallback();
    try { db = await window.claude.use("db"); } catch { db = null; }
    if (!db) return fallback();
    state.store = "db";
    try {
      const user = await window.claude.use("user");
      if (user) { const own = await user.isOwner(); if (own === false) state.canWrite = false; }
    } catch { /* leave writable; a rejected write will flip it */ }
    const timer = setTimeout(() => { if (!state.loaded) { setStatus("Saved notes can't be reached yet"); } }, 10000);
    db.collection("notes").onSnapshot((snap) => {
      const next = {};
      snap.docs.forEach((d) => { const v = d.data(); if (v) next[d.id] = { text: String(v.text || ""), title: String(v.title || d.id), updatedAt: String(v.updatedAt || "") }; });
      const focused = document.activeElement && document.activeElement.dataset && document.activeElement.dataset.notekey;
      if (focused && state.notes[focused]) next[focused] = state.notes[focused]; // don't clobber what's being typed
      state.notes = next;
      if (!snap.metadata.fromCache) { state.loaded = true; clearTimeout(timer); }
      softRefresh();
    }, () => { clearTimeout(timer); setStatus("Saved notes are unavailable right now"); });
    db.doc("progress/main").onSnapshot((d) => {
      if (d.exists) { const v = d.data() || {}; state.progress = { done: { ...(v.done || {}) }, conf: { ...(v.conf || {}) }, road: { ...(v.road || {}) }, cards: JSON.parse(JSON.stringify(v.cards || {})), quiz: JSON.parse(JSON.stringify(v.quiz || {})) }; }
      softRefresh();
    }, () => {});
    setStatus(state.canWrite ? "Notes sync to your account" : "Read-only view");
    render();
  }

  // ---------------- Navigation ----------------
  function navModel() {
    return [
      { sect: "Start", items: [["home", "Overview"], ["kb", "My knowledge base"]] },
      ...window.WALK_GROUPS.map((g) => ({ sect: "Notebook · " + g.title, items: g.cells.map((id) => ["cell-" + id, window.WALK[id].title]) })),
      { sect: "Labs", items: window.LAB_ORDER.map((id) => ["lab-" + id, window.LABS[id].title]) },
      { sect: "Concepts", items: window.CONCEPTS.map((c) => ["concept-" + c.id, c.title]) },
      { sect: "Go further", items: [["foundations", "Foundations: MLP → LLM"], ["findings", "Verified findings"], ["paper", "Paper check"], ["roadmap", "Roadmap"], ["quiz", "Practice quiz"], ["cards", "Flashcards"]] }
    ];
  }
  function titleFor(route) {
    for (const s of navModel()) for (const [r, t] of s.items) if (r === route) return t;
    return "Overview";
  }
  function buildNav() {
    const nav = $("#nav"); clear(nav);
    const q = ($("#navsearch").value || "").trim().toLowerCase();
    for (const s of navModel()) {
      const items = s.items.filter(([r, t]) => !q || t.toLowerCase().includes(q) || searchText(r).includes(q));
      if (!items.length) continue;
      const ul = h("ul");
      for (const [r, t] of items) {
        const done = state.progress.done[r];
        ul.append(h("li", {}, h("a", { href: "#" + r, class: "navlink" + (current() === r ? " active" : ""), "aria-current": current() === r ? "page" : null },
          h("span", { class: "dot" + (done ? " done" : "") + (state.notes[r]?.text ? " noted" : ""), "aria-hidden": "true" }), h("span", { text: t }))));
      }
      nav.append(h("div", { class: "navsect" }, h("div", { class: "navhead", text: s.sect }), ul));
    }
  }
  const searchCache = {};
  function searchText(route) {
    if (searchCache[route]) return searchCache[route];
    let t = "";
    if (route.startsWith("cell-")) { const id = route.slice(5), w = window.WALK[id]; t = [w.summary, CELLS[id].code, ...(w.lines || []).map((l) => l[2]), ...(w.notice || [])].join(" "); }
    else if (route.startsWith("concept-")) t = CONCEPT[route.slice(8)].body;
    else if (route.startsWith("lab-")) t = window.LABS[route.slice(4)].blurb;
    t += " " + (state.notes[route]?.text || "");
    return (searchCache[route] = t.replace(/<[^>]+>/g, " ").toLowerCase());
  }

  const current = () => (location.hash || "#home").slice(1) || "home";

  // ---------------- Python highlighting ----------------
  const KW = new Set("def class return if else elif for in while import from as with not and or is None True False lambda try except finally raise pass break continue yield global".split(" "));
  function highlightLine(line) {
    const frag = document.createDocumentFragment();
    const re = /(#.*$)|([rfb]?("[^"]*"?|'[^']*'?))|(\b\d[\d_.]*(?:e-?\d+)?\b)|([A-Za-z_][A-Za-z0-9_]*)|(\s+)|(.)/g;
    let m;
    while ((m = re.exec(line))) {
      let cls = null;
      if (m[1]) cls = "c"; else if (m[2]) cls = "s"; else if (m[4]) cls = "n";
      else if (m[5]) cls = KW.has(m[5]) ? "k" : /^(self|super|print|len|range|list|set|dict|zip|sum|round|next|iter)$/.test(m[5]) ? "b" : (line[re.lastIndex] === "(" ? "f" : null);
      frag.append(cls ? h("span", { class: "t-" + cls, text: m[0] }) : document.createTextNode(m[0]));
    }
    return frag;
  }

  // ---------------- Shared blocks ----------------
  function progressBar() {
    const done = CELL_ORDER.filter((id) => state.progress.done["cell-" + id]).length;
    return { done, total: CELL_ORDER.length };
  }
  function understoodToggle(route) {
    const wrap = h("div", { class: "under" });
    const done = !!state.progress.done[route];
    const conf = state.progress.conf[route] || 0;
    const b = h("button", { type: "button", class: "btn" + (done ? " on" : ""), "aria-pressed": String(done), disabled: !state.canWrite || null,
      text: done ? "Understood" : "Mark as understood",
      onclick: () => { if (done) delete state.progress.done[route]; else state.progress.done[route] = true; saveProgress(); render(); } });
    const stars = h("div", { class: "conf", role: "group", "aria-label": "Confidence" }, h("span", { class: "fine", text: "Confidence" }));
    [1, 2, 3].forEach((n) => stars.append(h("button", { type: "button", class: "pip" + (conf >= n ? " on" : ""), "aria-label": `${n} of 3`, disabled: !state.canWrite || null,
      onclick: () => { state.progress.conf[route] = conf === n ? 0 : n; saveProgress(); render(); } })));
    wrap.append(b, stars);
    return wrap;
  }
  function notesBox(route, title) {
    const ta = h("textarea", { id: "note-" + route, class: "field notes", rows: "6", "data-notekey": route, placeholder: "Your own explanation, in your own words. Questions you still have. Connections to the paper…", readonly: !state.canWrite || null });
    ta.value = state.notes[route]?.text || "";
    let t = null;
    ta.addEventListener("input", () => { setStatus("Typing…"); clearTimeout(t); t = setTimeout(() => { saveNote(route, title, ta.value); searchCache[route] = null; }, 1200); });
    ta.addEventListener("blur", () => { if ((state.notes[route]?.text || "") !== ta.value) { clearTimeout(t); saveNote(route, title, ta.value); } });
    return h("section", { class: "panel notesbox" }, h("h3", {}, h("label", { for: "note-" + route, text: "My notes" })), ta,
      h("p", { class: "fine", text: state.store === "db" ? "Saved to your account automatically. All notes are collected in My knowledge base." : "Saved in this browser. All notes are collected in My knowledge base." }));
  }
  function questionsBlock(qs) {
    if (!qs || !qs.length) return null;
    const sec = h("section", { class: "panel" }, h("h3", { text: "Check yourself" }), h("p", { class: "fine", text: "Answer out loud or in your notes first, then reveal." }));
    qs.forEach((item, i) => {
      const q = Array.isArray(item) ? item[0] : item.q, a = Array.isArray(item) ? item[1] : item.a;
      const ans = h("div", { class: "answer", hidden: true, html: a });
      const btn = h("button", { type: "button", class: "btn ghost small", text: "Reveal answer", "aria-expanded": "false",
        onclick: () => { ans.hidden = !ans.hidden; btn.textContent = ans.hidden ? "Reveal answer" : "Hide answer"; btn.setAttribute("aria-expanded", String(!ans.hidden)); } });
      sec.append(h("div", { class: "qa" }, h("div", { class: "q" }, h("span", { class: "qn", text: "Q" + (i + 1) }), h("div", { html: q })), btn, ans));
    });
    return sec;
  }
  // ---------------- Multiple choice ----------------
  const QUIZ = window.QUIZ || [];
  const QUIZ_BY_ID = Object.fromEntries(QUIZ.map((q) => [q.id, q]));
  const QUIZ_BY_ROUTE = {};
  QUIZ.forEach((q) => (QUIZ_BY_ROUTE[q.route] ||= []).push(q));
  const quizUI = {}; // per question on screen: { order: shuffled option indexes, picked: option index or null }
  function shuffled(n) {
    const a = [...Array(n).keys()];
    for (let i = n - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
    return a;
  }
  function recordAnswer(q, ok) {
    const s = state.progress.quiz[q.id] || { n: 0, ok: 0 };
    state.progress.quiz[q.id] = { n: s.n + 1, ok: s.ok + (ok ? 1 : 0), last: ok ? 1 : 0, t: Date.now() };
    if (state.canWrite) saveProgress();
  }
  function quizTally(qs) {
    const P = state.progress.quiz;
    return { right: qs.filter((q) => P[q.id]?.last === 1).length, missed: qs.filter((q) => P[q.id]?.last === 0).length, seen: qs.filter((q) => P[q.id]).length };
  }
  // One question. Options are shuffled per showing; after a pick, every option shows why it's right or wrong.
  // opts.onAnswer replaces the in-place redraw (the practice page re-renders itself); opts.retry=false hides "Try again".
  function mcq(q, label, opts = {}) {
    const ui = (quizUI[q.id] ||= { order: shuffled(q.opts.length), picked: null });
    const box = h("div", { class: "mcq" });
    const draw = (focusPicked) => {
      clear(box);
      const answered = ui.picked !== null;
      box.append(h("div", { class: "q" }, h("span", { class: "qn", text: label }), h("div", { html: q.q })));
      const list = h("div", { class: "opts", role: "group", "aria-label": "Answer choices" });
      ui.order.forEach((oi, k) => {
        const [text, why] = q.opts[oi];
        const isRight = oi === q.a, isPicked = oi === ui.picked;
        const mark = answered && isRight ? "✓" : answered && isPicked ? "✗" : "ABCD"[k];
        const b = h("button", { type: "button", class: "opt" + (answered ? (isRight ? " right" : isPicked ? " wrong" : " other") : "") + (isPicked ? " picked" : ""),
          "aria-disabled": answered ? "true" : null,
          onclick: () => {
            if (ui.picked !== null) return;
            ui.picked = oi; recordAnswer(q, oi === q.a);
            if (opts.onAnswer) opts.onAnswer(); else draw(true);
          } },
          h("span", { class: "optk mono", "aria-hidden": "true", text: mark }),
          h("span", { class: "optt" }, h("span", { html: text }),
            answered && isRight ? h("span", { class: "sr", text: " (correct answer)" }) : null,
            answered && isPicked && !isRight ? h("span", { class: "sr", text: " (your answer, incorrect)" }) : null,
            answered ? h("span", { class: "optw", html: why }) : null));
        list.append(b);
      });
      box.append(list);
      if (answered) {
        const ok = ui.picked === q.a;
        box.append(h("div", { class: "mcqfoot", role: "status" },
          h("span", { class: "strong " + (ok ? "okline" : "badline"), text: ok ? "Correct." : "Not quite. The right answer is marked ✓." }),
          opts.retry === false ? null : h("button", { type: "button", class: "btn ghost small", text: "Try again",
            onclick: () => { ui.order = shuffled(q.opts.length); ui.picked = null; draw(); box.querySelector(".opt").focus(); } })));
      }
      if (focusPicked) { const p = box.querySelector(".opt.picked"); if (p) p.focus(); }
    };
    draw();
    return box;
  }
  function quizBlock(route) {
    const qs = QUIZ_BY_ROUTE[route];
    if (!qs || !qs.length) return null;
    const t = quizTally(qs);
    const sec = h("section", { class: "panel" },
      h("div", { class: "ftop" }, h("h3", { text: "Quick quiz" }), t.seen ? h("span", { class: "fine mono", text: `${t.right} / ${qs.length} right on your last try` }) : null),
      h("p", { class: "fine", text: "Pick an answer to see why each choice is right or wrong. Practice quiz mixes these with every other section." }));
    qs.forEach((q, i) => sec.append(mcq(q, "Q" + (i + 1))));
    return sec;
  }

  function linkChips(links) {
    if (!links || !links.length) return null;
    const box = h("div", { class: "chips" }, h("span", { class: "fine", text: "Go deeper:" }));
    for (const l of links) {
      const [kind, id] = l.split(":");
      const route = id ? `${kind}-${id}` : kind;
      box.append(h("a", { class: "chip", href: "#" + route, text: (kind === "lab" ? "Lab · " : kind === "concept" ? "" : "") + titleFor(route) }));
    }
    return box;
  }

  // ---------------- Ask Claude ----------------
  let samplePromise = null;
  function askBox(route, title, contextText) {
    const sec = h("section", { class: "panel ask", hidden: true });
    const ta = h("textarea", { id: "ask-" + route, class: "field", rows: "2", placeholder: "Ask about this section, e.g. \"Why does line 11 drop the last token?\"" });
    const out = h("div", { class: "answerbox", "aria-live": "polite" });
    const note = h("p", { class: "fine" });
    const go = h("button", { type: "button", class: "btn", text: "Ask Claude" });
    const stop = h("button", { type: "button", class: "btn ghost", text: "Stop", hidden: true });
    const keep = h("button", { type: "button", class: "btn ghost", text: "Add to my notes", hidden: true });
    let ctl = null, lastQ = "", lastA = "";
    sec.append(h("h3", {}, h("label", { for: "ask-" + route, text: "Ask Claude about this" })), ta, h("div", { class: "controls" }, go, stop, keep), out, note);
    (samplePromise ||= (window.claude && window.claude.use ? window.claude.use("sample").catch(() => null) : Promise.resolve(null))).then((sample) => {
      if (!sample) return;
      sec.hidden = false;
      go.addEventListener("click", async () => {
        const q = ta.value.trim(); if (!q) { ta.focus(); return; }
        ctl = new AbortController(); go.disabled = true; stop.hidden = false; keep.hidden = true; note.textContent = "";
        out.textContent = "Thinking…";
        const myNotes = (state.notes[route]?.text || "").slice(0, 2000);
        const prompt = [
          "You are a patient tutor helping a student who built an Italian→English Transformer (Keras) understand their own code. Teach the why, plainly, in under 250 words unless the question needs more. Refer to line numbers when useful. Don't rewrite their code for them; explain, then end with one short question that checks understanding.",
          "", "SECTION: " + title, "", contextText.slice(0, 9000),
          myNotes ? "\nTHE STUDENT'S OWN NOTES ON THIS SECTION:\n" + myNotes : "",
          "\nQUESTION: " + q
        ].join("\n");
        try {
          const res = await sample(prompt, { signal: ctl.signal, onText: ({ text }) => { out.textContent = text; } });
          lastQ = q; lastA = res.text; keep.hidden = !state.canWrite;
          if (res.truncated) note.textContent = "The answer was cut short. Ask a narrower question.";
        } catch (e) {
          out.textContent = (e && e.text) || "";
          const code = e && e.code;
          if (code === "not_granted" || code === "sampling_disabled" || code === "capability_disabled" || code === "capability_removed" || code === "not_declared") { sec.hidden = true; }
          else if (code === "rate_limited") note.textContent = "Too many questions in a short time. Try again in a few minutes.";
          else if (code === "refused") { out.textContent = ""; note.textContent = "Claude couldn't answer that. Try rephrasing."; }
          else if (code !== "cancelled") note.textContent = "The answer didn't come through. Ask again.";
        } finally { go.disabled = false; stop.hidden = true; }
      });
      stop.addEventListener("click", () => ctl && ctl.abort());
      keep.addEventListener("click", () => {
        const prev = state.notes[route]?.text || "";
        const add = `${prev ? prev + "\n\n" : ""}Q: ${lastQ}\nA (Claude): ${lastA}`;
        saveNote(route, title, add);
        const box = document.getElementById("note-" + route); if (box) box.value = add;
        keep.hidden = true; note.textContent = "Added to your notes.";
      });
    });
    return sec;
  }

  // ---------------- Pages ----------------
  function pageHome(main) {
    const p = progressBar();
    const nextId = CELL_ORDER.find((id) => !state.progress.done["cell-" + id]) || CELL_ORDER[0];
    const notesCount = Object.values(state.notes).filter((n) => n.text && n.text.trim()).length;
    main.append(
      h("header", { class: "hero" },
        h("p", { class: "eyebrow", text: "Study guide · italiano → inglese" }),
        h("h1", { text: "Your Transformer, line by line" }),
        h("p", { class: "lede", text: "Every cell of your translation notebook explained, a dozen labs (most built from your trained weights: embeddings, attention maps, output probabilities), the theory behind each step, and findings tested against your actual code. Write your own notes as you go; they collect into a knowledge base you keep improving." }),
        h("div", { class: "herorow" },
          h("a", { class: "btn", href: "#cell-" + nextId, text: p.done ? "Continue: " + window.WALK[nextId].title : "Start with the data" }),
          h("a", { class: "btn ghost", href: "#quiz", text: "Practice quiz" }),
          h("a", { class: "btn ghost", href: "#findings", text: "What the checks found" }))),
      h("div", { class: "stats" },
        stat(`${p.done} / ${p.total}`, "notebook cells understood"),
        stat(String(notesCount), "sections with your notes"),
        stat(`${quizTally(QUIZ).right} / ${QUIZ.length}`, "quiz questions right"),
        stat(String(Object.values(state.progress.cards).filter((c) => c.box >= 4).length) + " / " + window.CARDS.length, "flashcards mastered"),
        stat(String(Object.keys(state.progress.road).filter((k) => state.progress.road[k]).length) + " / " + window.ROADMAP.length, "roadmap steps done")));
    const groups = h("div", { class: "groups" });
    for (const g of window.WALK_GROUPS) {
      const done = g.cells.filter((id) => state.progress.done["cell-" + id]).length;
      const card = h("a", { class: "gcard", href: "#cell-" + g.cells[0] },
        h("div", { class: "gtop" }, h("span", { class: "gname", text: g.title }), h("span", { class: "gcount mono", text: `${done}/${g.cells.length}` })),
        h("div", { class: "meter" }, h("span", { style: `width:${(100 * done) / g.cells.length}%` })),
        h("ul", { class: "glist" }, ...g.cells.map((id) => h("li", { class: state.progress.done["cell-" + id] ? "done" : "", text: window.WALK[id].title }))));
      groups.append(card);
    }
    main.append(h("h2", { text: "The notebook" }), groups);
    const labs = h("div", { class: "labgrid" });
    for (const id of window.LAB_ORDER) labs.append(h("a", { class: "labcard", href: "#lab-" + id }, h("span", { class: "labname", text: window.LABS[id].title }), h("span", { class: "fine", text: window.LABS[id].blurb })));
    main.append(h("h2", { text: "Labs" }), labs);
    main.append(h("section", { class: "panel how" }, h("h3", { text: "How to use this" }),
      h("ol", {}, h("li", { text: "Read a cell's summary, then click the line notes (or the highlighted code lines) one at a time." }),
        h("li", { text: "Take the Quick quiz: after each pick, every option explains why it's right or wrong." }),
        h("li", { text: "Answer the Check yourself questions before revealing. Write what you got wrong in My notes." }),
        h("li", { text: "Every few days, run a Practice quiz. It mixes all sections and brings back what you missed first." }),
        h("li", { text: "Follow the Go deeper links into the labs and concepts when a line doesn't click." }),
        h("li", { text: "Mark the cell understood and rate your confidence. Low-confidence cells are the ones to revisit." }),
        h("li", { text: "Use Ask Claude (where available) for follow-ups; add good answers to your notes." }))));
  }
  const stat = (n, l) => h("div", { class: "stat" }, h("span", { class: "stat-n", text: n }), h("span", { class: "stat-l", text: l }));

  function pageCell(main, id) {
    const w = window.WALK[id], c = CELLS[id], route = "cell-" + id;
    const group = window.WALK_GROUPS.find((g) => g.cells.includes(id));
    const idx = CELL_ORDER.indexOf(id);
    main.append(h("header", { class: "pagehead" },
      h("p", { class: "eyebrow", text: `Notebook · ${group.title} · cell ${idx + 1} of ${CELL_ORDER.length}` }),
      h("h1", { text: w.title }),
      h("p", { class: "firstline" }, h("span", { class: "fine", text: "Cell starting with " }), h("code", { text: c.first })),
      h("p", { class: "lede", html: w.summary }), understoodToggle(route)));
    for (const f of w.flags || []) main.append(h("div", { class: "callout " + (f.level === "bug" ? "bad" : f.level === "warn" ? "warn" : "info"), html: f.text }));

    const lines = c.code.split("\n");
    const noteOf = new Map();
    (w.lines || []).forEach((n, i) => { for (let L = n[0]; L <= n[1]; L++) if (!noteOf.has(L)) noteOf.set(L, i); });
    const codeEl = h("div", { class: "code", role: "region", "aria-label": "Cell code" });
    const lineEls = [];
    lines.forEach((ln, i) => {
      const L = i + 1, ni = noteOf.get(L);
      const row = h("div", { class: "cl" + (ni !== undefined ? " has" : ""), "data-note": ni !== undefined ? String(ni) : null },
        h("span", { class: "ln", text: String(L) }), h("span", { class: "lc" }, highlightLine(ln)));
      if (ni !== undefined) row.addEventListener("click", () => focusNote(ni, true));
      lineEls.push(row); codeEl.append(row);
    });
    const notesEl = h("ol", { class: "lnotes" });
    const noteEls = (w.lines || []).map((n, i) => {
      const li = h("li", { tabindex: "0", "data-i": String(i) },
        h("span", { class: "lrange mono", text: n[0] === n[1] ? `L${n[0]}` : `L${n[0]}–${n[1]}` }), h("div", { html: n[2] }));
      li.addEventListener("click", () => focusNote(i, false));
      li.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); focusNote(i, false); } });
      notesEl.append(li); return li;
    });
    function focusNote(i, fromCode) {
      const n = w.lines[i];
      lineEls.forEach((el, k) => el.classList.toggle("lit", k + 1 >= n[0] && k + 1 <= n[1]));
      noteEls.forEach((el, k) => el.classList.toggle("lit", k === i));
      if (fromCode) noteEls[i].scrollIntoView({ block: "nearest", behavior: "smooth" });
      else lineEls[n[0] - 1].scrollIntoView({ block: "nearest", behavior: "smooth" });
    }
    main.append(h("div", { class: "codewrap" },
      h("div", { class: "codecol" }, h("div", { class: "scroll-x" }, codeEl)),
      h("div", { class: "notecol" }, h("h3", { text: "Line notes" }), notesEl)));
    if (c.output) {
      const det = h("details", { class: "output" }, h("summary", { text: "Saved output from your last run" }), h("pre", { text: c.output }));
      if (id !== "batchprint") det.open = true;
      main.append(det);
    }
    if (w.notice && w.notice.length) main.append(h("section", { class: "panel" }, h("h3", { text: "What to notice" }), h("ul", { class: "notice" }, ...w.notice.map((t) => h("li", { html: t })))));
    main.append(quizBlock(route), questionsBlock(w.questions), linkChips(w.links));
    const ctx = "CODE (line-numbered):\n" + lines.map((l, i) => `${i + 1}  ${l}`).join("\n") + "\n\nSAVED OUTPUT:\n" + (c.output || "(none)") + "\n\nGUIDE NOTES:\n" + (w.lines || []).map((n) => `L${n[0]}-${n[1]}: ${n[2].replace(/<[^>]+>/g, "")}`).join("\n");
    main.append(h("div", { class: "twocol" }, notesBox(route, w.title), askBox(route, w.title, ctx)));
    const prev = CELL_ORDER[idx - 1], next = CELL_ORDER[idx + 1];
    main.append(h("nav", { class: "pager", "aria-label": "Cell navigation" },
      prev ? h("a", { href: "#cell-" + prev, class: "btn ghost", text: "← " + window.WALK[prev].title }) : h("span"),
      next ? h("a", { href: "#cell-" + next, class: "btn", text: window.WALK[next].title + " →" }) : h("a", { href: "#findings", class: "btn", text: "Verified findings →" })));
  }

  function pageLab(main, id) {
    const lab = window.LABS[id], route = "lab-" + id;
    main.append(h("header", { class: "pagehead" }, h("p", { class: "eyebrow", text: "Lab" }), h("h1", { text: lab.title }), h("p", { class: "lede", text: lab.blurb }), understoodToggle(route)));
    const area = h("section", { class: "panel lab" }); main.append(area);
    try { lab.mount(area); } catch (e) { area.append(h("p", { class: "callout bad", text: "This lab failed to start. Reload the page to try again." })); }
    main.append(h("div", { class: "twocol" }, notesBox(route, "Lab · " + lab.title), askBox(route, "Lab · " + lab.title, lab.blurb)));
  }

  function pageConcept(main, id) {
    const c = CONCEPT[id], route = "concept-" + id;
    main.append(h("header", { class: "pagehead" }, h("p", { class: "eyebrow", text: "Concept · " + c.tag }), h("h1", { text: c.title }), understoodToggle(route)),
      h("article", { class: "prose panel", html: c.body }), quizBlock(route), questionsBlock(c.qs),
      h("div", { class: "twocol" }, notesBox(route, c.title), askBox(route, c.title, c.body.replace(/<[^>]+>/g, " "))));
  }

  function pageFoundations(main) {
    main.append(h("header", { class: "pagehead" }, h("p", { class: "eyebrow", text: "Foundations track" }), h("h1", { text: "From dense layers to LLMs" }),
      h("p", { class: "lede", text: "Each architecture fixed a limit of the one before it. Read it as one story ending at your model, then do each 'build' exercise." })));
    const tl = h("ol", { class: "timeline" });
    for (const f of window.FOUNDATIONS) {
      const route = "found-" + f.id;
      tl.append(h("li", { class: "tl" },
        h("div", { class: "tl-era mono", text: f.era }),
        h("div", { class: "tl-body panel" }, h("h3", { text: f.title }), h("p", { class: "fine", text: "In your work: " + f.you }), h("p", { html: f.body }),
          h("div", { class: "build" }, h("b", { text: "Build: " }), h("span", { html: f.build })),
          h("label", { class: "ctl" }, (() => { const cb = h("input", { type: "checkbox", disabled: !state.canWrite || null }); cb.checked = !!state.progress.done[route]; cb.addEventListener("change", () => { if (cb.checked) state.progress.done[route] = true; else delete state.progress.done[route]; saveProgress(); }); return cb; })(), " I can explain this"))));
    }
    main.append(tl, notesBox("foundations", "Foundations"));
  }

  function pageFindings(main) {
    main.append(h("header", { class: "pagehead" }, h("p", { class: "eyebrow", text: "Tested against your code" }), h("h1", { text: "Verified findings" }),
      h("p", { class: "lede", text: "Each item was checked by running your own cell code on fresh, untrained copies of your layers on the CPU, or by reading the notebook source. No model was retrained and none of your files were changed." })));
    for (const f of window.FINDINGS) {
      main.append(h("section", { class: "panel finding " + f.level },
        h("div", { class: "ftop" }, h("span", { class: "badge " + f.level, text: { bug: "Bug", warn: "Fix", info: "Note", ok: "Confirmed" }[f.level] }), h("h3", { text: f.title })),
        h("dl", {}, h("dt", { text: "What" }), h("dd", { html: f.what }), h("dt", { text: "How it was checked" }), h("dd", { html: f.how }),
          h("dt", { text: "Why it matters" }), h("dd", { html: f.why }), h("dt", { text: "Next" }), h("dd", { html: f.next }))));
    }
    main.append(notesBox("findings", "Verified findings"));
  }

  function pagePaper(main) {
    main.append(h("header", { class: "pagehead" }, h("p", { class: "eyebrow", text: "RESEARCH.md" }), h("h1", { text: "Paper check" }),
      h("p", { class: "lede", text: "Places where the paper and the code disagree, or where a claim needs a source. These are facts to work from; the wording stays yours." })));
    for (const p of window.PAPER) {
      main.append(h("section", { class: "panel pcheck" },
        h("div", { class: "ftop" }, h("span", { class: "badge " + (p.sev === "fix" ? "bug" : p.sev === "add" ? "info" : "warn"), text: { fix: "Correct", add: "Add", clarify: "Clarify" }[p.sev] }), h("h3", { text: p.where })),
        h("blockquote", { text: p.quote }), h("p", { text: p.issue }), h("p", { class: "fine", text: "Source: " + p.fact })));
    }
    main.append(notesBox("paper", "Paper check"));
  }

  function pageRoadmap(main) {
    main.append(h("header", { class: "pagehead" }, h("p", { class: "eyebrow", text: "What to build next" }), h("h1", { text: "Roadmap" }),
      h("p", { class: "lede", text: "Ordered by value for effort. The first three use the verified findings directly; each is one controlled change you can report." })));
    const ol = h("ol", { class: "road" });
    for (const r of window.ROADMAP) {
      const cb = h("input", { type: "checkbox", id: "rd-" + r.id, disabled: !state.canWrite || null });
      cb.checked = !!state.progress.road[r.id];
      cb.addEventListener("change", () => { state.progress.road[r.id] = cb.checked; saveProgress(); });
      ol.append(h("li", { class: "panel" }, h("label", { for: "rd-" + r.id, class: "rtop" }, cb, h("span", { class: "rtitle", text: r.title }), h("span", { class: "size mono", text: r.size })), h("p", { class: "fine", text: r.why })));
    }
    main.append(ol, notesBox("roadmap", "Roadmap"));
  }

  // Practice quiz: a mixed session. Questions missed last time come first, then new ones, then ones you got right longest ago.
  let practice = null, quizTopic = "all", quizSize = 10;
  function quizTopics() { return [["all", "Everything"], ...window.WALK_GROUPS.map((g) => [g.id, g.title]), ["concepts", "Concepts"]]; }
  function quizGroupOf(route) {
    if (route.startsWith("concept-")) return "concepts";
    const g = window.WALK_GROUPS.find((x) => x.cells.includes(route.slice(5)));
    return g ? g.id : "other";
  }
  function startPractice(ids) {
    if (!ids) {
      const P = state.progress.quiz;
      const pool = QUIZ.filter((q) => quizTopic === "all" || quizGroupOf(q.route) === quizTopic);
      const rank = (q) => (!P[q.id] ? 1 : P[q.id].last === 0 ? 0 : 2);
      ids = pool.map((q) => [rank(q), P[q.id]?.t || 0, Math.random(), q.id])
        .sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]).slice(0, quizSize).map((x) => x[3]);
      // new questions sort randomly (they share t = 0), so topics come interleaved rather than in blocks
    }
    ids.forEach((id) => delete quizUI[id]);
    practice = { ids, pos: 0 };
    render(); window.scrollTo(0, 0);
  }
  function pageQuiz(main) {
    const t = quizTally(QUIZ);
    main.append(h("header", { class: "pagehead" }, h("p", { class: "eyebrow", text: "Retrieval practice" }), h("h1", { text: "Practice quiz" }),
      h("p", { class: "lede", text: "Multiple-choice questions from every notebook cell and concept, mixed together. Questions you missed last time come back first. After each answer, every option explains why it's right or wrong." })),
      h("div", { class: "stats" }, stat(`${t.seen} / ${QUIZ.length}`, "questions answered"), stat(String(t.right), "right on your last try"), stat(String(t.missed), "missed last time: these come first")));

    if (!practice) {
      const seg = h("div", { class: "seg", role: "group", "aria-label": "Topic" });
      for (const [id, label] of quizTopics()) {
        const n = QUIZ.filter((q) => id === "all" || quizGroupOf(q.route) === id).length;
        seg.append(h("button", { type: "button", class: "seg-b", "aria-pressed": String(quizTopic === id), text: `${label} (${n})`, onclick: () => { quizTopic = id; render(); } }));
      }
      const size = h("div", { class: "seg", role: "group", "aria-label": "Session length" });
      for (const n of [10, 20, 0]) size.append(h("button", { type: "button", class: "seg-b", "aria-pressed": String(quizSize === (n || Infinity)), text: n ? `${n} questions` : "All of them",
        onclick: () => { quizSize = n || Infinity; render(); } }));
      main.append(h("section", { class: "panel" }, h("h3", { text: "Start a session" }),
        h("p", { class: "lbl", text: "Topic" }), seg, h("p", { class: "lbl", text: "Length" }), size,
        h("div", { class: "controls" }, h("button", { type: "button", class: "btn", text: "Start", onclick: () => startPractice() }))));
      return;
    }

    const { ids } = practice;
    if (practice.pos >= ids.length) {
      const missed = ids.filter((id) => quizUI[id]?.picked !== QUIZ_BY_ID[id].a);
      const right = ids.length - missed.length;
      const sec = h("section", { class: "panel" }, h("h3", { text: `Session done: ${right} of ${ids.length} right` }));
      if (missed.length) {
        sec.append(h("p", { text: "Review these, then try them again:" }),
          h("ul", { class: "notice" }, ...missed.map((id) => { const q = QUIZ_BY_ID[id]; return h("li", {}, h("span", { html: q.q }), " ", h("a", { href: "#" + q.route, text: "Open: " + titleFor(q.route) })); })));
      } else sec.append(h("p", { text: "Every answer right. Try another topic, or come back tomorrow: spacing out practice is what makes it stick." }));
      sec.append(h("div", { class: "controls" },
        missed.length ? h("button", { type: "button", class: "btn", text: `Retry the ${missed.length} missed`, onclick: () => startPractice(missed) }) : null,
        h("button", { type: "button", class: missed.length ? "btn ghost" : "btn", text: "New session", onclick: () => { practice = null; render(); } })));
      main.append(sec);
      return;
    }

    const q = QUIZ_BY_ID[ids[practice.pos]];
    const answered = quizUI[q.id]?.picked != null;
    const last = practice.pos === ids.length - 1;
    const card = h("section", { class: "panel" },
      h("div", { class: "ftop" }, h("span", { class: "eyebrow", style: "margin:0", text: `Question ${practice.pos + 1} of ${ids.length}` }), h("span", { class: "fine", text: titleFor(q.route) })),
      h("div", { class: "meter" }, h("span", { style: `width:${(100 * practice.pos) / ids.length}%` })),
      mcq(q, "Q", { retry: false, onAnswer: () => { const y = window.scrollY; render(); window.scrollTo(0, y); const n = $("#quiznext"); if (n) n.focus(); } }));
    if (answered) card.append(h("div", { class: "controls" },
      h("button", { type: "button", class: "btn", id: "quiznext", text: last ? "See results" : "Next question →", onclick: () => { practice.pos++; render(); window.scrollTo(0, 0); } }),
      h("a", { class: "btn ghost", href: "#" + q.route, text: "Open this section" })));
    main.append(card, h("div", { class: "controls" }, h("button", { type: "button", class: "linkbtn", text: "End session", onclick: () => { practice = null; render(); } })));
  }

  let deck = null, deckPos = 0, flipped = false;
  function pageCards(main) {
    const boxes = state.progress.cards;
    if (!deck) { deck = window.CARDS.map((c, i) => i).sort((a, b) => (boxes[a]?.box || 0) - (boxes[b]?.box || 0) || Math.random() - 0.5); deckPos = 0; flipped = false; }
    const i = deck[deckPos % deck.length], card = window.CARDS[i], box = boxes[i]?.box || 0;
    const counts = [0, 0, 0, 0, 0, 0]; window.CARDS.forEach((c, k) => counts[Math.min(5, boxes[k]?.box || 0)]++);
    main.append(h("header", { class: "pagehead" }, h("p", { class: "eyebrow", text: "Spaced repetition" }), h("h1", { text: "Flashcards" }),
      h("p", { class: "lede", text: "Cards you miss go back to box 1 and come up first next time. A card in box 4 or 5 counts as mastered." })));
    main.append(h("div", { class: "boxes" }, ...counts.map((n, b) => h("div", { class: "boxc" }, h("span", { class: "mono", text: String(n) }), h("span", { class: "fine", text: b === 0 ? "new" : "box " + b })))));
    const face = h("button", { type: "button", class: "flash" + (flipped ? " flipped" : ""), "aria-live": "polite", onclick: () => { flipped = !flipped; render(); } },
      h("span", { class: "fine", text: `Card ${(deckPos % deck.length) + 1} of ${deck.length} · ${box ? "box " + box : "new"}` }),
      h("span", { class: "fq", text: card[0] }), flipped ? h("span", { class: "fa", text: card[1] }) : h("span", { class: "fine", text: "Tap to reveal" }));
    const grade = (ok) => { boxes[i] = { box: ok ? Math.min(5, box + 1) : 1 }; saveProgress(); deckPos++; flipped = false; render(); };
    main.append(face, h("div", { class: "controls center" },
      h("button", { type: "button", class: "btn ghost", text: "Again", disabled: !flipped || !state.canWrite || null, onclick: () => grade(false) }),
      h("button", { type: "button", class: "btn", text: "Got it", disabled: !flipped || !state.canWrite || null, onclick: () => grade(true) }),
      h("button", { type: "button", class: "btn ghost", text: "Skip", onclick: () => { deckPos++; flipped = false; render(); } })));
  }

  function pageKB(main) {
    main.append(h("header", { class: "pagehead" }, h("p", { class: "eyebrow", text: "Everything you've written" }), h("h1", { text: "My knowledge base" }),
      h("p", { class: "lede", text: "Your notes from every section in notebook order. Copy them as Markdown to paste into your repo, or ask Claude Code to read them and update the guide." })));
    const order = ["home", ...CELL_ORDER.map((c) => "cell-" + c), ...window.LAB_ORDER.map((l) => "lab-" + l), ...window.CONCEPTS.map((c) => "concept-" + c.id), "foundations", "findings", "paper", "roadmap"];
    const keys = Object.keys(state.notes).filter((k) => state.notes[k].text && state.notes[k].text.trim()).sort((a, b) => (order.indexOf(a) + 1 || 999) - (order.indexOf(b) + 1 || 999));
    const md = keys.map((k) => `## ${state.notes[k].title || titleFor(k)}\n\n${state.notes[k].text.trim()}\n`).join("\n");
    const copyStatus = h("span", { class: "fine", "aria-live": "polite" });
    const pre = h("textarea", { class: "field", rows: "4", readonly: true, "aria-label": "All notes as Markdown", hidden: true });
    main.append(h("div", { class: "controls" },
      h("button", { type: "button", class: "btn", text: "Copy all as Markdown", disabled: !keys.length || null, onclick: async () => {
        try { await navigator.clipboard.writeText("# Transformer study notes\n\n" + md); copyStatus.textContent = "Copied."; }
        catch { pre.hidden = false; pre.value = "# Transformer study notes\n\n" + md; pre.select(); copyStatus.textContent = "Select-all is ready: press Ctrl/Cmd+C."; }
      } }), copyStatus), pre);
    const lows = Object.entries(state.progress.conf).filter(([, v]) => v === 1).map(([k]) => k);
    if (lows.length) main.append(h("section", { class: "panel" }, h("h3", { text: "Low confidence: revisit these" }), h("div", { class: "chips" }, ...lows.map((k) => h("a", { class: "chip", href: "#" + k, text: titleFor(k) })))));
    const missedRoutes = [...new Set(QUIZ.filter((q) => state.progress.quiz[q.id]?.last === 0).map((q) => q.route))];
    if (missedRoutes.length) main.append(h("section", { class: "panel" }, h("h3", { text: "Quiz questions you missed last time" }),
      h("div", { class: "chips" }, ...missedRoutes.map((k) => h("a", { class: "chip", href: "#" + k, text: titleFor(k) })), h("a", { class: "chip", href: "#quiz", text: "Practice quiz →" }))));
    if (!keys.length) main.append(h("section", { class: "panel empty" }, h("h3", { text: "No notes yet" }), h("p", { text: "Open any notebook cell and write in the My notes box. Each note appears here, in notebook order." }), h("a", { class: "btn", href: "#cell-load", text: "Start with Load the dataset" })));
    for (const k of keys) {
      const n = state.notes[k];
      main.append(h("section", { class: "panel kbnote" }, h("div", { class: "ftop" }, h("a", { href: "#" + k, class: "kbtitle", text: n.title || titleFor(k) }), h("span", { class: "fine mono", text: n.updatedAt ? n.updatedAt.slice(0, 10) : "" })), h("p", { class: "kbtext", text: n.text })));
    }
  }

  // ---------------- Render ----------------
  function render() {
    const r = current(); const main = $("#main"); clear(main);
    if (r.startsWith("cell-") && window.WALK[r.slice(5)]) pageCell(main, r.slice(5));
    else if (r.startsWith("lab-") && window.LABS[r.slice(4)]) pageLab(main, r.slice(4));
    else if (r.startsWith("concept-") && CONCEPT[r.slice(8)]) pageConcept(main, r.slice(8));
    else if (r === "foundations") pageFoundations(main);
    else if (r === "findings") pageFindings(main);
    else if (r === "paper") pagePaper(main);
    else if (r === "roadmap") pageRoadmap(main);
    else if (r === "cards") pageCards(main);
    else if (r === "quiz") pageQuiz(main);
    else if (r === "kb") pageKB(main);
    else pageHome(main);
    buildNav();
    const p = progressBar(); $("#topprog").style.width = (100 * p.done) / p.total + "%";
    document.title = (r === "home" ? "" : titleFor(r) + " · ") + "Transformer Field Guide";
  }
  function refreshEditable() { render(); }
  let syncRenders = 0; // the first notes snapshot and the first progress snapshot each get one full render
  function softRefresh() {
    // Synced data arrived. Update what shows it without wiping open answers, lab state or text being typed.
    searchCache && Object.keys(searchCache).forEach((k) => delete searchCache[k]);
    buildNav();
    const p = progressBar(); $("#topprog").style.width = (100 * p.done) / p.total + "%";
    const a = document.activeElement;
    const typing = a && (a.tagName === "TEXTAREA" || (a.tagName === "INPUT" && a.type !== "checkbox") || a.tagName === "SELECT");
    const r = current();
    const summaryPage = r === "home" || r === "kb" || r === "roadmap" || r === "foundations";
    if (!typing && (syncRenders < 2 || summaryPage) && !r.startsWith("lab-") && r !== "cards") {
      syncRenders++; const y = window.scrollY; render(); window.scrollTo(0, y); return;
    }
    const ta = document.querySelector("textarea[data-notekey]");
    if (ta && document.activeElement !== ta) { const v = state.notes[ta.dataset.notekey]?.text || ""; if (ta.value !== v) ta.value = v; }
  }

  window.addEventListener("hashchange", () => {
    deck = r0() === "cards" ? deck : null;
    // Questions start fresh on each page visit; a practice session in progress keeps its answers.
    for (const id of Object.keys(quizUI)) if (!practice || !practice.ids.includes(id)) delete quizUI[id];
    render(); window.scrollTo(0, 0); $("#shell").classList.remove("navopen");
  });
  const r0 = () => current();
  document.addEventListener("DOMContentLoaded", () => {
    $("#navsearch").addEventListener("input", buildNav);
    $("#menubtn").addEventListener("click", () => { const s = $("#shell"); s.classList.toggle("navopen"); $("#menubtn").setAttribute("aria-expanded", String(s.classList.contains("navopen"))); });
    render();
    initStore();
  });
})();
