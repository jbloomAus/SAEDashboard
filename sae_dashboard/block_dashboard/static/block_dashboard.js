/*
 * Block dashboard viewer for block-sparse featurizers (BSFs).
 *
 * Reads the files written by sae_dashboard.block_dashboard (data/manifest.json,
 * data/vocab.json[.gz] and the binary block files described in binary_format.py) and
 * draws, for one block at a time, a point cloud of its decoder contributions linked to the
 * tokens they come from. Plain JavaScript with no build step; Plotly draws the plots.
 */
(() => {
  "use strict";

  const DATA_DIR = "data/";
  const MAGIC = "BSFD";
  const FLAG_TOP = 1;
  const FLAG_SAMPLE = 2;
  const N_TOKEN_COLOURS = 10; // tokens coloured by "Colour: current token" (more with centroids)
  const TOKEN_COLOURS = [
    "#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f",
    "#edc948", "#b07aa1", "#ff9da7", "#9c755f", "#2f4b7c",
    "#d37295", "#8cd17d", "#b6992d", "#499894", "#a0cbe8",
    "#6a3d9a", "#ffbe7d", "#17becf", "#d4a6c8", "#5c3a21",
  ];
  const MAX_CENTROIDS = TOKEN_COLOURS.length;
  const OTHER_COLOUR = "#a9afb7";
  const LASSO_CAP = 50;
  const HOVER_HALF = 6;

  const $ = (id) => document.getElementById(id);

  const S = {
    manifest: null,
    vocab: null, // Array: token id -> string
    entries: new Map(), // block id -> manifest entry
    files: new Map(), // file name -> Promise<ArrayBuffer>
    block: null, // the loaded block
    loading: 0,
    pc: [0, 1, 2],
    mode: "3d",
    colorBy: "act",
    show: "all",
    size: 3,
    origin: false,
    pinned: -1,
    hovered: -1,
    traceIdx: [], // per trace: Int32Array of point indices
    basis: null, // axes the cloud is drawn in, see fitBasis()
    proj: null, // Float32Array (n * B): the points' coordinates along those axes
    lassoSel: [],
    fitSrc: "", // the "Tokens matching" regular expression
    match: new Uint8Array(0), // per point: 1 if its token matches fitSrc
    nMatch: 0,
    centroids: false,
    nCentroids: 12,
    splitVariants: false, // group tokens by exact string instead of the normalised one
    fromView: false, // the controls were last set by one of the block's preset views
    plotReady: false,
  };

  // ---------------------------------------------------------------- utilities

  function status(text, isError = false) {
    const el = $("status");
    el.textContent = text;
    el.classList.toggle("error", isError);
  }

  function esc(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmtBytes(n) {
    if (n < 1024) return `${n} B`;
    if (n < 1048576) return `${(n / 1024).toFixed(0)} KB`;
    return `${(n / 1048576).toFixed(1)} MB`;
  }

  function fmtNum(x, digits = 3) {
    if (!Number.isFinite(x)) return "–";
    const a = Math.abs(x);
    if (a !== 0 && (a >= 1e5 || a < 1e-3)) return x.toExponential(2);
    return Number(x.toPrecision(digits)).toString();
  }

  function fmtPct(x) {
    if (!Number.isFinite(x)) return "–";
    const p = x * 100;
    if (p === 0) return "0%";
    if (p < 0.01) return `${p.toExponential(1)}%`;
    if (p < 1) return `${p.toFixed(3)}%`;
    return `${p.toFixed(1)}%`;
  }

  // Shares of variance: small ones are not worth the digits
  function fmtShare(x) {
    if (!Number.isFinite(x)) return "–";
    if (x > 0 && x < 0.001) return "<0.1%";
    return `${(x * 100).toFixed(1)}%`;
  }

  function fmtInt(n) {
    return Number(n).toLocaleString("en-US");
  }

  function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  // Whitespace made visible: in running text, newlines and tabs become symbols and
  // spaces stay spaces; in token lists, spaces become "␣" too.
  function inlineText(s) {
    return s.replace(/\r/g, "").replace(/\n/g, "↵").replace(/\t/g, "⇥");
  }

  function tokenLabel(s) {
    if (s === "") return "∅";
    return inlineText(s).replace(/ /g, "␣");
  }

  function tokStr(id) {
    const s = S.vocab[id];
    return s === undefined || s === null ? `<${id}>` : s;
  }

  // A token string without surrounding whitespace or the space markers of SentencePiece (▁)
  // and byte-level BPE (Ġ, Ċ): what "Tokens matching" tests.
  const EDGE_SPACE = /^[\s\u2581\u0120\u010a]+|[\s\u2581\u0120\u010a]+$/g;
  function stripTok(s) {
    return s.replace(EDGE_SPACE, "");
  }

  // What tokens are grouped by for colours and centroids: " Nov", "Nov" and "nov" are one
  // token unless "Keep variants apart" is ticked. Whitespace-only tokens keep their own key.
  function tokKey(id) {
    const s = tokStr(id);
    if (S.splitVariants) return s;
    const t = stripTok(s).toLowerCase();
    return t === "" ? s : t;
  }

  // ------------------------------------------------------------- data loading

  async function gunzip(bytes) {
    if (typeof DecompressionStream === "undefined") {
      throw new Error("this browser cannot decompress gzip files (no DecompressionStream)");
    }
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    return new Uint8Array(await new Response(stream).arrayBuffer());
  }

  // Fetches a file as an ArrayBuffer, gunzipping it if it starts with the gzip magic bytes
  // (so it works whether or not the server already decoded it).
  async function fetchBuffer(url, label) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
    const total = Number(res.headers.get("Content-Length")) || 0;
    let bytes;
    if (res.body && res.body.getReader) {
      const reader = res.body.getReader();
      const parts = [];
      let n = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        parts.push(value);
        n += value.length;
        status(`${label}: ${fmtBytes(n)}${total ? " of " + fmtBytes(total) : ""}`);
      }
      bytes = new Uint8Array(n);
      let o = 0;
      for (const p of parts) {
        bytes.set(p, o);
        o += p.length;
      }
    } else {
      bytes = new Uint8Array(await res.arrayBuffer());
    }
    if (bytes[0] === 0x1f && bytes[1] === 0x8b) bytes = await gunzip(bytes);
    return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
  }

  let F16 = null;
  function halfToFloat(u16) {
    if (!F16) {
      F16 = new Float32Array(65536);
      for (let h = 0; h < 65536; h++) {
        const s = h & 0x8000 ? -1 : 1;
        const e = (h >> 10) & 0x1f;
        const f = h & 0x3ff;
        if (e === 0) F16[h] = s * f * 2 ** -24;
        else if (e === 31) F16[h] = f ? NaN : s * Infinity;
        else F16[h] = s * (1 + f / 1024) * 2 ** (e - 15);
      }
    }
    const out = new Float32Array(u16.length);
    for (let i = 0; i < u16.length; i++) out[i] = F16[u16[i]];
    return out;
  }

  const align8 = (n) => (n + 7) & ~7;

  // Parses one container (see binary_format.py) that starts at `offset` of `buffer`.
  function parseContainer(buffer, offset) {
    const dv = new DataView(buffer, offset);
    const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
    if (magic !== MAGIC) throw new Error("not a block dashboard data file");
    const version = dv.getUint32(4, true);
    if (version > 1) throw new Error(`data format version ${version} is newer than this viewer`);
    const headerLen = dv.getUint32(8, true);
    const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, offset + 12, headerLen)));
    const start = offset + align8(12 + headerLen);
    const views = {
      u1: Uint8Array, u2: Uint16Array, u4: Uint32Array,
      i1: Int8Array, i2: Int16Array, i4: Int32Array, f4: Float32Array,
    };
    const arrays = {};
    for (const [name, spec] of Object.entries(header.arrays)) {
      const n = spec.shape.reduce((a, b) => a * b, 1);
      const at = start + spec.offset;
      const data = spec.dtype === "f2"
        ? halfToFloat(new Uint16Array(buffer, at, n))
        : new views[spec.dtype](buffer, at, n);
      arrays[name] = { data, shape: spec.shape };
    }
    return { header, arrays };
  }

  async function loadVocab() {
    const buf = await fetchBuffer(DATA_DIR + S.manifest.files.vocab, "Token strings");
    const v = JSON.parse(new TextDecoder().decode(buf));
    const vocab = new Array(v.size);
    for (let i = 0; i < v.ids.length; i++) vocab[v.ids[i]] = v.strings[i];
    S.vocab = vocab;
  }

  function fileBuffer(name) {
    if (!S.files.has(name)) {
      const p = fetchBuffer(DATA_DIR + name, `Block data`);
      p.catch(() => S.files.delete(name));
      S.files.set(name, p);
    }
    return S.files.get(name);
  }

  async function loadBlock(id) {
    const entry = S.entries.get(id);
    if (!entry) throw new Error(`block ${id} is not in this dashboard`);
    const buffer = await fileBuffer(entry.file);
    const { header, arrays: A } = parseContainer(buffer, entry.offset);
    const L = S.manifest.seq_len;
    const n = A.act.data.length;
    const keyOf = new Map();
    for (let i = 0; i < n; i++) keyOf.set(A.seq.data[i] * L + A.pos.data[i], i);
    let maxAct = 0;
    for (let i = 0; i < n; i++) if (A.act.data[i] > maxAct) maxAct = A.act.data[i];
    return {
      id: header.id,
      h: header,
      n,
      B: header.block_size,
      seq: A.seq.data,
      pos: A.pos.data,
      act: A.act.data,
      coords: A.coords.data,
      flags: A.flags.data,
      ctxTok: A.ctx_tokens.data,
      ctxAct: A.ctx_act.data,
      W: A.ctx_tokens.shape[1],
      topTok: A.top_ctx_tokens.data,
      topAct: A.top_ctx_act.data,
      Wt: A.top_ctx_tokens.shape[1],
      nTop: A.top_ctx_tokens.shape[0],
      pad: A.ctx_tokens.data instanceof Uint16Array ? 0xffff : 0xffffffff,
      keyOf,
      maxAct: maxAct || 1,
    };
  }

  // -------------------------------------------------------------- block list

  function sortedIds() {
    const blocks = S.manifest.blocks.slice();
    const by = $("block-sort").value;
    if (by === "id") blocks.sort((a, b) => a.id - b.id);
    else if (by === "rate") blocks.sort((a, b) => b.firing_rate - a.firing_rate);
    else if (by === "act") blocks.sort((a, b) => b.act_max - a.act_max);
    const q = $("block-search").value.trim();
    return blocks.filter((b) => !q || String(b.id).startsWith(q)).map((b) => b.id);
  }

  function renderBlockList() {
    const ids = sortedIds();
    const maxRate = Math.max(...S.manifest.blocks.map((b) => b.firing_rate), 1e-12);
    const shown = ids.slice(0, 3000);
    $("block-list").innerHTML = shown
      .map((id) => {
        const e = S.entries.get(id);
        const w = e.firing_rate > 0
          ? Math.max(2, 100 * (1 + Math.log10(e.firing_rate / maxRate) / 6))
          : 0;
        const cur = S.block && S.block.id === id ? " current" : "";
        return `<li data-id="${id}" class="${cur.trim()}"><span>#${id}</span>` +
          `<span class="rate">${fmtPct(e.firing_rate)}</span>` +
          `<span class="bar" style="width:calc(${Math.max(0, Math.min(100, w))}% - 12px)"></span></li>`;
      })
      .join("");
    const total = S.manifest.blocks.length;
    $("block-count").textContent =
      ids.length === total ? `${fmtInt(total)} blocks` : `${fmtInt(ids.length)} of ${fmtInt(total)} blocks`;
    const cur = $("block-list").querySelector("li.current");
    if (cur) cur.scrollIntoView({ block: "nearest" });
  }

  function go(id) {
    if (!S.entries.has(id)) {
      status(`Block ${id} is not in this dashboard`, true);
      return;
    }
    const hash = `#block-${id}`;
    if (location.hash !== hash) location.hash = hash;
    else showBlock(id);
  }

  function step(delta) {
    const ids = sortedIds();
    if (!ids.length) return;
    const i = S.block ? ids.indexOf(S.block.id) : -1;
    const j = i < 0 ? 0 : (i + delta + ids.length) % ids.length;
    go(ids[j]);
  }

  async function showBlock(id) {
    const ticket = ++S.loading;
    try {
      status(`Loading block ${id}…`);
      const block = await loadBlock(id);
      if (ticket !== S.loading) return;
      S.block = block;
      S.pinned = -1;
      S.hovered = -1;
      const B = block.B;
      S.lassoSel = [];
      $("mode").querySelector('option[value="3d"]').disabled = B < 3;
      renderViews();
      if ((block.h.views || []).length) applyView(0);
      else applyView(-1, S.fromView);
      renderHead();
      renderBlockList();
      drawPlot();
      renderTop();
      renderSelected();
      renderLasso([]);
      drawHist();
      renderVariance();
      renderLogits();
      document.title = `Block ${id} · ${S.manifest.title}`;
      status(`Block ${id}: ${fmtInt(block.n)} points`);
    } catch (err) {
      console.error(err);
      status(`Could not load block ${id}: ${err.message}`, true);
    }
  }

  function renderHead() {
    const b = S.block;
    const h = b.h;
    $("block-title").textContent = `Block ${b.id}`;
    const nSample = b.flags.reduce((a, f) => a + (f & FLAG_SAMPLE ? 1 : 0), 0);
    const stats = [
      ["Firing rate", fmtPct(h.firing_rate)],
      ["Firings", fmtInt(h.n_fire)],
      ["Mean activation", fmtNum(h.act_mean)],
      ["Max activation", fmtNum(h.act_max)],
      ["Points", `${fmtInt(b.n)} (${fmtInt(nSample)} sampled, ${fmtInt(b.nTop)} top)`],
      ["Block size", String(b.B)],
    ];
    $("block-stats").innerHTML = stats
      .map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`)
      .join("");
  }

  // ------------------------------------------------------------- point cloud

  function axisLabel(k) {
    const r = S.basis.ratio[k];
    return `PC${k + 1} (${fmtShare(r)})`;
  }

  function fillPcSelects() {
    const B = S.block.B;
    const options = Array.from({ length: B }, (_, k) => `<option value="${k}">${esc(axisLabel(k))}</option>`).join("");
    ["pc-x", "pc-y", "pc-z"].forEach((id, a) => {
      $(id).innerHTML = options;
      $(id).value = String(S.pc[a]);
    });
  }

  function coord(b, i, k) {
    return S.proj[i * b.B + k];
  }

  // ------------------------------------------------------------ axes fitting

  // Eigenvalues (descending) and eigenvectors (rows) of a symmetric n x n matrix, by
  // cyclic Jacobi rotations; n is the block size, so this is instant.
  function symmetricEigen(A, n) {
    const a = Float64Array.from(A);
    const v = new Float64Array(n * n);
    for (let i = 0; i < n; i++) v[i * n + i] = 1;
    for (let sweep = 0; sweep < 60; sweep++) {
      let off = 0;
      let diag = 0;
      for (let p = 0; p < n; p++) {
        diag += a[p * n + p] ** 2;
        for (let q = p + 1; q < n; q++) off += a[p * n + q] ** 2;
      }
      if (off <= 1e-24 * diag || off === 0) break;
      for (let p = 0; p < n; p++) {
        for (let q = p + 1; q < n; q++) {
          const apq = a[p * n + q];
          if (Math.abs(apq) < 1e-300) continue;
          const theta = (a[q * n + q] - a[p * n + p]) / (2 * apq);
          const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
          const c = 1 / Math.sqrt(t * t + 1);
          const s = t * c;
          for (let k = 0; k < n; k++) {
            const akp = a[k * n + p];
            const akq = a[k * n + q];
            a[k * n + p] = c * akp - s * akq;
            a[k * n + q] = s * akp + c * akq;
          }
          for (let k = 0; k < n; k++) {
            const apk = a[p * n + k];
            const aqk = a[q * n + k];
            a[p * n + k] = c * apk - s * aqk;
            a[q * n + k] = s * apk + c * aqk;
          }
          for (let k = 0; k < n; k++) {
            const vkp = v[k * n + p];
            const vkq = v[k * n + q];
            v[k * n + p] = c * vkp - s * vkq;
            v[k * n + q] = s * vkp + c * vkq;
          }
        }
      }
    }
    const order = Array.from({ length: n }, (_, i) => i).sort((i, j) => a[j * n + j] - a[i * n + i]);
    const values = order.map((i) => Math.max(0, a[i * n + i]));
    const vectors = new Float64Array(n * n);
    order.forEach((col, r) => {
      for (let k = 0; k < n; k++) vectors[r * n + k] = v[k * n + col];
    });
    return { values, vectors };
  }

  // The axes to draw the cloud in. "sample" uses the stored axes (the principal axes of
  // the uniform sample of all firings); "top", "lasso" and "tokens" refit principal axes to
  // the top activations, to the lasso selection or to the points whose token matches the
  // "Tokens matching" expression, by PCA of their stored coordinates (which differ from the
  // decoder contributions by a rotation only, so distances are unchanged).
  function fitBasis(kind) {
    const b = S.block;
    const B = b.B;
    let sel = [];
    if (kind === "top") sel = Array.from({ length: b.nTop }, (_, i) => i);
    else if (kind === "lasso") sel = S.lassoSel;
    else if (kind === "tokens") for (let i = 0; i < b.n; i++) if (S.match[i]) sel.push(i);
    if (kind === "sample" || sel.length < 3) {
      // Too few points to fit (only possible for "tokens"): keep the stored axes
      const axes = new Float64Array(B * B);
      for (let k = 0; k < B; k++) axes[k * B + k] = 1;
      return { kind, axes, mean: new Float64Array(B), ratio: b.h.explained_variance_ratio, n: sel.length, stored: true };
    }
    const mean = new Float64Array(B);
    for (const i of sel) for (let c = 0; c < B; c++) mean[c] += b.coords[i * B + c] / sel.length;
    const cov = new Float64Array(B * B);
    for (const i of sel) {
      for (let p = 0; p < B; p++) {
        const dp = b.coords[i * B + p] - mean[p];
        for (let q = 0; q < B; q++) cov[p * B + q] += dp * (b.coords[i * B + q] - mean[q]);
      }
    }
    const { values, vectors } = symmetricEigen(cov, B);
    // Signs: the top activations sit on the positive side of each axis
    for (let k = 0; k < B; k++) {
      let dot = 0;
      for (let i = 0; i < b.nTop; i++) {
        for (let c = 0; c < B; c++) dot += (b.coords[i * B + c] - mean[c]) * vectors[k * B + c];
      }
      if (dot < 0) for (let c = 0; c < B; c++) vectors[k * B + c] *= -1;
    }
    const total = values.reduce((x, y) => x + y, 0) || 1;
    return { kind, axes: vectors, mean, ratio: values.map((x) => x / total), n: sel.length, stored: false };
  }

  function setBasis(kind) {
    const b = S.block;
    const B = b.B;
    S.basis = fitBasis(kind);
    const { axes, mean } = S.basis;
    const proj = new Float32Array(b.n * B);
    for (let i = 0; i < b.n; i++) {
      for (let k = 0; k < B; k++) {
        let x = 0;
        for (let c = 0; c < B; c++) x += (b.coords[i * B + c] - mean[c]) * axes[k * B + c];
        proj[i * B + k] = x;
      }
    }
    S.proj = proj;
    $("fit").value = kind;
    fillPcSelects();
    updateTokenBox();
  }

  // ------------------------------------------------------- tokens matching

  // Tests every point's token against the "Tokens matching" expression (case-insensitive,
  // on the token without surrounding whitespace). An empty expression matches every token.
  function updateMatch() {
    const b = S.block;
    S.fitSrc = $("fit-tokens").value.trim();
    let re = null;
    try {
      re = new RegExp(S.fitSrc, "i");
    } catch (err) {
      re = null;
    }
    const match = new Uint8Array(b.n);
    let count = 0;
    if (re) {
      const half = (b.W - 1) / 2;
      const seen = new Map();
      for (let i = 0; i < b.n; i++) {
        const t = b.ctxTok[i * b.W + half];
        let hit = seen.get(t);
        if (hit === undefined) {
          hit = re.test(stripTok(tokStr(t)));
          seen.set(t, hit);
        }
        if (hit) {
          match[i] = 1;
          count++;
        }
      }
    }
    S.match = match;
    S.nMatch = count;
    const el = $("match-count");
    el.classList.toggle("error", !re);
    if (!re) el.textContent = "invalid expression";
    else if (!S.fitSrc) el.textContent = "every token matches";
    else el.textContent = `${fmtInt(count)} of ${fmtInt(b.n)} points` + (count < 3 ? " (too few to fit)" : "");
  }

  // The expression box is shown while it is in use
  function updateTokenBox() {
    $("fit-tokens-label").hidden = !(S.basis && S.basis.kind === "tokens") && S.show !== "matching";
  }

  // --------------------------------------------------------- preset views

  function renderViews() {
    const views = S.block.h.views || [];
    $("view-label").hidden = !views.length;
    $("view").innerHTML = `<option value="">Default</option>` +
      views.map((v, k) => `<option value="${k}">${esc(v.name)}</option>`).join("");
  }

  // Sets the controls to preset view k of the block, or to the defaults for k < 0 (all of
  // them if `full`; otherwise fit and axes only, keeping the reader's other choices).
  function applyView(k, full = true) {
    const b = S.block;
    const B = b.B;
    const v = k >= 0 ? (b.h.views || [])[k] : null;
    $("view").value = v ? String(k) : "";
    if (v && v.fit_tokens !== undefined) $("fit-tokens").value = v.fit_tokens;
    updateMatch();
    const axes = v && v.axes ? v.axes.map((a) => Math.min(a, B) - 1) : [0, 1, 2].map((a) => Math.min(a, B - 1));
    if (axes.length < 3) {
      let z = 0;
      while (axes.includes(z) && z < B - 1) z++;
      axes.push(z);
    }
    S.pc = axes;
    if (v || full) {
      const mode = v && v.axes ? (v.axes.length === 3 ? "3d" : "2d") : "3d";
      S.show = v ? v.show || "all" : "all";
      S.centroids = v ? Boolean(v.centroids) : false;
      $("mode").value = mode;
      $("show").value = S.show;
      $("centroids").checked = S.centroids;
      $("n-centroids").disabled = !S.centroids;
    } else if (S.show === "matching") {
      S.show = "all";
      $("show").value = "all";
    }
    if (B < 3) $("mode").value = "2d";
    S.mode = $("mode").value;
    S.fromView = Boolean(v);
    setBasis(v && v.fit_tokens !== undefined ? "tokens" : "sample");
  }

  // Where the origin (zero contribution) is along the current axes
  function originCoords() {
    const b = S.block;
    const B = b.B;
    const { axes, mean } = S.basis;
    return Array.from({ length: B }, (_, k) => {
      let x = 0;
      for (let c = 0; c < B; c++) x += (-b.h.center[c] - mean[c]) * axes[k * B + c];
      return x;
    });
  }

  // Short context around point i, with the point's token in bold (for hover labels).
  function hoverText(b, i) {
    const half = (b.W - 1) / 2;
    let s = "";
    for (let j = Math.max(0, half - HOVER_HALF); j <= Math.min(b.W - 1, half + HOVER_HALF); j++) {
      const t = b.ctxTok[i * b.W + j];
      if (t === b.pad) continue;
      const str = esc(inlineText(tokStr(t)));
      s += j === half ? `<b>${str || "∅"}</b>` : str;
    }
    const tag = b.flags[i] & FLAG_TOP ? ` · top ${i + 1}` : "";
    const focal = b.ctxTok[i * b.W + half];
    return `<b>${esc(tokenLabel(tokStr(focal)))}</b>  act ${fmtNum(b.act[i])}${tag}<br>${s}`;
  }

  function visiblePoints(b) {
    const top = [];
    const rest = [];
    for (let i = 0; i < b.n; i++) {
      const f = b.flags[i];
      if (S.show === "sample" && !(f & FLAG_SAMPLE)) continue;
      if (S.show === "top" && !(f & FLAG_TOP)) continue;
      if (S.show === "matching" && !S.match[i]) continue;
      (f & FLAG_TOP ? top : rest).push(i);
    }
    return [Int32Array.from(rest), Int32Array.from(top)];
  }

  // The shown points grouped by their token (see tokKey), most frequent first. The rank of a
  // group sets its colour, for both "Colour: current token" and the centroids.
  function tokenGroups(b, groups) {
    const half = (b.W - 1) / 2;
    const keyOfTok = new Map();
    const byKey = new Map();
    const keys = groups.map((idx) => Array.from(idx, (i) => {
      const t = b.ctxTok[i * b.W + half];
      let key = keyOfTok.get(t);
      if (key === undefined) {
        key = tokKey(t);
        keyOfTok.set(t, key);
      }
      let g = byKey.get(key);
      if (!g) {
        g = { key, count: 0, variants: new Map(), points: [] };
        byKey.set(key, g);
      }
      g.count++;
      g.variants.set(t, (g.variants.get(t) || 0) + 1);
      g.points.push(i);
      return key;
    }));
    const ranked = [...byKey.values()].sort((a, c) => c.count - a.count || (a.key < c.key ? -1 : 1));
    ranked.forEach((g, r) => {
      g.rank = r;
      const variants = [...g.variants.entries()].sort((a, c) => c[1] - a[1]);
      const best = tokStr(variants[0][0]);
      g.label = S.splitVariants ? tokenLabel(best) : stripTok(best) || tokenLabel(best);
      g.title = variants.map(([t, c]) => `${tokenLabel(tokStr(t))} ${c}`).join(", ");
    });
    return { ranked, keys, byKey };
  }

  function nColoured() {
    return Math.min(TOKEN_COLOURS.length, Math.max(N_TOKEN_COLOURS, S.centroids ? S.nCentroids : 0));
  }

  function groupColour(g) {
    return g.rank < nColoured() ? TOKEN_COLOURS[g.rank] : OTHER_COLOUR;
  }

  function tokenColouring(groups, tg) {
    const top = tg.ranked.slice(0, nColoured());
    const total = tg.ranked.reduce((a, g) => a + g.count, 0);
    const other = total - top.reduce((a, g) => a + g.count, 0);
    const legend = top
      .map((g) =>
        `<span class="chip" title="${esc(g.title)}"><span class="swatch" style="background:${groupColour(g)}"></span>` +
        `<span class="pill">${esc(g.label)}</span> ${fmtInt(g.count)}</span>`)
      .join("") +
      (other > 0
        ? `<span class="chip"><span class="swatch" style="background:${OTHER_COLOUR}"></span>other ${fmtInt(other)}</span>`
        : "");
    const colours = tg.keys.map((keys) => keys.map((key) => groupColour(tg.byKey.get(key))));
    return { colours, legend };
  }

  // Large markers at the mean position of the most frequent tokens among the shown points,
  // drawn over the points, and their labels (annotations, so they stay readable on top).
  function centroidLayer(b, is3d, tg, ink, bg) {
    const top = tg.ranked.slice(0, S.nCentroids);
    const mean = (g, k) => g.points.reduce((a, i) => a + coord(b, i, k), 0) / g.points.length;
    const pos = top.map((g) => S.pc.map((k) => mean(g, k)));
    const trace = {
      type: is3d ? "scatter3d" : "scattergl",
      mode: "markers",
      name: "token centroids",
      x: pos.map((p) => p[0]),
      y: pos.map((p) => p[1]),
      text: top.map((g) => `<b>${esc(g.label)}</b> centroid: mean of ${fmtInt(g.count)} points<br>${esc(g.title)}`),
      hovertemplate: "%{text}<extra></extra>",
      marker: {
        size: is3d ? 10 : 17,
        color: top.map((g) => groupColour(g)),
        opacity: 1,
        line: { color: ink, width: 2 },
      },
    };
    if (is3d) trace.z = pos.map((p) => p[2]);
    const labels = top.map((g, r) => {
      const a = {
        x: pos[r][0],
        y: pos[r][1],
        text: esc(g.label),
        showarrow: false,
        yshift: is3d ? 14 : 19,
        font: { color: ink, size: 12 },
        bgcolor: bg,
        bordercolor: groupColour(g),
        borderwidth: 1.5,
        borderpad: 2,
      };
      if (is3d) a.z = pos[r][2];
      return a;
    });
    return { trace, labels };
  }

  function drawPlot() {
    const b = S.block;
    if (!b) return;
    const el = $("cloud");
    const is3d = S.mode === "3d" && b.B >= 3;
    $("pc-z-label").style.opacity = is3d ? "1" : "0.4";
    $("pc-z").disabled = !is3d;
    const [kx, ky, kz] = S.pc;
    const groups = visiblePoints(b);
    const ink = cssVar("--ink");
    const muted = cssVar("--muted");
    const line = cssVar("--line");
    const accent = cssVar("--accent");
    const bg = cssVar("--bg");

    const column = (idx, k) => Float32Array.from(idx, (i) => coord(b, i, k));
    let markerColour;
    let legend = "";
    let scale = {};
    const tg = S.colorBy === "token" || S.centroids ? tokenGroups(b, groups) : null;
    if (S.colorBy === "token") {
      const tc = tokenColouring(groups, tg);
      markerColour = tc.colours;
      legend = tc.legend;
    } else if (S.colorBy === "pos") {
      markerColour = groups.map((idx) => Float32Array.from(idx, (i) => b.pos[i]));
      scale = { colorscale: "Cividis", cmin: 0, cmax: S.manifest.seq_len - 1, title: "position" };
      legend = `<span class="muted">Colour: position of the token in its sequence.</span>`;
    } else {
      markerColour = groups.map((idx) => Float32Array.from(idx, (i) => b.act[i]));
      scale = { colorscale: "Viridis", cmin: 0, cmax: b.maxAct, title: "activation" };
      legend = `<span class="muted">Colour: activation (length of the block's contribution).</span>`;
    }
    if (S.centroids && tg) {
      legend += ` <span class="muted">Labelled markers: mean position of the ${Math.min(S.nCentroids, tg.ranked.length)} most frequent tokens shown.</span>`;
    }
    $("legend").innerHTML = legend;

    const type = is3d ? "scatter3d" : "scattergl";
    const traces = [];
    S.traceIdx = [];
    groups.forEach((idx, g) => {
      const isTop = g === 1;
      const marker = {
        size: is3d ? S.size + (isTop ? 2 : 0) : S.size + 2 + (isTop ? 3 : 0),
        color: markerColour[g],
        opacity: isTop ? 1 : 0.75,
        symbol: isTop ? "diamond" : "circle",
        line: isTop ? { color: ink, width: 1 } : { width: 0 },
      };
      if (scale.colorscale) {
        Object.assign(marker, { colorscale: scale.colorscale, cmin: scale.cmin, cmax: scale.cmax });
        if (!isTop) {
          marker.showscale = true;
          marker.colorbar = { title: { text: scale.title, side: "right" }, thickness: 12, len: 0.6, tickfont: { color: muted } };
        }
      }
      const tr = {
        type,
        mode: "markers",
        name: isTop ? "top activations" : "sampled",
        x: column(idx, kx),
        y: column(idx, ky),
        text: Array.from(idx, (i) => hoverText(b, i)),
        hovertemplate: "%{text}<extra></extra>",
        marker,
      };
      if (is3d) tr.z = column(idx, kz);
      traces.push(tr);
      S.traceIdx.push(idx);
    });
    // Trace 2: the hovered point; trace 3: the pinned point; then the origin and the
    // token centroids, if shown.
    const ring = (colour, size) => ({
      type,
      mode: "markers",
      x: [],
      y: [],
      hoverinfo: "skip",
      marker: { size, color: colour, symbol: "circle-open", line: { color: colour, width: 3 } },
    });
    traces.push(ring(accent, S.size + 12), ring(ink, S.size + 9));
    if (is3d) {
      traces[2].z = [];
      traces[3].z = [];
    }
    S.traceIdx.push(new Int32Array(0), new Int32Array(0));
    if (S.origin) traces.push(originTrace(b, is3d, groups, ink));
    if (S.origin) S.traceIdx.push(new Int32Array(0));
    let labels = [];
    if (S.centroids && tg && tg.ranked.length) {
      const layer = centroidLayer(b, is3d, tg, ink, bg);
      traces.push(layer.trace);
      S.traceIdx.push(new Int32Array(0));
      labels = layer.labels;
    }

    const axis = (k) => ({
      title: { text: axisLabel(k) },
      color: muted,
      gridcolor: line,
      zerolinecolor: line,
    });
    const layout = {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      font: { color: ink, size: 12 },
      margin: { l: 0, r: 0, t: 0, b: 0 },
      showlegend: false,
      hovermode: "closest",
      hoverlabel: { align: "left", font: { family: cssVar("--mono"), size: 12 } },
      // A new revision resets zoom and camera: on a new block, axes or set of points
      uirevision: [b.id, is3d, S.basis.kind, S.basis.n, S.basis.kind === "tokens" ? S.fitSrc : "", S.pc.join(","), S.show].join("|"),
    };
    if (is3d) {
      layout.scene = { xaxis: axis(kx), yaxis: axis(ky), zaxis: axis(kz), aspectmode: "data", annotations: labels };
    } else {
      Object.assign(layout, {
        annotations: labels,
        xaxis: axis(kx),
        yaxis: { ...axis(ky), scaleanchor: "x", scaleratio: 1 },
        dragmode: "lasso",
        margin: { l: 50, r: 10, t: 10, b: 40 },
      });
    }
    const config = { responsive: true, displaylogo: false, modeBarButtonsToRemove: ["toImage"] };
    Plotly.react(el, traces, layout, config).then(() => {
      if (!S.plotReady) bindPlotEvents(el);
      S.plotReady = true;
      setMarker(3, S.pinned);
      setMarker(2, S.hovered);
    });
  }

  // The origin (zero contribution): an "x" marker in 2D, a small cross of lines in 3D.
  function originTrace(b, is3d, groups, ink) {
    const origin = originCoords();
    const o = S.pc.map((k) => origin[k]);
    if (!is3d) {
      return {
        type: "scattergl",
        mode: "markers",
        x: [o[0]],
        y: [o[1]],
        hovertemplate: "origin (no contribution)<extra></extra>",
        marker: { size: 10, color: ink, symbol: "x" },
      };
    }
    // Arm length: 4% of the largest coordinate range of the shown points
    let span = 0;
    for (const a of [0, 1, 2]) {
      let lo = Infinity;
      let hi = -Infinity;
      for (const idx of groups) {
        for (const i of idx) {
          const v = coord(b, i, S.pc[a]);
          if (v < lo) lo = v;
          if (v > hi) hi = v;
        }
      }
      if (hi > lo) span = Math.max(span, hi - lo);
    }
    const r = 0.04 * (span || 1);
    const x = [], y = [], z = [];
    for (let a = 0; a < 3; a++) {
      const p0 = o.slice();
      const p1 = o.slice();
      p0[a] -= r;
      p1[a] += r;
      x.push(p0[0], p1[0], null);
      y.push(p0[1], p1[1], null);
      z.push(p0[2], p1[2], null);
    }
    return {
      type: "scatter3d",
      mode: "lines",
      x,
      y,
      z,
      connectgaps: false,
      hovertemplate: "origin (no contribution)<extra></extra>",
      line: { color: ink, width: 5 },
    };
  }

  function bindPlotEvents(el) {
    el.on("plotly_click", (ev) => {
      const p = ev.points && ev.points[0];
      if (!p) return;
      const idx = S.traceIdx[p.curveNumber];
      if (idx && p.pointNumber < idx.length) pin(idx[p.pointNumber]);
    });
    el.on("plotly_selected", (ev) => {
      if (!ev || !ev.points) return renderLasso([]);
      const sel = [];
      for (const p of ev.points) {
        const idx = S.traceIdx[p.curveNumber];
        if (idx && p.curveNumber < 2 && p.pointNumber < idx.length) sel.push(idx[p.pointNumber]);
      }
      sel.sort((a, c) => S.block.act[c] - S.block.act[a]);
      renderLasso(sel);
    });
    el.on("plotly_deselect", () => renderLasso([]));
  }

  // Moves marker trace t (2 = hover, 3 = pinned) to point i (or hides it for i < 0).
  function setMarker(t, i) {
    const b = S.block;
    const el = $("cloud");
    if (!b || !S.plotReady || !el.data || el.data.length <= t) return;
    const is3d = el.data[0].type === "scatter3d";
    const [kx, ky, kz] = S.pc;
    const upd = { x: [i < 0 ? [] : [coord(b, i, kx)]], y: [i < 0 ? [] : [coord(b, i, ky)]] };
    if (is3d) upd.z = [i < 0 ? [] : [coord(b, i, kz)]];
    Plotly.restyle(el, upd, [t]);
  }

  let hoverFrame = 0;
  function highlight(i) {
    if (i === S.hovered) return;
    S.hovered = i;
    cancelAnimationFrame(hoverFrame);
    hoverFrame = requestAnimationFrame(() => setMarker(2, S.hovered));
  }

  function pin(i) {
    S.pinned = i;
    setMarker(3, i);
    renderSelected();
    document.querySelectorAll("#top-list .ex.pinned").forEach((e) => e.classList.remove("pinned"));
    const row = document.querySelector(`#top-list .ex[data-p="${i}"]`);
    if (row) row.classList.add("pinned");
  }

  // ------------------------------------------------------------- token text

  function shade(a) {
    if (!Number.isFinite(a) || a <= 0) return "";
    const alpha = Math.min(1, a / S.block.maxAct) * 0.85;
    return `background:rgb(var(--act) / ${alpha.toFixed(3)})`;
  }

  // Renders a window of tokens: tokens and activations are typed arrays, `row` selects the
  // window, `centre` is the focal position (row's seq/pos given by the point `i`).
  function windowHtml(tokens, acts, width, row, i) {
    const b = S.block;
    const half = (width - 1) / 2;
    const L = S.manifest.seq_len;
    let out = "";
    for (let j = 0; j < width; j++) {
      const t = tokens[row * width + j];
      if (t === b.pad) continue;
      const a = acts[row * width + j];
      const pos = b.pos[i] - half + j;
      const p = j === half ? i : (b.keyOf.get(b.seq[i] * L + pos) ?? -1);
      const cls = ["tok"];
      if (j === half) cls.push("focal");
      if (p >= 0) cls.push("pt");
      if (Number.isNaN(a)) cls.push("ignored");
      const title = `${tokenLabel(tokStr(t))} · ${Number.isNaN(a) ? "ignored" : "act " + fmtNum(a)}`;
      // <wbr> lets lines break between tokens rather than inside them
      out += `<wbr><span class="${cls.join(" ")}" data-p="${p}" style="${shade(a)}" title="${esc(title)}">` +
        `${esc(inlineText(tokStr(t))) || "∅"}</span>`;
    }
    return out;
  }

  function renderTop() {
    const b = S.block;
    if (!b.nTop) {
      $("top-list").innerHTML = `<p class="muted">This block never fired on the dashboard's tokens.</p>`;
      return;
    }
    let html = "";
    for (let r = 0; r < b.nTop; r++) {
      html += `<div class="ex" data-p="${r}"><span class="ex-act">${fmtNum(b.act[r])}</span>` +
        `<span class="ctx">${windowHtml(b.topTok, b.topAct, b.Wt, r, r)}</span></div>`;
    }
    $("top-list").innerHTML = html;
  }

  function renderSelected() {
    const b = S.block;
    const i = S.pinned;
    if (!b || i < 0) {
      $("selected").innerHTML = `<p class="muted">Click a point, or a row under Top activations, to pin its context here.</p>`;
      return;
    }
    const isTop = (b.flags[i] & FLAG_TOP) > 0;
    const kinds = [];
    if (isTop) kinds.push(`top ${i + 1}`);
    if (b.flags[i] & FLAG_SAMPLE) kinds.push("in the uniform sample");
    const text = isTop
      ? windowHtml(b.topTok, b.topAct, b.Wt, i, i)
      : windowHtml(b.ctxTok, b.ctxAct, b.W, i, i);
    const pcs = [...new Set(S.pc)].map((k) => `PC${k + 1} ${fmtNum(coord(b, i, k))}`).join(" · ");
    $("selected").innerHTML =
      `<p class="sel-meta"><b>act ${fmtNum(b.act[i])}</b> · ${esc(kinds.join(", "))} · ` +
      `sequence ${b.seq[i]}, position ${b.pos[i]}</p>` +
      `<div class="ctx">${text}</div><p class="coords-line">${esc(pcs)}</p>`;
  }

  function renderLasso(sel) {
    S.lassoSel = sel;
    $("fit").querySelector('option[value="lasso"]').disabled = sel.length < 3;
    const panel = $("lasso-panel");
    if (!sel.length) {
      panel.hidden = true;
      $("lasso").innerHTML = "";
      return;
    }
    panel.hidden = false;
    const b = S.block;
    const shown = sel.slice(0, LASSO_CAP);
    $("lasso").innerHTML =
      `<p class="muted">${fmtInt(sel.length)} points${sel.length > LASSO_CAP ? `, showing the ${LASSO_CAP} most active` : ""}.</p>` +
      shown
        .map((i) => `<div class="ex" data-p="${i}"><span class="ex-act">${fmtNum(b.act[i])}</span>` +
          `<span class="ctx">${windowHtml(b.ctxTok, b.ctxAct, b.W, i, i)}</span></div>`)
        .join("");
  }

  // Hovering a token with a point (or a row) highlights the point; clicking pins it.
  function bindTextPanel(el) {
    el.addEventListener("mouseover", (ev) => {
      const tok = ev.target.closest(".tok.pt");
      const row = ev.target.closest(".ex");
      const p = tok ? Number(tok.dataset.p) : row ? Number(row.dataset.p) : -1;
      highlight(p);
    });
    el.addEventListener("mouseleave", () => highlight(-1));
    el.addEventListener("click", (ev) => {
      const tok = ev.target.closest(".tok.pt");
      const row = ev.target.closest(".ex");
      const p = tok ? Number(tok.dataset.p) : row ? Number(row.dataset.p) : -1;
      if (p >= 0) pin(p);
    });
  }

  // ---------------------------------------------------------- side statistics

  function drawHist() {
    const b = S.block;
    const el = $("hist");
    const edges = b.h.hist.edges;
    const counts = b.h.hist.counts;
    if (!counts.length) {
      Plotly.purge(el);
      el.innerHTML = `<p class="muted">No firings.</p>`;
      return;
    }
    el.innerHTML = "";
    const x = [];
    const y = [];
    counts.forEach((c, k) => {
      x.push(edges[k], edges[k + 1]);
      y.push(c, c);
    });
    const logX = edges[edges.length - 1] / edges[0] > 30;
    const ink = cssVar("--ink");
    const muted = cssVar("--muted");
    const line = cssVar("--line");
    Plotly.react(el, [{
      type: "scatter",
      mode: "lines",
      x,
      y,
      fill: "tozeroy",
      line: { color: cssVar("--accent"), width: 1.5 },
      hovertemplate: "%{y} firings at %{x:.3g}<extra></extra>",
    }], {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      font: { color: ink, size: 11 },
      margin: { l: 48, r: 8, t: 6, b: 34 },
      xaxis: {
        title: { text: "activation" },
        type: logX ? "log" : "linear",
        color: muted,
        gridcolor: line,
        ...(logX ? logTicks(edges[0], edges[edges.length - 1]) : {}),
      },
      yaxis: { title: { text: "firings" }, color: muted, gridcolor: line, rangemode: "tozero" },
      showlegend: false,
    }, { responsive: true, displayModeBar: false });
  }

  // Tick values 1, 2, 5, 10, 20, ... for a log axis (Plotly's own labels its minor ticks
  // with bare digits)
  function logTicks(lo, hi) {
    const tickvals = [];
    for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) {
      for (const m of [1, 2, 5]) {
        const v = m * 10 ** e;
        if (v >= lo && v <= hi) tickvals.push(v);
      }
    }
    return { tickvals, ticktext: tickvals.map((v) => fmtNum(v)) };
  }

  function renderVariance() {
    const b = S.block;
    const r = Array.from(S.basis.ratio);
    const shown = new Set(S.pc);
    $("variance").innerHTML = r
      .map((v, k) => `<div class="var-row${shown.has(k) ? " shown" : ""}"><span>PC${k + 1}</span>` +
        `<span class="track"><span class="fill" style="display:block;width:${(100 * v).toFixed(1)}%"></span></span>` +
        `<span>${fmtShare(v)}</span></div>`)
      .join("");
  }

  function logitTable(rows, cls) {
    return `<table class="${cls}"><tbody>` + rows
      .map(([t, v]) => `<tr><td><span class="pill">${esc(tokenLabel(tokStr(t)))}</span></td>` +
        `<td class="v">${v > 0 ? "+" : ""}${fmtNum(v)}</td></tr>`)
      .join("") + `</tbody></table>`;
  }

  function renderLogits() {
    const b = S.block;
    const lg = b.h.logits || {};
    if (!lg.pcs) {
      $("logits").innerHTML = `<p class="muted">No logit effects stored.</p>`;
      return;
    }
    const stored = S.basis.stored;
    const groups = stored
      ? [...new Set(S.pc)].map((k) => [`PC${k + 1} (${fmtShare(b.h.explained_variance_ratio[k])} of variance)`, lg.pcs[k]])
      : [];
    if (lg.mean) groups.push(["Mean contribution", lg.mean]);
    const note = stored
      ? ""
      : `<p class="muted">Logit effects are stored for the axes fitted to all firings; set "Fit axes to" back to see them per axis.</p>`;
    $("logits").innerHTML = note + groups
      .map(([title, t]) => `<div class="logit-group"><h4>${esc(title)}</h4><div class="logit-cols">` +
        `<div><p class="muted">raises</p>${logitTable(t.pos, "pos")}</div>` +
        `<div><p class="muted">lowers</p>${logitTable(t.neg, "neg")}</div></div></div>`)
      .join("");
  }

  // --------------------------------------------------------------- controls

  function bindControls() {
    $("block-list").addEventListener("click", (ev) => {
      const li = ev.target.closest("li[data-id]");
      if (li) go(Number(li.dataset.id));
    });
    $("block-search").addEventListener("input", renderBlockList);
    $("block-search").addEventListener("keydown", (ev) => {
      if (ev.key !== "Enter") return;
      const q = $("block-search").value.trim();
      if (/^\d+$/.test(q) && S.entries.has(Number(q))) go(Number(q));
      else {
        const ids = sortedIds();
        if (ids.length) go(ids[0]);
      }
    });
    $("block-sort").addEventListener("change", renderBlockList);
    $("prev").addEventListener("click", () => step(-1));
    $("next").addEventListener("click", () => step(1));
    document.addEventListener("keydown", (ev) => {
      if (ev.target.closest && ev.target.closest("input, select, textarea")) return;
      if (ev.key === "ArrowLeft") step(-1);
      else if (ev.key === "ArrowRight") step(1);
    });
    ["pc-x", "pc-y", "pc-z"].forEach((id, a) => {
      $(id).addEventListener("change", () => {
        S.pc[a] = Number($(id).value);
        drawPlot();
        renderVariance();
        renderLogits();
        renderSelected();
      });
    });
    const redrawAxes = () => {
      drawPlot();
      renderVariance();
      renderLogits();
      renderSelected();
    };
    $("fit").addEventListener("change", () => {
      setBasis($("fit").value);
      redrawAxes();
      if ($("fit").value === "tokens" && !S.fitSrc) $("fit-tokens").focus();
    });
    let typing = 0;
    const onTokens = () => {
      clearTimeout(typing);
      updateMatch();
      if (S.basis.kind === "tokens") setBasis("tokens");
      if (S.basis.kind === "tokens" || S.show === "matching") redrawAxes();
    };
    $("fit-tokens").addEventListener("input", () => {
      clearTimeout(typing);
      typing = setTimeout(onTokens, 250);
    });
    $("fit-tokens").addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") onTokens();
    });
    $("view").addEventListener("change", () => {
      const v = $("view").value;
      applyView(v === "" ? -1 : Number(v));
      renderLasso([]);
      redrawAxes();
    });
    $("centroids").addEventListener("change", () => {
      S.centroids = $("centroids").checked;
      $("n-centroids").disabled = !S.centroids;
      drawPlot();
    });
    $("n-centroids").addEventListener("input", () => {
      const n = Math.round(Number($("n-centroids").value));
      if (!Number.isFinite(n) || n < 1) return;
      S.nCentroids = Math.min(MAX_CENTROIDS, n);
      drawPlot();
    });
    $("split-variants").addEventListener("change", () => {
      S.splitVariants = $("split-variants").checked;
      drawPlot();
    });
    $("mode").addEventListener("change", () => {
      S.mode = $("mode").value;
      renderLasso([]);
      drawPlot();
    });
    $("color-by").addEventListener("change", () => {
      S.colorBy = $("color-by").value;
      drawPlot();
    });
    $("show").addEventListener("change", () => {
      S.show = $("show").value;
      updateTokenBox();
      drawPlot();
    });
    $("point-size").addEventListener("input", () => {
      S.size = Number($("point-size").value);
      drawPlot();
    });
    $("show-origin").addEventListener("change", () => {
      S.origin = $("show-origin").checked;
      drawPlot();
    });
    bindTextPanel($("top-list"));
    bindTextPanel($("selected"));
    bindTextPanel($("lasso"));
    window.addEventListener("hashchange", fromHash);
  }

  function fromHash() {
    const m = /^#block-(\d+)$/.exec(location.hash);
    const id = m ? Number(m[1]) : S.manifest.blocks[0].id;
    if (!S.block || S.block.id !== id || !m) showBlock(id);
  }

  function renderHeader() {
    const m = S.manifest;
    $("title").textContent = m.title;
    document.title = m.title;
    const parts = [];
    if (m.model_name) parts.push(m.model_name);
    parts.push(m.hook_point);
    parts.push(`${fmtInt(m.n_blocks)} blocks of ${m.block_size} (${m.architecture})`);
    if (m.dataset_path) parts.push(`dataset ${m.dataset_path}`);
    parts.push(`${fmtInt(m.n_tokens)} tokens`);
    for (const [k, v] of Object.entries(m.metadata || {})) parts.push(`${k}: ${v}`);
    $("subtitle").textContent = parts.join(" · ");
  }

  async function main() {
    try {
      if (typeof Plotly === "undefined") throw new Error("Plotly did not load (no network access to cdn.plot.ly?)");
      status("Loading manifest…");
      const buf = await fetchBuffer(DATA_DIR + "manifest.json", "Manifest");
      S.manifest = JSON.parse(new TextDecoder().decode(buf));
      for (const e of S.manifest.blocks) S.entries.set(e.id, e);
      renderHeader();
      bindControls();
      renderBlockList();
      await loadVocab();
      fromHash();
    } catch (err) {
      console.error(err);
      status(`Could not load the dashboard: ${err.message}`, true);
    }
  }

  main();
})();
