// ! Using `DATA.blockCloudData` to draw the point cloud of a BSF block, linked to the sequences

(function () {
    // Axis colours (x, y, z) and point styling
    const TH = {
        axes: ["#dc2626", "#16a34a", "#2563eb"],
        idle: "#9ca3af",
        pointAlpha: 0.7,             // translucent dots, so dense regions build up
        pcaL: 0.62, pcaLAmp: 0.08, pcaC: 0.26,  // OKLCH of the PCA colours: lightness (lighter toward yellow) and peak chroma
        ring: "#111827", ringInner: "#ffffff",
        bg: "#ffffff",
        ramp: [[0.9, 0.07, 72], [0.62, 0.18, 52]],  // OKLCH, pale to deep orange (the sequences' highlight hue)
    };
    const FLAG_TOP = 1;
    const BINS = 25;
    const ROTATE_SPEED = 0.25; // radians per second: about the vertical axis in 3D, in the plane in 2D

    // Typed arrays from base64-encoded little-endian bytes
    function fromBase64(b64, dtype) {
        const s = atob(b64 || "");
        const bytes = new Uint8Array(s.length);
        for (let i = 0; i < s.length; i++) bytes[i] = s.charCodeAt(i);
        const buf = bytes.buffer;
        switch (dtype) {
            case "f4": return new Float32Array(buf);
            case "u4": return new Uint32Array(buf);
            case "i4": return new Int32Array(buf);
            case "u1": return bytes;
            case "f2": {
                const h = new Uint16Array(buf);
                const out = new Float32Array(h.length);
                for (let i = 0; i < h.length; i++) out[i] = halfToFloat(h[i]);
                return out;
            }
        }
        throw new Error(`Unknown dtype ${dtype}`);
    }

    function halfToFloat(h) {
        const sign = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
        if (e === 0) return sign * f * Math.pow(2, -24);
        if (e === 31) return f ? NaN : sign * Infinity;
        return sign * (1 + f / 1024) * Math.pow(2, e - 15);
    }

    // Single-hue ramp between two OKLCH stops, interpolated in OKLab so lightness changes evenly
    function oklabToRgb(L, a, b) {
        const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3;
        const m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3;
        const s = (L - 0.0894841775 * a - 1.2914855480 * b) ** 3;
        const lin = [
            4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
            -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
            -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
        ];
        return lin.map(c => {
            c = Math.min(1, Math.max(0, c));
            return Math.round(255 * (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055));
        });
    }
    function srgbToOklab(hex) {
        const lin = [1, 3, 5].map(k => {
            const c = parseInt(hex.slice(k, k + 2), 16) / 255;
            return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
        });
        const l = Math.cbrt(0.4122214708 * lin[0] + 0.5363325363 * lin[1] + 0.0514459929 * lin[2]);
        const m = Math.cbrt(0.2119034982 * lin[0] + 0.6806995451 * lin[1] + 0.1073969566 * lin[2]);
        const s = Math.cbrt(0.0883024619 * lin[0] + 0.2817188376 * lin[1] + 0.6299787005 * lin[2]);
        return [
            0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
            1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
            0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
        ];
    }
    // OKLCH -> sRGB, lowering chroma until the colour is inside the sRGB gamut
    function oklchToRgb(L, C, h) {
        const inGamut = c => {
            const a = c * Math.cos(h), b = c * Math.sin(h);
            const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3;
            const m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3;
            const s = (L - 0.0894841775 * a - 1.2914855480 * b) ** 3;
            return [4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
                -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
                -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s].every(v => v >= -1e-4 && v <= 1 + 1e-4);
        };
        let lo = 0, hi = C;
        if (!inGamut(hi)) {
            for (let it = 0; it < 12; it++) {
                const mid = (lo + hi) / 2;
                if (inGamut(mid)) lo = mid; else hi = mid;
            }
            hi = lo;
        }
        return oklabToRgb(L, hi * Math.cos(h), hi * Math.sin(h));
    }
    function rampLut([lo, hi], steps = 256) {
        const lab = ([L, C, h]) => [L, C * Math.cos(h * Math.PI / 180), C * Math.sin(h * Math.PI / 180)];
        const [a, b] = [lab(lo), lab(hi)];
        return Array.from({length: steps}, (_, i) => {
            const t = i / (steps - 1);
            const [r, g, bl] = oklabToRgb(...a.map((v, k) => v + t * (b[k] - v)));
            return `rgb(${r},${g},${bl})`;
        });
    }

    function percentile(values, q) {
        const sorted = Float32Array.from(values).sort();
        if (!sorted.length) return 0;
        return sorted[Math.min(sorted.length - 1, Math.max(0, Math.round(q * (sorted.length - 1))))];
    }

    function escapeHtml(s) {
        return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    }

    function el(tag, cls, parent) {
        const e = document.createElement(tag);
        if (cls) e.className = cls;
        if (parent) parent.appendChild(e);
        return e;
    }

    // The logits panels show the block's mean direction; these chips switch them to one of its
    // principal axes (+ = the side of the axis's label in the cloud). The PC views are drawn next
    // to the standard panels, which are hidden while a PC is chosen and stay as they were.
    // Every panel that can be swapped in gets one width, measured once per block (the widest of
    // the mean table, the PC tables and the chips), so choosing a PC never changes the column.
    function setupLogitDirections(idSuffix, d) {
        const ids = [`bc-dirs-${idSuffix}`, `histogram-logits-${idSuffix}-pc`, `logits-table-${idSuffix}-pc`];
        ids.forEach(id => document.getElementById(id)?.remove());
        const hist = document.getElementById(`histogram-logits-${idSuffix}`);
        const table = document.getElementById(`logits-table-${idSuffix}`);
        const histTitle = hist && hist.previousElementSibling && hist.previousElementSibling.tagName === "H4"
            ? hist.previousElementSibling : null;
        // The standard panels may still carry the previous block's state (hidden, fixed width): reset
        // them. A histogram drawn while hidden has Plotly's default width, so it is resized below.
        for (const node of [hist, histTitle, table]) if (node) { node.style.display = ""; node.style.width = ""; }
        const col = (hist || table)?.closest(".grid-column");
        if (!d.pcLogits || !d.pcLogits.length || (!hist && !table)) {
            if (hist && window.Plotly) Plotly.Plots.resize(hist);
            return;
        }
        // Above whichever logits panel comes first
        const anchor = [histTitle || hist, table].filter(Boolean)
            .sort((a, b) => (a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING ? -1 : 1))[0];

        const bar = document.createElement("div");
        bar.id = ids[0];
        bar.className = "bc-dirs";
        anchor.parentNode.insertBefore(bar, anchor);
        el("span", "bc-dirs-label", bar).textContent = "logits of:";
        const after = (node, x) => node.parentNode.insertBefore(x, node.nextSibling);
        const pcHist = hist ? document.createElement("div") : null;
        if (pcHist) { pcHist.id = ids[1]; after(hist, pcHist); }
        const pcTable = table ? document.createElement("div") : null;
        if (pcTable) { pcTable.id = ids[2]; pcTable.className = table.className; after(table, pcTable); }

        const drawTable = k => {
            const name = `PC${k + 1}`;
            pcTable.innerHTML = "";
            [{title: `TOWARD \u2212${name}`, dataKey: "negLogits", class: "negative"},
             {title: `TOWARD +${name}`, dataKey: "posLogits", class: "positive"}]
                .forEach(meta => setupLogitTables(pcTable.id, d.pcLogits[k], meta));
        };
        let width = 0;
        const chips = [];
        const choose = k => {
            chips.forEach((c, j) => c.classList.toggle("bc-on", j === k + 1));
            const mean = k < 0;
            for (const node of [hist, histTitle, table]) if (node) node.style.display = mean ? "" : "none";
            for (const node of [pcHist, pcTable]) if (node) node.style.display = mean ? "none" : "";
            if (mean) return;
            if (pcHist) {
                pcHist.innerHTML = "";
                const plot = el("div", hist.className, pcHist);
                plot.id = `${ids[1]}-plot`;
                plot.style.cssText = hist.style.cssText;
                plot.style.display = "";
                plot.style.width = `${width}px`;
                setupLogitsHistogram(plot.id, {...d.pcLogits[k].hist, title: `LOGITS OF THE BLOCK'S<br>PC${k + 1} DIRECTION`});
            }
            if (pcTable) drawTable(k);
        };
        const chip = (text, tip, k) => {
            const c = el("button", "bc-chip", bar);
            c.type = "button";
            c.textContent = text;
            c.title = tip;
            c.addEventListener("click", () => choose(k));
            chips.push(c);
        };
        chip("mean", "The block's mean contribution direction (the standard panels)", -1);
        d.pcLogits.forEach((_, k) => chip(`PC${k + 1}`,
            `PC${k + 1}: ${(100 * (d.evr[k] || 0)).toFixed(1)}% of the variance. Positive logits are toward +PC${k + 1}.`, k));

        // One width for every view: the widest natural width of the chips, the mean table and each
        // PC table (measured hidden, before anything is painted)
        const natural = node => {
            const keep = [node.style.display, node.style.visibility, node.style.width];
            node.style.display = "";
            node.style.visibility = "hidden";
            node.style.width = "max-content";
            const w = node.getBoundingClientRect().width;
            [node.style.display, node.style.visibility, node.style.width] = keep;
            return w;
        };
        width = natural(bar);
        if (table) width = Math.max(width, natural(table));
        if (pcTable) d.pcLogits.forEach((_, k) => { drawTable(k); width = Math.max(width, natural(pcTable)); });
        width = Math.ceil(width);
        for (const node of [bar, table, pcTable, hist, pcHist]) if (node) node.style.width = `${width}px`;
        choose(-1);
        if (hist && window.Plotly) Plotly.Plots.resize(hist);
    }

    // Hovering or clicking a token with a point (in any sequence) talks to the current block cloud.
    // These listeners are added once; `window.BLOCK_CLOUD` is replaced every time a feature is drawn.
    if (!window.BLOCK_CLOUD_LISTENERS) {
        window.BLOCK_CLOUD_LISTENERS = true;
        const tokenOf = e => (e.target && e.target.closest ? e.target.closest(".token[data-pt]") : null);
        document.addEventListener("mouseover", e => {
            const tok = tokenOf(e);
            if (tok && window.BLOCK_CLOUD) window.BLOCK_CLOUD.hover(+tok.dataset.pt, false);
        });
        document.addEventListener("mouseout", e => {
            const tok = tokenOf(e);
            if (tok && window.BLOCK_CLOUD) window.BLOCK_CLOUD.hover(-1, false);
        });
        document.addEventListener("click", e => {
            const tok = tokenOf(e);
            if (tok && window.BLOCK_CLOUD) window.BLOCK_CLOUD.pin(+tok.dataset.pt, false);
        });
    }

    Object.entries(DATA.blockCloudData || {}).forEach(([idSuffix, d]) => {
        const root = document.getElementById(`block-cloud-${idSuffix}`);
        if (!root) return;
        root.innerHTML = "";
        // Each column is as tall as its content. With the layout's fixed column height (750 px by
        // default), the sequences and the logits column come out a few pixels taller in some
        // browsers' fonts, and those columns show scroll bars.
        for (const c of root.closest(".grid-container")?.querySelectorAll(".grid-column") || [])
            c.style.maxHeight = "none";
        window.BLOCK_CLOUD = null;

        const title = el("h4", null, root);
        title.textContent = "BLOCK POINT CLOUD";
        title.title = "Each point is a token the block fires on, at the block's decoder contribution "
            + "there, in the principal axes of a uniform sample of the block's firings.";

        setupLogitDirections(idSuffix, d);
        const panel = el("div", "bc-panel", root);
        panel.style.width = `${d.width}px`;
        if (!d.n) {
            el("div", "bc-info", panel).textContent = "This block never fired on these tokens.";
            return;
        }

        const B = d.blockSize, n = d.n, w = d.ctxWidth, h = (d.ctxWidth - 1) / 2;
        const coords = fromBase64(d.coords, d.coordsDtype);
        const acts = fromBase64(d.acts, "f4");
        const maxAct = acts.reduce((m, v) => Math.max(m, v), 0);
        const flags = fromBase64(d.flags, "u1");
        const ctx = fromBase64(d.ctx, "i4");
        // Token strings, with line breaks and tabs made visible so contexts stay on one line
        const strs = d.strs.map(t => t.replace(/\r?\n/g, "\u21b5").replace(/\t/g, "\u2192"));
        const tokStr = j => (j >= 0 ? strs[j] : "");
        const column = k => {
            const out = new Float32Array(n);
            for (let i = 0; i < n; i++) out[i] = coords[i * B + k];
            return out;
        };

        const state = {
            axes: [0, 1, 2].filter(k => k < B), // the PCs on x, y and z
            age: [0, 1, 2].filter(k => k < B),  // when each was selected (a 4th replaces the oldest)
            clock: 3,
            color: "act", // "act": by activation strength; "pca": by position along the shown PCs
            rotate: B >= 3,
            yaw: 0.6,
            pitch: 0.35,
            roll: 0, // the 2D view's turn in its plane
            zoom: 1,
            hovered: -1,
            hoverFromPlot: false,
            pinned: -1,
            filter: null, // null: all points; "top": the top activations; else a mask over the activation intervals shown
        };
        const is3d = () => state.axes.length === 3;
        const signed = v => (v >= 0 ? "+" : "\u2212") + Math.abs(v).toFixed(2);
        const fmtAct = v => (v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(2));

        // The activation intervals of the filter: equal widths from 0 to the block's max activation, as
        // the sequences' INTERVAL groups, so that each interval is one of those groups
        const NB = Math.max(1, d.actBins || 10);
        const binOf = new Uint16Array(n);
        const binCounts = new Array(NB).fill(0);
        for (let i = 0; i < n; i++) {
            binOf[i] = Math.min(NB - 1, Math.floor(acts[i] / (maxAct || 1) * NB));
            binCounts[binOf[i]]++;
        }
        const nTop = flags.reduce((c, f) => c + (f & FLAG_TOP ? 1 : 0), 0);
        const visible = new Uint8Array(n).fill(1);

        // The tokens at each end of every PC, for the tiles: the most common tokens among the 10% of the
        // points farthest toward that end (single extreme points are often outliers)
        const ends = d.evr.map((_, k) => {
            const idx = Array.from({length: n}, (_, i) => i).sort((a, b) => coords[b * B + k] - coords[a * B + k]);
            const m = Math.max(10, Math.round(n / 10));
            const common = list => {
                const count = new Map();
                for (const i of list.slice(0, m)) {
                    const t = tokStr(ctx[i * w + h]).trim();
                    if (t) count.set(t, (count.get(t) || 0) + 1);
                }
                return [...count].sort((a, b) => b[1] - a[1]).slice(0, 6)
                    .map(([t, c]) => (c > 1 ? `${t} \u00d7${c}` : t)).join("  ");
            };
            return [common(idx), common(idx.reverse())];
        });
        const logitsOf = (k, key) => (d.pcLogits && d.pcLogits[k] ? d.pcLogits[k][key].slice(0, 6).map(x => x.symbol).join("  ") : "");

        // ! PC tiles: one per PC, with its variance and a histogram of the points along it
        let lo = 0, hi = 0;
        for (let i = 0; i < coords.length; i++) {
            if (Number.isFinite(coords[i])) { lo = Math.min(lo, coords[i]); hi = Math.max(hi, coords[i]); }
        }
        if (lo === hi) { lo -= 0.5; hi += 0.5; }
        const counts = d.evr.map(() => new Array(BINS).fill(0));
        let maxCount = 1;
        for (let i = 0; i < n; i++) {
            for (let k = 0; k < d.evr.length; k++) {
                const v = coords[i * B + k];
                if (!Number.isFinite(v)) continue;
                const bin = Math.max(0, Math.min(BINS - 1, Math.floor((v - lo) / (hi - lo) * BINS)));
                maxCount = Math.max(maxCount, ++counts[k][bin]);
            }
        }
        const zeroX = (0 - lo) / (hi - lo) * 100;
        const tiles = el("div", "bc-tiles", panel);
        const tileEls = d.evr.map((v, k) => {
            const t = el("button", "bc-tile", tiles);
            t.type = "button";
            const bars = counts[k].map((c, bin) => {
                const height = c / maxCount * 26;
                return `<rect x="${bin * 4}" y="${(28 - height).toFixed(2)}" width="3.4" height="${height.toFixed(2)}"/>`;
            }).join("");
            t.innerHTML = `<span class="bc-tile-head"><span>PC${k + 1}</span><span class="bc-tile-axis"></span></span>`
                + `<svg class="bc-tile-hist" viewBox="0 0 100 29" preserveAspectRatio="none" aria-hidden="true">`
                + `<line class="bc-tile-zero" x1="${zeroX}" x2="${zeroX}" y1="0" y2="28"/>`
                + `<g class="bc-tile-bars">${bars}</g><line class="bc-tile-base" x1="0" x2="100" y1="28.5" y2="28.5"/></svg>`
                + `<span class="bc-tile-var">${(100 * v).toFixed(1)}%</span>`;
            t.addEventListener("click", () => toggleDim(k));
            return t;
        });

        function showTiles() {
            const th = TH;
            const oldest = state.axes.length === 3 ? state.axes[state.age.indexOf(Math.min(...state.age))] : -1;
            tileEls.forEach((t, k) => {
                const axis = state.axes.indexOf(k);
                const color = axis >= 0 ? th.axes[axis] : th.idle;
                t.classList.toggle("bc-on", axis >= 0);
                t.style.setProperty("--tile-c", color);
                t.querySelector(".bc-tile-axis").textContent = axis >= 0 ? "xyz"[axis] : "+";
                const lines = [`PC${k + 1} \u00b7 ${(100 * d.evr[k]).toFixed(1)}% of the variance`,
                    `tokens at + end:  ${ends[k][0]}`, `tokens at \u2212 end:  ${ends[k][1]}`,
                    "(the most common among the 10% of points farthest toward each end)"];
                const pos = logitsOf(k, "posLogits"), neg = logitsOf(k, "negLogits");
                if (pos || neg) lines.push(`logits toward +:  ${pos}`, `logits toward \u2212:  ${neg}`);
                lines.push(axis >= 0
                    ? (state.axes.length > 2 ? "Click to hide it" : "Shown (at least two PCs stay shown)")
                    : `Click to show it${oldest >= 0 ? ` (replaces PC${oldest + 1})` : ""}`);
                t.title = lines.join("\n");
            });
        }

        function toggleDim(k) {
            const slot = state.axes.indexOf(k);
            if (slot >= 0) {
                if (state.axes.length <= Math.min(2, B)) return; // keep at least two axes
                state.axes.splice(slot, 1);
                state.age.splice(slot, 1);
            } else if (state.axes.length < 3) {
                state.axes.push(k);
                state.age.push(state.clock++);
            } else {
                const oldest = state.age.indexOf(Math.min(...state.age));
                state.axes[oldest] = k;
                state.age[oldest] = state.clock++;
            }
            prepare();
            showTiles();
            showControls();
            startLoop();
            draw();
        }

        // ! Controls: auto-rotate and colouring
        const bar = el("div", "bc-bar", panel);
        const chip = (onClick) => {
            const c = el("button", "bc-chip", bar);
            c.type = "button";
            c.addEventListener("click", onClick);
            return c;
        };
        const rotateChip = chip(() => {
            state.rotate = !state.rotate;
            showControls();
            startLoop();
        });
        const colorChip = chip(() => {
            state.color = state.color === "pca" ? "act" : "pca";
            prepare();
            showControls();
            draw();
        });
        // The activation filter: one bar per activation interval (its height grows with its number of
        // points, and in "color: activation" it has the interval's colour). Clicking a bar adds its interval
        // to the ones shown or takes it out (the first click shows only that one); a drag across bars adds
        // or takes out each bar it crosses, as its first bar was; with none left, all points show.
        const filterEl = el("span", "bc-filter", bar);
        const allChip = el("button", "bc-chip", filterEl);
        allChip.type = "button";
        allChip.textContent = "all";
        allChip.title = "Show all points";
        allChip.addEventListener("click", () => setFilter(null));
        const topChip = el("button", "bc-chip", filterEl);
        topChip.type = "button";
        topChip.textContent = "top";
        topChip.title = `Show only the block's ${nTop} strongest activations`;
        topChip.addEventListener("click", () => setFilter(state.filter === "top" ? null : "top"));
        el("span", "bc-num", filterEl).textContent = "0";
        const strip = el("span", "bc-strip", filterEl);
        const maxBin = Math.max(1, ...binCounts);
        const binW = Math.max(3, Math.min(8, Math.floor(90 / NB)));
        const binEls = binCounts.map((c, b) => {
            const e = el("span", "bc-bin", strip);
            e.style.width = `${binW}px`;
            e.style.height = `${c ? 3 + 13 * Math.sqrt(c / maxBin) : 1}px`;
            e.title = `activation ${fmtAct(b / NB * maxAct)} \u2013 ${fmtAct((b + 1) / NB * maxAct)}: ${c} points`
                + " (one of the sequences' INTERVAL groups). Click to show or hide these, drag across bars for several;"
                + " with none selected, all points show.";
            return e;
        });
        el("span", "bc-num", filterEl).textContent = fmtAct(maxAct);
        const actLut = rampLut(TH.ramp);
        function showFilter() {
            const f = state.filter;
            allChip.classList.toggle("bc-on", f === null);
            topChip.classList.toggle("bc-on", f === "top");
            binEls.forEach((e, b) => {
                const on = f === null || (f !== "top" && f[b] === 1);
                e.style.opacity = on ? "1" : "0.25";
                e.style.background = state.color === "act" ? actLut[Math.round(255 * (b + 0.5) / NB)] : "";
            });
        }
        function setFilter(f) {
            if (f !== null && f !== "top" && !f.some(Boolean)) f = null; // none selected: all
            const same = (a, b) => a === b || (a && b && a !== "top" && b !== "top" && a.every((x, k) => x === b[k]));
            if (same(f, state.filter)) return;
            state.filter = f;
            for (let i = 0; i < n; i++) {
                visible[i] = f === null ? 1 : f === "top" ? (flags[i] & FLAG_TOP ? 1 : 0) : f[binOf[i]];
            }
            showFilter();
            redraw();
        }
        const binAt = e => {
            const r = strip.getBoundingClientRect();
            return Math.max(0, Math.min(NB - 1, Math.floor((e.clientX - r.left) / r.width * NB)));
        };
        // A click or drag paints the bars from its first one to the pointer with the opposite of that first
        // bar's state, on top of the selection it started from (from "all" or "top", an empty one)
        let pick = null;
        const paint = j => {
            const m = Uint8Array.from(pick.base);
            for (let b = Math.min(pick.start, j); b <= Math.max(pick.start, j); b++) m[b] = pick.value;
            setFilter(m);
        };
        strip.addEventListener("pointerdown", e => {
            if (e.button !== 0) return;
            e.preventDefault();
            const j = binAt(e), f = state.filter;
            const base = f === null || f === "top" ? new Uint8Array(NB) : Uint8Array.from(f);
            pick = {id: e.pointerId, start: j, base, value: base[j] ? 0 : 1};
            try { strip.setPointerCapture(e.pointerId); } catch (err) { /* still works inside the strip */ }
            paint(j);
        });
        strip.addEventListener("pointermove", e => {
            if (pick && e.pointerId === pick.id) paint(binAt(e));
        });
        const pickEnd = e => {
            if (pick && e.pointerId === pick.id) pick = null;
        };
        strip.addEventListener("pointerup", pickEnd);
        strip.addEventListener("pointercancel", pickEnd);

        function showControls() {
            rotateChip.textContent = "\u21bb rotate";
            rotateChip.title = state.rotate ? "Stop rotating" : is3d() ? "Rotate" : "Turn the 2D view in its plane";
            rotateChip.classList.toggle("bc-on", state.rotate);
            colorChip.textContent = state.color === "pca" ? "color: pca" : "color: activation";
            colorChip.title = state.color === "pca"
                ? "color = position: toward each shown PC's axis color on its positive side, the opposite hue on its negative side"
                : "color = activation strength (light to dark), as the bars on the right";
            showFilter();
        }

        // ! Canvas
        const W = d.width - 14, H = d.height;
        const wrap = el("div", "bc-canvas-wrap", panel);
        const canvas = el("canvas", "bc-canvas", wrap);
        const dpr = window.devicePixelRatio || 1;
        canvas.width = Math.round(W * dpr);
        canvas.height = Math.round(H * dpr);
        canvas.style.width = `${W}px`;
        canvas.style.height = `${H}px`;
        const g2 = canvas.getContext("2d");
        const tip = el("div", "bc-tip", wrap);
        const info = el("div", "bc-info", panel);

        // Display coordinates of the selected PCs (centred), colours and sizes
        let X, Y, Z, colors, scale = 1, extent = 1;
        const radii = Array.from(flags, f => (f & FLAG_TOP ? 2.3 : 1.7));
        const sx = new Float32Array(n), sy = new Float32Array(n), depth = new Float32Array(n);
        let order = new Uint32Array(n).map((_, i) => i);

        function prepare() {
            const cols = state.axes.map(column);
            // The view is centred on the block's origin (where a zero code lands), and rotation orbits it.
            // Its extent is 1.15x the 99th percentile of the points' L-inf distance from the origin.
            const o = state.axes.map(k => d.origin[k] || 0);
            X = cols[0].map(v => v - o[0]);
            Y = cols.length > 1 ? cols[1].map(v => v - o[1]) : new Float32Array(n);
            Z = cols.length > 2 ? cols[2].map(v => v - o[2]) : new Float32Array(n);
            const linf = new Float32Array(n);
            for (let i = 0; i < n; i++) linf[i] = Math.max(Math.abs(X[i]), Math.abs(Y[i]), Math.abs(Z[i]));
            extent = 1.15 * (percentile(linf, 0.99) || 1);
            scale = 0.42 * Math.min(W, H) / extent;
            const th = TH;
            if (state.color === "act") {
                const lut = rampLut(th.ramp);
                colors = Array.from(acts, v => lut[Math.round(255 * Math.min(1, Math.max(0, v / (maxAct || 1))))]);
            } else {
                // PCA colour: the axis colours mixed by where the point sits. Along a shown PC's positive
                // side the hue moves toward that axis's colour, along its negative side toward the opposite
                // hue; the distance from the origin sets the strength. Mixed in OKLab at fixed lightness.
                const hues = th.axes.map(c => { const [, a, b] = srgbToOklab(c); return Math.atan2(b, a); });
                const P3 = [X, Y, Z].slice(0, cols.length);
                const radius = new Float32Array(n);
                for (let i = 0; i < n; i++) radius[i] = Math.hypot(...P3.map(c => c[i]));
                const r99 = percentile(radius, 0.99) || 1;
                colors = Array.from({length: n}, (_, i) => {
                    let a = 0, b = 0;
                    P3.forEach((c, k) => { a += c[i] / r99 * Math.cos(hues[k]); b += c[i] / r99 * Math.sin(hues[k]); });
                    const h = Math.atan2(b, a);
                    const L = th.pcaL + th.pcaLAmp * Math.cos(h - 95 * Math.PI / 180);
                    const [r, g, bl] = oklchToRgb(L, th.pcaC * Math.min(1, Math.hypot(a, b)) ** 0.55, h);
                    return `rgb(${r},${g},${bl})`;
                });
            }
        }

        function camera() {
            const yaw = is3d() ? state.yaw : 0, pitch = is3d() ? state.pitch : 0, roll = is3d() ? 0 : state.roll;
            const cy = Math.cos(yaw), syw = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
            const cr = Math.cos(roll), sr = Math.sin(roll);
            const s = scale * state.zoom, D = 3.5 * Math.min(W, H);
            // (x, y, z) around the origin -> [screen x, screen y, depth (larger is nearer), perspective factor].
            // A 2D view (z = 0) turns in its plane by the roll; a 3D view orbits by the yaw and pitch.
            return (x0, y0, z) => {
                const x = cr * x0 - sr * y0, y = sr * x0 + cr * y0;
                const x1 = cy * x + syw * z;
                const z1 = -syw * x + cy * z;
                const y2 = cp * y - sp * z1;
                const z2 = sp * y + cp * z1;
                const persp = D / (D - z2 * s);
                return [W / 2 + x1 * s * persp, H / 2 - y2 * s * persp, z2, persp];
            };
        }

        function project(P) {
            for (let i = 0; i < n; i++) {
                const q = P(X[i], Y[i], Z[i]);
                sx[i] = q[0];
                sy[i] = q[1];
                depth[i] = q[2];
            }
            order.sort((a, b) => depth[a] - depth[b]); // far points first
        }

        function draw() {
            const th = TH;
            const P = camera();
            project(P);
            g2.setTransform(dpr, 0, 0, dpr, 0, 0);
            g2.clearRect(0, 0, W, H);
            // Axis lines through the origin along the selected PCs, cut into pieces, and the "PC<n>" labels
            // just past their positive ends. In 3D every piece and label is drawn at its own depth among the
            // points, so nearer points cover them; in 2D the lines go behind the points and the labels on top.
            const flat = !is3d(), SEG = 24, extras = [];
            state.axes.forEach((k, a) => {
                const at = t => P(a === 0 ? t : 0, a === 1 ? t : 0, a === 2 ? t : 0);
                let prev = at(-extent);
                for (let j = 1; j <= SEG; j++) {
                    const cur = at(extent * (2 * j / SEG - 1));
                    extras.push({line: [prev[0], prev[1], cur[0], cur[1]], z: flat ? -Infinity : (prev[2] + cur[2]) / 2, color: th.axes[a]});
                    prev = cur;
                }
                const q = at(1.04 * extent);
                extras.push({text: `PC${k + 1}`, x: q[0], y: q[1], z: flat ? Infinity : q[2], color: th.axes[a]});
            });
            extras.sort((u, v) => u.z - v.z);
            const fontPx = Math.max(9, Math.min(16, 0.07 * extent * scale * state.zoom));
            g2.font = `600 ${fontPx.toFixed(1)}px system-ui, sans-serif`;
            g2.textAlign = "center";
            g2.textBaseline = "middle";
            g2.lineJoin = "round";
            g2.lineCap = "butt";
            const drawExtra = e => {
                if (e.line) {
                    g2.globalAlpha = 0.5;
                    g2.lineWidth = 1.2;
                    g2.strokeStyle = e.color;
                    g2.beginPath();
                    g2.moveTo(e.line[0], e.line[1]);
                    g2.lineTo(e.line[2], e.line[3]);
                    g2.stroke();
                } else {
                    g2.globalAlpha = 1;
                    g2.lineWidth = 3;
                    g2.strokeStyle = th.bg;
                    g2.strokeText(e.text, e.x, e.y);
                    g2.fillStyle = e.color;
                    g2.fillText(e.text, e.x, e.y);
                }
            };
            // Far to near: points, line pieces and labels in one depth order
            let x = 0;
            for (const i of order) {
                while (x < extras.length && extras[x].z < depth[i]) drawExtra(extras[x++]);
                if (!visible[i]) continue; // left out by the activation filter
                g2.globalAlpha = th.pointAlpha;
                g2.beginPath();
                g2.arc(sx[i], sy[i], radii[i], 0, 2 * Math.PI);
                g2.fillStyle = colors[i];
                g2.fill();
            }
            while (x < extras.length) drawExtra(extras[x++]);
            g2.globalAlpha = 1;
            const sel = state.hovered >= 0 ? state.hovered : state.pinned;
            if (sel >= 0) {
                g2.beginPath();
                g2.arc(sx[sel], sy[sel], 4, 0, 2 * Math.PI);
                g2.fillStyle = colors[sel];
                g2.fill();
                g2.lineWidth = 2.5;
                g2.strokeStyle = th.ring;
                g2.beginPath();
                g2.arc(sx[sel], sy[sel], 8, 0, 2 * Math.PI);
                g2.stroke();
                g2.lineWidth = 1;
                g2.strokeStyle = th.ringInner;
                g2.beginPath();
                g2.arc(sx[sel], sy[sel], 6.2, 0, 2 * Math.PI);
                g2.stroke();
            }
        }

        // Auto-rotate (about the vertical axis in 3D, in the plane in 2D), until the user drags or turns it off
        let raf = 0, last = null;
        function loop(now) {
            raf = 0;
            if (!canvas.isConnected || !state.rotate) { last = null; return; }
            if (last !== null) {
                const turn = ROTATE_SPEED * Math.min(0.1, (now - last) / 1000);
                if (is3d()) state.yaw += turn; else state.roll += turn;
            }
            last = now;
            draw();
            raf = requestAnimationFrame(loop);
        }
        function startLoop() {
            if (!raf && state.rotate && canvas.isConnected) {
                last = null;
                raf = requestAnimationFrame(loop);
            }
        }
        const redraw = () => { if (!raf) draw(); };

        // ! Linking: the hovered (else the pinned) point is ringed, described, and its tokens marked
        function context(i) {
            const toks = [];
            for (let j = 0; j < w; j++) {
                const s = escapeHtml(tokStr(ctx[i * w + j]));
                toks.push(j === h ? `<span class="bc-ctx-tok">${s}</span>` : s);
            }
            return toks.join("");
        }
        // The point's coordinates on the shown PCs, measured from the origin as the axes are drawn
        const coordsHtml = i => state.axes.map((k, a) =>
            `<span style="color:${TH.axes[a]}">PC${k + 1}</span> ${signed(coords[i * B + k] - (d.origin[k] || 0))}`).join("  ");
        function showSelected(scroll) {
            const i = state.hovered >= 0 ? state.hovered : state.pinned;
            document.querySelectorAll(".token.bc-linked").forEach(t => t.classList.remove("bc-linked"));
            if (i < 0) {
                info.innerHTML = "";
            } else {
                const linked = document.querySelectorAll(`.token[data-pt="${i}"]`);
                linked.forEach(t => t.classList.add("bc-linked"));
                if (scroll && linked.length) linked[0].scrollIntoView({block: "nearest", inline: "nearest"});
                info.innerHTML = `<span class="bc-ctx">${context(i)}</span> <span class="bc-num">${acts[i].toFixed(2)}</span>`
                    + `<span class="bc-coords">${coordsHtml(i)}</span>`;
            }
            redraw(); // drawing never calls back into the linking
        }

        function nearest(px, py) {
            let best = -1, bestD = 100; // within 10 px
            for (let k = order.length - 1; k >= 0; k--) { // front points first
                const i = order[k];
                if (!visible[i]) continue;
                const dd = (sx[i] - px) ** 2 + (sy[i] - py) ** 2;
                if (dd < bestD) { best = i; bestD = dd; }
            }
            return best;
        }
        function showTip(i, px, py) {
            if (i < 0) { tip.style.display = "none"; return; }
            tip.innerHTML = `${escapeHtml(tokStr(ctx[i * w + h]))} <span class="bc-num">${acts[i].toFixed(2)}</span>\n`
                + `<span class="bc-num">${coordsHtml(i)}</span>`;
            tip.style.display = "block";
            tip.style.left = `${Math.max(0, Math.min(px + 12, W - tip.offsetWidth - 4))}px`;
            tip.style.top = `${Math.max(py - 26, 0)}px`;
        }

        // Pointer: hover picks the nearest point, a drag rotates (and stops auto-rotate), a click pins. In 2D a
        // drag turns the plane about the view's centre, so the points under the cursor follow it round.
        // A drag is followed on the window, with the pointer captured, so it keeps working when the cursor
        // leaves the panel or the window, and the view stays where the drag left it.
        let drag = null;
        const pos = e => {
            const r = canvas.getBoundingClientRect();
            return [e.clientX - r.left, e.clientY - r.top];
        };
        const inside = (px, py) => px >= 0 && py >= 0 && px < W && py < H;
        function dragMove(e) {
            if (!drag || e.pointerId !== drag.id) return;
            if (e.pointerType === "mouse" && e.buttons === 0) { dragEnd({type: "missed", pointerId: drag.id}); return; } // a release we never saw
            const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
            if (!drag.moved && Math.abs(dx) + Math.abs(dy) >= 5) {
                drag.moved = true;
                if (state.rotate) { state.rotate = false; showControls(); }
                showTip(-1);
                window.BLOCK_CLOUD.hover(-1, true); // linking pauses during a drag
            }
            if (drag.moved && is3d()) {
                state.yaw = drag.yaw + dx * 0.01;
                state.pitch = Math.max(-1.5, Math.min(1.5, drag.pitch + dy * 0.01));
                redraw();
            } else if (drag.moved) {
                const [px, py] = pos(e);
                // screen y points down, so a clockwise sweep on screen is a negative turn of the plane
                state.roll = drag.roll - (Math.atan2(py - H / 2, px - W / 2) - drag.angle);
                redraw();
            }
        }
        function dragEnd(e) {
            if (!drag || (e.pointerId !== undefined && e.pointerId !== drag.id)) return;
            const d = drag;
            drag = null;
            window.removeEventListener("pointermove", dragMove);
            window.removeEventListener("pointerup", dragEnd);
            window.removeEventListener("pointercancel", dragEnd);
            document.documentElement.classList.remove("bc-dragging");
            try { if (canvas.hasPointerCapture(d.id)) canvas.releasePointerCapture(d.id); } catch (err) { /* gone */ }
            if (e.type !== "pointerup") return;
            const [px, py] = pos(e);
            if (!inside(px, py)) return;
            const i = nearest(px, py);
            if (!d.moved && i >= 0) {
                window.BLOCK_CLOUD.pin(i, true); // a click (no drag) on a point
            } else {
                showTip(i, px, py);
                window.BLOCK_CLOUD.hover(i, true); // linking resumes
            }
        }
        canvas.addEventListener("pointerdown", e => {
            if (drag) dragEnd({type: "missed", pointerId: drag.id});
            if (e.button !== 0) return;
            e.preventDefault(); // no text selection or native dragging
            const [px, py] = pos(e);
            drag = {id: e.pointerId, x: e.clientX, y: e.clientY, yaw: state.yaw, pitch: state.pitch, roll: state.roll,
                angle: Math.atan2(py - H / 2, px - W / 2), moved: false};
            try { canvas.setPointerCapture(e.pointerId); } catch (err) { /* the window listeners still follow it */ }
            document.documentElement.classList.add("bc-dragging");
            window.addEventListener("pointermove", dragMove);
            window.addEventListener("pointerup", dragEnd);
            window.addEventListener("pointercancel", dragEnd);
        });
        canvas.addEventListener("lostpointercapture", dragEnd);
        canvas.tabIndex = 0;
        canvas.addEventListener("keydown", e => {
            const k = {ArrowLeft: [-0.12, 0], ArrowRight: [0.12, 0], ArrowUp: [0, -0.12], ArrowDown: [0, 0.12]}[e.key];
            if (!k) return;
            e.preventDefault();
            if (state.rotate) { state.rotate = false; showControls(); }
            if (!is3d()) {
                state.roll -= k[0] + k[1]; // left and up turn the plane anticlockwise, right and down clockwise
            } else {
                state.yaw += k[0];
                state.pitch = Math.max(-1.5, Math.min(1.5, state.pitch + k[1]));
            }
            redraw();
        });
        if (window.ResizeObserver) new ResizeObserver(() => redraw()).observe(canvas);
        canvas.addEventListener("pointermove", e => {
            if (drag) return;
            const [px, py] = pos(e);
            const i = nearest(px, py);
            showTip(i, px, py);
            window.BLOCK_CLOUD.hover(i, true);
        });
        canvas.addEventListener("pointerleave", () => {
            if (drag) return;
            showTip(-1);
            window.BLOCK_CLOUD.hover(-1, true);
        });
        canvas.addEventListener("wheel", e => {
            e.preventDefault();
            state.zoom = Math.max(0.3, Math.min(12, state.zoom * Math.exp(-e.deltaY * 0.0015)));
            redraw();
        }, {passive: false});

        window.BLOCK_CLOUD = {
            state,
            hover(i, fromPlot) {
                // A hover ends only where it started (a token or the plot)
                if (i < 0 && state.hoverFromPlot !== fromPlot) return;
                if (i === state.hovered) return;
                state.hovered = i;
                state.hoverFromPlot = fromPlot && i >= 0;
                showSelected(false);
            },
            pin(i, fromPlot) {
                state.pinned = state.pinned === i ? -1 : i;
                state.hovered = -1;
                showSelected(fromPlot);
            },
        };

        prepare();
        showTiles();
        showControls();
        draw();
        startLoop();
    });
})();
