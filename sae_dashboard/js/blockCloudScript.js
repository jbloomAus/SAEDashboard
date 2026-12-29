// ! Using `DATA.blockCloudData` to draw the point cloud of a BSF block, linked to the sequences

(function () {
    const AXIS_COLORS = ["#ef4444", "#22c55e", "#3b82f6"]; // x, y, z (= red, green, blue in "pca" colouring)
    const LIME = "#a3e635";
    const FLAG_TOP = 1, FLAG_SAMPLE = 2, FLAG_SHOWN = 4, FLAG_BOLD = 8;
    const MONO = "Consolas, Menlo, Monaco, monospace";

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

    // Polynomial approximation of the turbo colormap
    function turbo(t) {
        t = Math.min(1, Math.max(0, t));
        const t2 = t * t, t3 = t2 * t, t4 = t3 * t, t5 = t4 * t;
        const r = 0.13572138 + 4.6153926 * t - 42.66032258 * t2 + 132.13108234 * t3 - 152.94239396 * t4 + 59.28637943 * t5;
        const g = 0.09140261 + 2.19418839 * t + 4.84296658 * t2 - 14.18503333 * t3 + 4.27729857 * t4 + 2.82956604 * t5;
        const b = 0.1066733 + 12.64194608 * t - 60.58204836 * t2 + 110.36276771 * t3 - 89.90310912 * t4 + 27.34824973 * t5;
        const c = v => Math.round(255 * Math.min(1, Math.max(0, v)));
        return `rgb(${c(r)},${c(g)},${c(b)})`;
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
        window.BLOCK_CLOUD = null;

        const title = el("h4", null, root);
        title.innerHTML = "BLOCK POINT CLOUD";
        title.title = "Each point is a token the block fires on, at the block's decoder contribution "
            + "there, in the principal axes of a uniform sample of the block's firings.";
        const panel = el("div", "bc-panel", root);
        panel.style.width = `${d.width}px`;
        if (!d.n) {
            el("div", "bc-info", panel).textContent = "This block never fired on these tokens.";
            return;
        }

        const B = d.blockSize, n = d.n, w = d.ctxWidth, h = (d.ctxWidth - 1) / 2;
        const coords = fromBase64(d.coords, d.coordsDtype);
        const acts = fromBase64(d.acts, "f4");
        const flags = fromBase64(d.flags, "u1");
        const rows = fromBase64(d.rows, "u4");
        const positions = fromBase64(d.positions, "u4");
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
            axes: [0, Math.min(1, B - 1), Math.min(2, B - 1)],
            is3d: B >= 3,
            color: "pca",
            halos: true,
            hovered: -1,
            hoverFromPlot: false,
            pinned: -1,
            restyling: false,
        };

        // ! Controls: one PC per axis, 2D/3D, colouring, halos
        const bar = el("div", "bc-bar", panel);
        const selects = ["x", "y", "z"].map((name, k) => {
            const wrap = el("span", "bc-axis", bar);
            const label = el("span", "bc-axis-label", wrap);
            label.textContent = name;
            label.style.color = AXIS_COLORS[k];
            const select = el("select", null, wrap);
            d.evr.forEach((v, i) => {
                const opt = el("option", null, select);
                opt.value = i;
                opt.textContent = `PC${i + 1} ${(100 * v).toFixed(1)}%`;
            });
            select.value = state.axes[k];
            select.addEventListener("change", () => {
                state.axes[k] = +select.value;
                draw();
            });
            return wrap;
        });
        const chip = (text, onClick) => {
            const c = el("span", "bc-chip", bar);
            c.textContent = text;
            c.addEventListener("click", onClick);
            return c;
        };
        const dimChip = chip("3D", () => {
            if (B < 3) return;
            state.is3d = !state.is3d;
            draw();
        });
        const colorChip = chip("color: pca", () => {
            state.color = state.color === "pca" ? "act" : "pca";
            draw();
        });
        const haloChip = chip("halos", () => {
            state.halos = !state.halos;
            draw();
        });
        haloChip.title = "Ring the bold tokens of the sequences";

        const plot = el("div", "bc-plot", panel);
        plot.style.width = `${d.width - 14}px`;
        plot.style.height = `${d.height}px`;

        const footer = el("div", "bc-footer", panel);
        const footerLeft = el("span", null, footer);
        const footerRight = el("span", null, footer);
        let nTop = 0, nSample = 0, nShown = 0;
        for (let i = 0; i < n; i++) {
            if (flags[i] & FLAG_TOP) nTop++;
            if (flags[i] & FLAG_SAMPLE) nSample++;
            if (flags[i] & FLAG_SHOWN) nShown++;
        }
        footerRight.textContent = `${nSample} sampled \u00b7 ${nTop} top \u00b7 ${nShown} in seqs`;
        footerRight.title = `${n} points: a uniform sample of the block's ${d.nFire} firings, its top `
            + "activations, and every token where it fires in the sequences shown.";
        const info = el("div", "bc-info", panel);

        // ! Plot
        const hoverText = Array.from({length: n}, (_, i) =>
            `${escapeHtml(JSON.stringify(tokStr(ctx[i * w + h])))}  ||z|| ${acts[i].toFixed(2)}`);
        const sizes = Array.from(flags, f => (f & FLAG_TOP ? 4 : 2.5));
        const haloIdx = []; // the bold tokens of the sequences
        for (let i = 0; i < n; i++) if (flags[i] & FLAG_BOLD) haloIdx.push(i);

        function pointColors(cols) {
            if (state.color === "act") {
                let max = 0;
                for (let i = 0; i < n; i++) max = Math.max(max, acts[i]);
                return Array.from(acts, v => turbo(v / (max || 1)));
            }
            // PCA position: each displayed PC drives one of red, green, blue, over a common span
            const lo = cols.map(c => percentile(c, 0.01));
            const span = Math.max(1e-12, ...cols.map((c, k) => percentile(c, 0.99) - lo[k]));
            const ch = (c, k, i) => Math.round(255 * (0.25 + 0.75 * Math.min(1, Math.max(0, (c[i] - lo[k]) / span))));
            return Array.from({length: n}, (_, i) =>
                `rgb(${ch(cols[0], 0, i)},${ch(cols[1], 1, i)},${ch(cols[2], 2, i)})`);
        }

        function draw() {
            dimChip.textContent = state.is3d ? "3D" : "2D";
            dimChip.classList.toggle("bc-on", state.is3d);
            colorChip.textContent = `color: ${state.color}`;
            colorChip.classList.toggle("bc-on", state.color === "pca");
            haloChip.classList.toggle("bc-on", state.halos);
            selects[2].style.display = state.is3d ? "" : "none";

            const cols = state.axes.map(column);
            const [x, y, z] = cols;
            const anchor = state.axes.map(a => d.origin[a]);
            const pick = (arr, idx) => idx.map(i => arr[i]);
            const traceType = state.is3d ? "scatter3d" : "scattergl";
            const xyz = (idx) => state.is3d
                ? {x: pick(x, idx), y: pick(y, idx), z: pick(z, idx)}
                : {x: pick(x, idx), y: pick(y, idx)};
            // A trace that is empty when first drawn can't be restyled in plotly's 3D scenes, so
            // the halo and ring traces always have points (an invisible one when they are unused)
            const atAnchor = state.is3d
                ? {x: [anchor[0]], y: [anchor[1]], z: [anchor[2]]}
                : {x: [anchor[0]], y: [anchor[1]]};
            const all = Array.from({length: n}, (_, i) => i);
            const showHalos = state.halos && haloIdx.length > 0;

            const traces = [
                {
                    type: traceType, mode: "markers", ...xyz(all),
                    marker: {size: sizes, color: pointColors(cols), line: {width: 0}},
                    hovertext: hoverText, hoverinfo: "text",
                },
                {
                    type: traceType, mode: "markers", ...(showHalos ? xyz(haloIdx) : atAnchor),
                    marker: {size: state.is3d ? 6 : 8, symbol: "circle-open", color: "rgba(255,255,255,0.7)", line: {width: 1}},
                    opacity: showHalos ? 1 : 0,
                    hoverinfo: "skip",
                },
                {
                    type: traceType, mode: "markers", ...atAnchor,
                    marker: {size: 16, symbol: "circle-open", color: LIME, line: {width: 2}},
                    opacity: 0,
                    hoverinfo: "skip",
                },
            ];
            // Axis lines from the point where the block's contribution is zero
            let reach = 0;
            for (const c of cols.slice(0, state.is3d ? 3 : 2)) reach = Math.max(reach, percentile(c, 0.99) - percentile(c, 0.01));
            (state.is3d ? [0, 1, 2] : [0, 1]).forEach(k => {
                const end = anchor.slice();
                end[k] += 0.35 * reach;
                const line = state.is3d
                    ? {x: [anchor[0], end[0]], y: [anchor[1], end[1]], z: [anchor[2], end[2]]}
                    : {x: [anchor[0], end[0]], y: [anchor[1], end[1]]};
                traces.push({
                    type: traceType, mode: "lines", ...line,
                    line: {color: AXIS_COLORS[k], width: state.is3d ? 4 : 2},
                    hoverinfo: "skip",
                });
            });

            const axis = k => ({
                title: {text: `PC${state.axes[k] + 1}`, font: {color: AXIS_COLORS[k], size: 11, family: MONO}},
                color: "#8a909c",
                gridcolor: "#262a33",
                zerolinecolor: "#262a33",
                tickfont: {size: 9, family: MONO},
            });
            const layout = {
                paper_bgcolor: "#0d0f14",
                plot_bgcolor: "#0d0f14",
                margin: {l: state.is3d ? 0 : 40, r: state.is3d ? 0 : 10, t: state.is3d ? 0 : 10, b: state.is3d ? 0 : 35},
                showlegend: false,
                hovermode: "closest",
                hoverlabel: {bgcolor: "#171a21", bordercolor: LIME, font: {family: MONO, size: 11, color: "#e5e7eb"}},
                uirevision: `${state.axes.join(",")}|${state.is3d}`,
                font: {family: MONO},
            };
            if (state.is3d) {
                layout.scene = {
                    bgcolor: "#0d0f14",
                    aspectmode: "data",
                    camera: {eye: {x: 1.35, y: 1.35, z: 0.95}},
                    xaxis: {...axis(0), showbackground: false, showspikes: false},
                    yaxis: {...axis(1), showbackground: false, showspikes: false},
                    zaxis: {...axis(2), showbackground: false, showspikes: false},
                };
            } else {
                layout.xaxis = axis(0);
                layout.yaxis = {...axis(1), scaleanchor: "x"};
            }
            footerLeft.innerHTML = state.axes.slice(0, state.is3d ? 3 : 2)
                .map((a, k) => `<span style="color:${AXIS_COLORS[k]}">PC${a + 1}</span> ${(100 * d.evr[a]).toFixed(1)}%`)
                .join("  ");
            Plotly.react(plot, traces, layout, {
                displaylogo: false,
                responsive: false,
                modeBarButtons: state.is3d ? [["resetCameraDefault3d", "orbitRotation", "tableRotation"]] : [["zoom2d", "pan2d", "resetScale2d"]],
            });
            showSelected();
        }

        // ! Linking: the hovered (else the pinned) point is ringed, described, and its tokens marked
        function showSelected(scroll) {
            const i = state.hovered >= 0 ? state.hovered : state.pinned;
            if (plot.data) {
                const at = i >= 0 ? state.axes.map(a => coords[i * B + a]) : state.axes.map(a => d.origin[a]);
                const update = {x: [[at[0]]], y: [[at[1]]], opacity: i >= 0 ? 1 : 0};
                if (state.is3d) update.z = [[at[2]]];
                // Redrawing a 3D scene emits "plotly_unhover", which mustn't clear the hover
                state.restyling = true;
                const done = () => { state.restyling = false; };
                Promise.resolve(Plotly.restyle(plot, update, [2])).then(done, done);
            }

            document.querySelectorAll(".token.bc-linked").forEach(t => t.classList.remove("bc-linked"));
            if (i < 0) {
                info.innerHTML = "Hover a point, or a token in the sequences, to link them. Click to pin.";
                return;
            }
            const linked = document.querySelectorAll(`.token[data-pt="${i}"]`);
            linked.forEach(t => t.classList.add("bc-linked"));
            if (scroll && linked.length) linked[0].scrollIntoView({block: "nearest", inline: "nearest"});

            const kinds = [];
            if (flags[i] & FLAG_TOP) kinds.push("top");
            if (flags[i] & FLAG_SAMPLE) kinds.push("sample");
            if (flags[i] & FLAG_SHOWN) kinds.push(`in seqs (${linked.length}x${flags[i] & FLAG_BOLD ? ", bold" : ""})`);
            const toks = [];
            for (let j = 0; j < w; j++) {
                const s = escapeHtml(tokStr(ctx[i * w + j]));
                toks.push(j === h ? `<span class="bc-ctx-tok">${s}</span>` : s);
            }
            info.innerHTML = `${state.hovered < 0 ? "<span style='color:" + LIME + "'>pinned</span> \u00b7 " : ""}`
                + `||z|| ${acts[i].toFixed(3)} \u00b7 prompt ${rows[i]}, pos ${positions[i]} \u00b7 ${kinds.join(", ")}`
                + `<br><span class="bc-ctx">${toks.join("")}</span>`;
        }

        plot.addEventListener("mouseleave", () => window.BLOCK_CLOUD.hover(-1, true));

        window.BLOCK_CLOUD = {
            state,
            hover(i, fromPlot) {
                // A hover ends only where it started (a token or the plot)
                if (i < 0 && (state.hoverFromPlot !== fromPlot || (fromPlot && state.restyling))) return;
                if (i === state.hovered) return;
                state.hovered = i;
                state.hoverFromPlot = fromPlot;
                showSelected(false);
            },
            pin(i, fromPlot) {
                state.pinned = state.pinned === i ? -1 : i;
                state.hovered = -1;
                showSelected(fromPlot);
            },
        };

        draw();
        plot.on("plotly_hover", ev => {
            const p = ev.points && ev.points[0];
            if (p && p.curveNumber === 0) window.BLOCK_CLOUD.hover(p.pointNumber, true);
        });
        plot.on("plotly_unhover", () => window.BLOCK_CLOUD.hover(-1, true));
        plot.on("plotly_click", ev => {
            const p = ev.points && ev.points[0];
            if (p && p.curveNumber === 0) window.BLOCK_CLOUD.pin(p.pointNumber, true);
        });
    });
})();
