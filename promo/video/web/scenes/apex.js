/* Scene 9 · Robustness: APEX-Agents v1.0 -> v1.1, change vs base (Mean). Expert falls below base; ZGCM-1.5 gains on both. */
E.scene({
  id: "apex",
  build(root) {
    const C = E.C, D = window.DATA, st = {};
    const rows = D.apex_version_transfer.rows;
    const ex = rows.find((r) => r.model.startsWith("Domain Expert"));
    const zg = rows.find((r) => r.model === "ZGCM-1.5-27B");
    const dm = rows.find((r) => r.model === "DomainMix");
    st.ex = [ex.v10_delta[0], ex.v11_delta[0]];
    st.zg = [zg.v10_delta[0], zg.v11_delta[0]];
    const x0 = 520, x1 = 1140, y0 = 520, ppu = 21;
    const Y = (v) => y0 - v * ppu;
    Object.assign(st, { x0, x1, Y });
    const sv = (st.sv = E.layer(root));
    st.g10 = E.svg("line", { x1: x0, y1: 270, x2: x0, y2: 830, stroke: C.line, "stroke-width": 2 }, sv);
    st.g11 = E.svg("line", { x1: x1, y1: 270, x2: x1, y2: 830, stroke: C.line, "stroke-width": 2 }, sv);
    st.zero = E.svg("line", { x1: 330, y1: y0, x2: 1330, y2: y0, stroke: C.base, "stroke-width": 2.5, "stroke-dasharray": "9 8" }, sv);
    st.zl = E.box(root, 110, y0 - 34, 210, 70, "");
    st.zl.style.cssText += `;text-align:right;font:600 20px/26px var(--zg-sans);color:${C.muted}`;
    st.zl.innerHTML = `Qwen3.8-27B<br><span style="font-weight:500">base = 0</span>`;
    st.v10 = E.box(root, x0 - 160, 214, 320, 40, "");
    st.v11 = E.box(root, x1 - 160, 214, 320, 40, "");
    [[st.v10, "APEX-Agents 1.0"], [st.v11, "APEX-Agents 1.1"]].forEach(([n, s]) => {
      n.style.cssText += `;text-align:center;font:600 26px/40px var(--zg-sans);color:${C.ink}`;
      n.textContent = s;
    });
    // lines + points
    st.lex = E.svg("line", { x1: x0, y1: Y(st.ex[0]), x2: x1, y2: Y(st.ex[1]), stroke: C.amber500, "stroke-width": 6, "stroke-linecap": "round" }, sv);
    st.lzg = E.svg("line", { x1: x0, y1: Y(st.zg[0]), x2: x1, y2: Y(st.zg[1]), stroke: C.blue, "stroke-width": 6, "stroke-linecap": "round" }, sv);
    const pt = (x, v, col) => E.svg("circle", { cx: x, cy: Y(v), r: 12, fill: col, stroke: "#fff", "stroke-width": 4 }, sv);
    st.pex = [pt(x0, st.ex[0], C.amber500), pt(x1, st.ex[1], C.amber500)];
    st.pzg = [pt(x0, st.zg[0], C.blue), pt(x1, st.zg[1], C.blue)];
    const lab = (x, v, col, size, right) => {
      const n = E.box(root, right ? x + 26 : x - 226, Y(v) - size * 0.62, 200, size * 1.2, "big");
      n.style.cssText += `;font-size:${size}px;line-height:${size * 1.2}px;color:${col};text-align:${right ? "left" : "right"}`;
      n.textContent = E.fmt(v, 2, true);
      return n;
    };
    st.lex0 = lab(x0, st.ex[0], C.amber, 38, false);
    st.lzg0 = lab(x0, st.zg[0], C.blue, 38, false);
    st.lex1 = lab(x1, st.ex[1], C.amber, 64, true);
    st.lzg1 = lab(x1, st.zg[1], C.blue, 64, true);
    // series names
    st.nex = E.box(root, 1400, Y(st.ex[1]) - 44, 430, 90, "");
    st.nex.innerHTML = `<div style="font:600 28px/36px var(--zg-sans);color:${C.amber}">Domain Expert</div>` +
      `<div style="font:500 20px/28px var(--zg-sans);color:${C.muted}">trained on APEX-Agents 1.0 data</div>`;
    st.nzg = E.box(root, 1400, Y(st.zg[1]) - 44, 430, 120, "");
    st.nzg.innerHTML = `<div style="font:600 28px/36px var(--zg-sans);color:${C.blue}">ZGCM-1.5</div>` +
      `<div style="font:500 20px/28px var(--zg-sans);color:${C.muted}">mixed-domain training</div>` +
      `<div style="font:500 18px/26px var(--zg-sans);color:${C.muted}">DomainMix: ${E.fmt(dm.v10_delta[0], 2, true)} → ${E.fmt(dm.v11_delta[0], 2, true)}</div>`;
    st.foot = E.box(root, 110, 858, 1500, 30, "");
    st.foot.innerHTML = `<span style="font:italic 400 23px/30px var(--zg-serif);color:${C.muted}">Mean score, change vs base in points · each version compared with its own base</span>`;
    return st;
  },
  update(t, st) {
    const M = E.M;
    const te = M("a1.expert") - 0.3, tv = M("a1.v10"), tf = M("a1.fall"), tm = M("a2.mix"), tb = M("a2.both");
    const ka = E.tw(t, te, 0.8, E.ease.inOutCubic);
    E.draw(st.g10, ka); E.draw(st.g11, E.tw(t, te + 0.2, 0.8, E.ease.inOutCubic));
    E.draw(st.zero, E.tw(t, te + 0.3, 1.0, E.ease.inOutCubic));
    E.reveal(st.zl, E.tw(t, te + 0.6, 0.6), 8);
    E.reveal(st.v10, E.tw(t, te, 0.6), 10);
    E.reveal(st.v11, E.tw(t, te + 0.25, 0.6), 10);
    E.reveal(st.foot, E.tw(t, te + 0.8, 0.6), 8);
    // expert: point at v1.0, then the fall
    const kp = E.tw(t, tv - 0.15, 0.5, E.ease.outBack);
    E.attr(st.pex[0], "r", (12 * Math.max(0, kp)).toFixed(2));
    E.reveal(st.lex0, E.tw(t, tv, 0.5), 8);
    E.text(st.lex0, E.count(t, tv, 0.7, 0, st.ex[0], 2, { sign: true }));
    const kf = E.tw(t, tf - 0.1, 1.3, E.ease.inOutCubic);
    E.attr(st.lex, "x2", E.lerp(st.x0, st.x1, kf).toFixed(1));
    E.attr(st.lex, "y2", E.lerp(st.Y(st.ex[0]), st.Y(st.ex[1]), kf).toFixed(1));
    E.attr(st.lex, "opacity", kf > 0 ? 1 : 0);
    const kp1 = E.tw(t, tf + 1.1, 0.5, E.ease.outBack);
    E.attr(st.pex[1], "r", (12 * Math.max(0, kp1)).toFixed(2));
    E.reveal(st.lex1, E.tw(t, tf + 1.0, 0.5), 8);
    E.text(st.lex1, E.count(t, tf - 0.1, 1.3, st.ex[0], st.ex[1], 2, { sign: true }));
    E.reveal(st.nex, E.tw(t, tf + 1.2, 0.6), 10);
    // ZGCM-1.5
    const kz0 = E.tw(t, tm - 0.2, 0.5, E.ease.outBack);
    E.attr(st.pzg[0], "r", (12 * Math.max(0, kz0)).toFixed(2));
    E.reveal(st.lzg0, E.tw(t, tm - 0.1, 0.5), 8);
    const kz = E.tw(t, tm + 0.2, 1.2, E.ease.inOutCubic);
    E.attr(st.lzg, "x2", E.lerp(st.x0, st.x1, kz).toFixed(1));
    E.attr(st.lzg, "y2", E.lerp(st.Y(st.zg[0]), st.Y(st.zg[1]), kz).toFixed(1));
    E.attr(st.lzg, "opacity", kz > 0 ? 1 : 0);
    const kz1 = E.tw(t, tm + 1.3, 0.5, E.ease.outBack);
    E.attr(st.pzg[1], "r", (12 * Math.max(0, kz1)).toFixed(2));
    E.reveal(st.lzg1, E.tw(t, tm + 1.2, 0.5), 8);
    E.text(st.lzg1, E.count(t, tm + 0.2, 1.2, st.zg[0], st.zg[1], 2, { sign: true }));
    E.reveal(st.nzg, E.tw(t, tm + 1.4, 0.6), 10);
    // emphasis on "both"
    const kb = E.env(t, tb - 0.1, 0.3, tb + 0.6, 0.6);
    st.pzg.forEach((p) => E.attr(p, "stroke-width", (4 + 5 * kb).toFixed(2)));
  },
});
