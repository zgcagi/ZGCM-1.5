/* Scene 11 · Efficiency: the SFT speedup waterfall (B0..B11) and the 400-matrix MXFP4 precision grid. */
E.scene({
  id: "efficiency",
  build(root) {
    const C = E.C, D = window.DATA, st = {};
    const S = D.sft_speedup, Q = D.mxfp4, TS = D.training_setup;
    st.stages = S.stages;
    const fmtT = (s) => s.replace(/(\d+)h(\d+)m/, "$1 h $2 min");
    /* left: readout + waterfall */
    st.lab = E.box(root, 96, 204, 900, 30, "label", `Joint SFT · ${TS.epochs} epochs · ${TS.gpus} GPUs`);
    st.ctr = E.box(root, 90, 236, 420, 130, "big");
    st.ctr.style.cssText += `;font-size:124px;line-height:130px;color:${C.blue}`;
    st.time = E.box(root, 470, 262, 540, 90, "");
    st.time.innerHTML = `<div style="font:500 22px/30px var(--zg-sans);color:${C.muted}">training time</div>` +
      `<div style="font:600 30px/40px var(--zg-sans);color:${C.ink2}"><span style="color:${C.muted};font-weight:500">${fmtT(S.baseline_time)}</span> → <span style="color:${C.blue}">${fmtT(S.projected_final.time)}</span></div>`;
    const y0 = 396, RH = 40, bx = 560, ppx = 106;
    const sv = (st.sv = E.layer(root));
    E.svg("line", { x1: bx, y1: y0 - 8, x2: bx, y2: y0 + 12 * RH, stroke: C.line2, "stroke-width": 2 }, sv);
    let prev = 0;
    st.rows = S.stages.map((s, i) => {
      const y = y0 + i * RH, R = { s, y, a: i === 0 ? 0 : prev, b: s.speedup };
      prev = s.speedup;
      R.id = E.box(root, 96, y, 60, RH - 6, "");
      R.id.style.cssText += `;font:700 19px/${RH - 6}px var(--zg-sans);color:${s.projected ? C.muted : C.ink}`;
      R.id.textContent = s.id;
      R.name = E.box(root, 160, y, 390, RH - 6, "");
      R.name.style.cssText += `;font:500 19px/${RH - 6}px var(--zg-sans);color:${s.projected ? C.muted : C.ink2};white-space:nowrap`;
      R.name.textContent = s.label;
      const col = i === 0 ? "#A9BCCF" : s.projected ? "#9FB2CA" : C.navy2;
      R.rect = E.svg("rect", { y: y + 4, height: RH - 14, rx: 3, fill: col }, sv);
      if (i > 0) R.link = E.svg("line", { x1: bx + R.a * ppx, y1: y - RH + 4, x2: bx + R.a * ppx, y2: y + 4, stroke: "#9FB2CA", "stroke-width": 1.5 }, sv);
      R.val = E.box(root, 0, y, 140, RH - 6, "");
      R.val.style.cssText += `;font:${i === 7 || i === 11 ? 700 : 500} 19px/${RH - 6}px var(--zg-sans);color:${s.projected ? C.muted : C.ink};white-space:nowrap`;
      R.val.textContent = (s.projected ? "≈" : "") + s.speedup.toFixed(2) + "×";
      R.vx = bx + Math.max(R.b, 1) * ppx + 10;
      return R;
    });
    st.bx = bx; st.ppx = ppx;
    st.proj = E.box(root, 160, y0 + 12 * RH + 4, 700, 30, "");
    st.proj.innerHTML = `<span style="font:italic 400 21px/30px var(--zg-serif);color:${C.muted}">B8–B11 marked ≈ · projected stages</span>`;
    /* right: MXFP4 precision grid */
    const gx = 1130, gy = 420, cs = 21, gap = 4, n = 20;
    st.rlab = E.box(root, gx, 204, 700, 30, "label", "Native 4-bit training");
    st.four = E.box(root, gx - 6, 236, 700, 130, "");
    st.four.innerHTML = `<span class="big" style="font-size:124px;line-height:130px;color:${C.blue}">${Q.inference_speedup.toFixed(2)}×</span>` +
      `<span style="font:500 30px/38px var(--zg-sans);color:${C.ink2};margin-left:20px;display:inline-block;vertical-align:30px">faster<br>inference</span>`;
    st.ctr4 = st.four.firstChild;
    // which of the 400 screened matrices stay in W8A16 (60): final two layers' projections + GDN output projections
    const w8 = new Set();
    for (let k = 360; k < 400; k++) w8.add(k);                 // final two layers (40)
    for (let r = 0; r < 18 && w8.size < Q.w8a16_matrices - 1; r++) w8.add(r * n + 3 + ((r * 7) % 14));
    for (let k = 300; w8.size < Q.w8a16_matrices - 1; k += 7) w8.add(k);
    if (Q.screened_decoder_matrices - w8.size !== Q.mxfp4_matrices) throw new Error("grid counts mismatch");
    st.cells = [];
    const grid = E.svg("svg", { width: n * (cs + gap), height: n * (cs + gap), viewBox: `0 0 ${n * (cs + gap)} ${n * (cs + gap)}`, class: "svglayer" }, root);
    grid.style.left = gx + "px"; grid.style.top = gy + "px";
    for (let k = 0; k < Q.screened_decoder_matrices; k++) {
      const r = Math.floor(k / n), c = k % n;
      const q = E.svg("rect", { x: c * (cs + gap), y: r * (cs + gap), width: cs, height: cs, rx: 4, fill: C.line }, grid);
      st.cells.push({ q, w8: w8.has(k), d: (r + c) / (2 * n - 2) });
    }
    // LM head (the 61st W8A16 matrix)
    st.head = E.box(root, gx + n * (cs + gap) + 30, gy + n * (cs + gap) - 68, 200, 60, "");
    st.head.innerHTML = `<span style="display:inline-block;width:${cs}px;height:${cs}px;border-radius:4px;background:${C.lav500};vertical-align:middle;margin-right:10px"></span>` +
      `<span style="font:600 20px/28px var(--zg-sans);color:${C.lav};vertical-align:middle">+ LM head</span>`;
    st.gnote = E.box(root, gx, gy + n * (cs + gap) + 8, 520, 30, "");
    st.gnote.innerHTML = `<span style="font:italic 400 21px/30px var(--zg-serif);color:${C.muted}">one square per screened decoder matrix</span>`;
    st.leg = E.box(root, gx + n * (cs + gap) + 30, gy + 6, 210, 200, "");
    st.leg.innerHTML = [[C.blue, Q.mxfp4_matrices, "MXFP4"], [C.lav500, Q.w8a16_matrices - 1, "W8A16"]].map(([c, v, l]) =>
      `<div style="margin-bottom:22px"><div class="big" style="font-size:54px;line-height:58px;color:${c}">${v}</div>` +
      `<div style="font:600 20px/26px var(--zg-sans);color:${C.ink2}">${l}</div></div>`).join("") +
      `<div style="font:500 18px/24px var(--zg-sans);color:${C.muted}">of ${Q.screened_decoder_matrices} screened<br>decoder matrices</div>`;
    return st;
  },
  update(t, st) {
    const M = E.M, C = E.C;
    const ta = M("e1.agent") - 0.3, tg = M("e1.grid") - 0.35, t4 = M("e1.x4");
    E.reveal(st.lab, E.tw(t, ta - 0.2, 0.6), 8);
    let cur = 1.0;
    st.rows.forEach((R, i) => {
      const s = ta + 0.25 + i * 0.2;
      E.reveal(R.id, E.tw(t, s - 0.15, 0.4), 0);
      E.reveal(R.name, E.tw(t, s - 0.15, 0.4), 0);
      const k = E.tw(t, s, 0.45, E.ease.outQuart);
      const a = R.a * st.ppx, w = (R.b - R.a) * st.ppx * k;
      E.attr(R.rect, "x", (st.bx + a).toFixed(1));
      E.attr(R.rect, "width", Math.max(0, w).toFixed(1));
      E.attr(R.rect, "opacity", k > 0 ? 1 : 0);
      if (R.link) E.attr(R.link, "opacity", E.tw(t, s, 0.3).toFixed(3));
      E.set(R.val, "left", R.vx + "px");
      E.reveal(R.val, E.tw(t, s + 0.2, 0.35), 0);
      if (t >= s + 0.2) cur = R.b;
    });
    const last = st.rows[st.rows.length - 1];
    E.text(st.ctr, (t >= ta + 0.25 + 11 * 0.2 + 0.2 ? "" : "") + cur.toFixed(2) + "×");
    E.reveal(st.ctr, E.tw(t, ta, 0.5), 10);
    E.reveal(st.time, E.tw(t, ta + 0.25 + 11 * 0.2 + 0.3, 0.6), 10);
    E.reveal(st.proj, E.tw(t, ta + 0.25 + 8 * 0.2, 0.6), 6);
    // grid
    E.reveal(st.rlab, E.tw(t, tg - 0.2, 0.6), 8);
    st.cells.forEach((c) => {
      const k = E.tw(t, tg + c.d * 1.1, 0.35);
      E.attr(c.q, "fill", k <= 0 ? "#E6EBF1" : E.mix("#E6EBF1", c.w8 ? C.lav500 : C.blue, k));
      E.attr(c.q, "opacity", E.tw(t, tg - 0.3 + c.d * 0.5, 0.3).toFixed(3));
    });
    E.reveal(st.leg, E.tw(t, tg + 1.0, 0.6), 10);
    E.reveal(st.gnote, E.tw(t, tg + 1.2, 0.6), 6);
    E.reveal(st.head, E.tw(t, tg + 1.3, 0.6), 10);
    const k4 = E.tw(t, t4 - 0.25, 0.7, E.ease.outBack);
    E.show(st.four, E.clamp(k4), 0, (1 - E.clamp(k4)) * 16, 0.9 + 0.1 * k4);
  },
});
