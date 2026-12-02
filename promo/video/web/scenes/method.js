/* Scene 3 · Method: the Environment–Task RSI loop, built node by node, then 12 families -> joint SFT. */
E.scene({
  id: "method",
  build(root) {
    const C = E.C, D = window.DATA, M = E.M, st = {};
    const cx = 960, cy = 566, rx = 480, ry = 268;
    const TAU = Math.PI * 2, th = (i) => -Math.PI / 2 + (i * TAU) / 7;
    const pt = (a) => [cx + rx * Math.cos(a), cy + ry * Math.sin(a)];
    const arc = (a, b, n = 48) => {
      let d = "";
      for (let k = 0; k <= n; k++) { const [x, y] = pt(a + ((b - a) * k) / n); d += (k ? " L " : "M ") + x.toFixed(1) + " " + y.toFixed(1); }
      return d;
    };
    Object.assign(st, { cx, cy, rx, ry, th, pt, TAU });

    /* phase A: loop */
    const A = (st.A = E.el("div", { cls: "abs", style: { inset: "0" } }, root));
    const sv = E.layer(A);
    const defs = E.svg("defs", {}, sv);
    const gl = E.svg("radialGradient", { id: "mpulse" }, defs);
    E.svg("stop", { offset: "0", "stop-color": C.blue, "stop-opacity": "0.55" }, gl);
    E.svg("stop", { offset: "1", "stop-color": C.blue, "stop-opacity": "0" }, gl);
    st.track = E.svg("path", { d: arc(0, TAU, 160), fill: "none", stroke: C.lav300, "stroke-width": 2.5, "stroke-dasharray": "2 10", "stroke-linecap": "round" }, sv);
    st.segs = [];
    for (let i = 0; i < 7; i++) {
      const s = E.svg("path", { d: arc(th(i), th(i + 1)), fill: "none", stroke: i === 6 ? C.lav500 : C.blue, "stroke-width": 4, "stroke-linecap": "round" }, sv);
      st.segs.push(s);
    }
    // chevrons at mid-arcs
    st.chev = [];
    for (let i = 0; i < 7; i++) {
      const a = (th(i) + th(i + 1)) / 2, [x, y] = pt(a);
      const dx = -rx * Math.sin(a), dy = ry * Math.cos(a), ang = (Math.atan2(dy, dx) * 180) / Math.PI;
      const g = E.svg("g", { transform: `translate(${x.toFixed(1)} ${y.toFixed(1)}) rotate(${ang.toFixed(1)})` }, sv);
      E.svg("path", { d: "M -9 -10 L 5 0 L -9 10", fill: "none", stroke: i === 6 ? C.lav500 : C.blue, "stroke-width": 4, "stroke-linecap": "round", "stroke-linejoin": "round" }, g);
      st.chev.push(g);
    }
    st.glow = E.svg("circle", { r: 34, fill: "url(#mpulse)" }, sv);
    st.dot = E.svg("circle", { r: 10, fill: C.blue, stroke: "#fff", "stroke-width": 3.5 }, sv);

    // center label
    st.ctr = E.box(A, cx - 330, cy - 92, 660, 200, "");
    st.ctr.style.textAlign = "center";
    st.ctr.innerHTML = `<div class="serif" style="font-size:52px;line-height:62px;color:${C.ink};letter-spacing:-0.01em">Environment–Task RSI</div>` +
      `<div style="font:500 24px/34px var(--zg-sans);color:${C.muted};margin-top:6px">recursive self-improvement</div>`;
    st.rounds = E.box(A, cx - 120, cy + 56, 240, 40, "");
    st.rounds.style.textAlign = "center";
    st.rounds.innerHTML = `<span style="font:600 17px/40px var(--zg-sans);letter-spacing:.1em;text-transform:uppercase;color:${C.lav};margin-right:12px;vertical-align:middle">rounds</span>` +
      [0, 1, 2].map(() => `<span style="display:inline-block;width:14px;height:14px;border-radius:50%;margin:0 4px;vertical-align:middle;border:2px solid ${C.lav500}"></span>`).join("");
    st.rdots = [...st.rounds.querySelectorAll("span")].slice(1);

    // node cards
    const nodes = [
      ["Evaluate", "public benchmarks"], ["Analyze failures", "traces, tools, feedback"], ["Decompose", "atomic capabilities"],
      ["Build", "new tasks + environments"], ["Validate", "quality + decontamination"], ["Roll out", "verified trajectories"],
      ["Train", "a benchmark expert"],
    ];
    st.nodes = nodes.map(([a, b], i) => {
      const [x, y] = pt(th(i));
      const n = E.box(A, x - 170, y - 47, 340, 94, "card");
      n.style.borderRadius = "16px"; n.style.background = "rgba(255,255,255,0.96)";
      n.innerHTML = `<div style="position:absolute;left:18px;top:28px;width:38px;height:38px;border-radius:50%;background:${C.navy};color:#fff;font:700 20px/38px var(--zg-sans);text-align:center">${i + 1}</div>` +
        `<div style="position:absolute;left:72px;top:17px;font:600 25px/32px var(--zg-sans);color:${C.ink}">${a}</div>` +
        `<div style="position:absolute;left:72px;top:50px;font:500 19px/26px var(--zg-sans);color:${C.muted};white-space:nowrap">${b}</div>`;
      return n;
    });
    st.tn = [M("m1.n1"), M("m1.n2"), M("m1.n3"), M("m1.n4"), M("m1.n5"), M("m2.n6"), M("m2.n7")];

    /* phase B: 12 families + general data -> joint SFT -> ZGCM-1.5-27B */
    const Bl = (st.B = E.el("div", { cls: "abs", style: { inset: "0" } }, root));
    const bs = E.layer(Bl);
    st.fam = D.benchmarks.targeted_families;
    E.box(Bl, 120, 300, 600, 30, "label", `${st.fam.length} benchmark families`).style.color = C.blue;
    st.famLabel = Bl.lastChild;
    const cw = 252, ch = 60, gx = 16, gy = 16, x0 = 120, y0 = 344;
    st.chips = st.fam.map((f, i) => {
      const c = i % 3, r = Math.floor(i / 3);
      const n = E.box(Bl, x0 + c * (cw + gx), y0 + r * (ch + gy), cw, ch, "");
      n.style.cssText += `;border-radius:14px;background:${C.blue100};border:1.5px solid ${C.blue300};font:600 22px/57px var(--zg-sans);color:${C.navy};text-align:center;white-space:nowrap`;
      n.textContent = f;
      n.__cx = x0 + 3 * cw + 2 * gx; n.__cy = y0 + r * (ch + gy) + ch / 2 + (c - 1) * 13;
      return n;
    });
    const gyy = y0 + 4 * (ch + gy) + 18;
    st.gen = E.box(Bl, x0, gyy, 3 * cw + 2 * gx, 70, "");
    st.gen.style.cssText += `;border-radius:14px;background:rgba(255,255,255,0.7);border:1.5px dashed ${C.base};text-align:center;font:600 22px/67px var(--zg-sans);color:${C.ink2}`;
    st.gen.innerHTML = `General data <span style="font-weight:500;color:${C.muted}">· math · search · coding · chat</span>`;
    st.gen.__cx = x0 + 3 * cw + 2 * gx; st.gen.__cy = gyy + 35;
    // joint SFT block
    const bx = 1090, by = 444, bw = 270, bh = 250;
    st.sft = E.box(Bl, bx, by, bw, bh, "");
    st.sft.style.cssText += `;border-radius:22px;background:${C.navy};box-shadow:0 18px 40px rgba(36,78,120,0.25);text-align:center;color:#fff`;
    st.sft.innerHTML = `<div style="font:400 52px/60px var(--zg-serif);margin-top:62px">Joint SFT</div>` +
      `<div style="font:500 21px/30px var(--zg-sans);color:#C9D8EA;margin-top:12px">from Qwen3.8-27B</div>` +
      `<div style="font:500 21px/30px var(--zg-sans);color:#C9D8EA">${D.training_setup.epochs} epochs · ${D.training_setup.gpus} GPUs</div>`;
    // flows
    st.flows = [...st.chips, st.gen].map((c, i, arr) => {
      const ty = by + 40 + (i * (bh - 80)) / (arr.length - 1);
      const sx = c.__cx + 8, sy = c.__cy, ex = bx - 6, mx = (sx + ex) / 2;
      const p = E.svg("path", { d: `M ${sx} ${sy} C ${mx} ${sy}, ${mx} ${ty}, ${ex} ${ty}`, fill: "none", stroke: i === arr.length - 1 ? C.base : C.blue300, "stroke-width": 2.2 }, bs);
      const d = E.svg("circle", { r: 5, fill: i === arr.length - 1 ? C.base : C.blue }, bs);
      return { p, d, ph: (i * 0.37) % 1 };
    });
    st.arrow = E.svg("path", { d: `M ${bx + bw + 14} ${by + bh / 2} L ${1452} ${by + bh / 2}`, stroke: C.navy, "stroke-width": 3, fill: "none", "stroke-linecap": "round" }, bs);
    st.ahead = E.svg("path", { d: `M 1440 ${by + bh / 2 - 11} L 1458 ${by + bh / 2} L 1440 ${by + bh / 2 + 11}`, stroke: C.navy, "stroke-width": 3, fill: "none", "stroke-linecap": "round", "stroke-linejoin": "round" }, bs);
    st.out = E.box(Bl, 1478, by + 40, 346, 170, "card");
    st.outMark = K.mark(st.out, 22, 12, 84);
    K.wordmark(st.out, 112, 34, 46, false);
    E.box(st.out, 112, 92, 220, 30, "", `<span style="font:500 21px/30px var(--zg-sans);color:${C.muted}">27B · one joint model</span>`);
    return st;
  },
  update(t, st) {
    const M = E.M, C = E.C, TAU = st.TAU, th = st.th;
    const tn = st.tn, tl = M("m2.loop"), tx = M("m2.next"), tB = M("m3.chips") - 0.35;
    /* ----- phase A ----- */
    const kA = 1 - E.tw(t, tB - 0.1, 0.45, E.ease.inOutCubic);
    E.show(st.A, kA, 0, 0, 1 - 0.06 * (1 - kA));
    E.draw(st.track, E.tw(t, M("m1.rsi") - 0.2, 1.6, E.ease.inOutCubic));
    E.reveal(st.ctr, E.tw(t, M("m1.rsi") - 0.1, 0.9, E.ease.outQuart), 16, 4);
    st.nodes.forEach((n, i) => {
      const k = E.tw(t, tn[i] - 0.12, 0.55, E.ease.outBack);
      E.show(n, E.clamp(k * 1.3), 0, 0, 0.82 + 0.18 * k);
    });
    for (let i = 0; i < 6; i++) E.draw(st.segs[i], E.tw(t, tn[i + 1] - 0.55, 0.55, E.ease.inOutSine));
    E.draw(st.segs[6], E.tw(t, tl, 0.6, E.ease.inOutSine));
    st.chev.forEach((g, i) => {
      const ta = i < 6 ? tn[i + 1] - 0.25 : tl + 0.3;
      E.attr(g, "opacity", E.tw(t, ta, 0.3).toFixed(3));
    });
    // pulse angle (keyframed)
    const key = [[tn[0] - 0.3, th(0)]];
    for (let i = 1; i < 7; i++) key.push([tn[i] - 0.55, th(i - 1)], [tn[i], th(i)]);
    key.push([tl, th(6)], [tl + 0.6, th(7)], [tx, th(10)], [tB + 0.3, th(14)]);
    let a = key[0][1];
    for (let j = 0; j < key.length - 1; j++) {
      const [ta, va] = key[j], [tb, vb] = key[j + 1];
      if (t >= ta) a = t >= tb ? vb : E.lerp(va, vb, E.ease.inOutSine(E.prog(t, ta, tb - ta)));
    }
    const [px, py] = st.pt(a);
    const kd = E.tw(t, tn[0] - 0.3, 0.4);
    [st.dot, st.glow].forEach((c) => { E.attr(c, "cx", px.toFixed(1)); E.attr(c, "cy", py.toFixed(1)); E.attr(c, "opacity", kd.toFixed(3)); });
    // rounds: filled as the pulse passes "Evaluate"
    const rt = [tn[0], tl + 0.6, tB + 0.3];
    st.rdots.forEach((d, i) => E.set(d, "background", t >= rt[i] ? C.lav500 : "transparent"));
    E.reveal(st.rounds, E.tw(t, tn[0], 0.6), 8);
    // node flashes on the second pass: failures (amber), build (blue)
    const flash = (n, t0, col) => {
      const k = E.env(t, t0 - 0.1, 0.25, t0 + 0.9, 0.6);
      E.set(n, "border-color", k > 0 ? E.mix(C.line, col, k) : C.line);
      E.set(n, "box-shadow", k > 0 ? `0 0 0 ${(6 * k).toFixed(1)}px ${col}22, 0 10px 30px rgba(30,42,60,0.06)` : "0 1px 2px rgba(30,42,60,0.04), 0 10px 30px rgba(30,42,60,0.06)");
    };
    flash(st.nodes[1], tl + 0.95, C.amber500);
    flash(st.nodes[3], tx - 0.05, C.blue);
    flash(st.nodes[0], tl + 0.6, C.lav500);
    /* ----- phase B ----- */
    const kB = E.tw(t, tB + 0.35, 0.6);
    E.show(st.B, kB > 0 ? 1 : 0);
    E.reveal(st.famLabel, kB, 10);
    st.chips.forEach((c, i) => E.reveal(c, E.tw(t, tB + 0.4 + i * 0.08, 0.5, E.ease.outQuart), 14));
    E.reveal(st.gen, E.tw(t, M("m3.general") - 0.15, 0.55, E.ease.outQuart), 14);
    const tm = M("m3.merge") - 0.2;
    st.flows.forEach((f, i) => {
      E.draw(f.p, E.tw(t, tm + i * 0.03, 0.6, E.ease.inOutSine));
      const run = t - (tm + 0.5);
      if (run > 0) {
        const L = f.p.__len || f.p.getTotalLength();
        const u = (run * 0.55 + f.ph) % 1;
        const P = f.p.getPointAtLength(u * L);
        E.attr(f.d, "cx", P.x.toFixed(1)); E.attr(f.d, "cy", P.y.toFixed(1));
        E.attr(f.d, "opacity", (E.clamp(run / 0.3) * Math.sin(Math.PI * u) * 0.95).toFixed(3));
      } else E.attr(f.d, "opacity", 0);
    });
    E.show(st.sft, E.tw(t, tm + 0.25, 0.5), 0, 0, 0.92 + 0.08 * E.tw(t, tm + 0.25, 0.6, E.ease.outBack));
    const to = M("m3.model") - 0.45;
    E.draw(st.arrow, E.tw(t, to - 0.25, 0.4));
    E.attr(st.ahead, "opacity", E.tw(t, to, 0.2).toFixed(3));
    E.show(st.out, E.tw(t, to, 0.6), (1 - E.tw(t, to, 0.6)) * 30, 0);
    st.outMark.update(E.prog(t, to + 0.05, 1.0));
  },
});
