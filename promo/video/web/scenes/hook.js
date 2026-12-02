/* Scene 1 · Hook: a score that climbs next to an agent trace that keeps going. */
E.scene({
  id: "hook",
  enter: "fade",
  build(root) {
    const C = E.C, D = window.DATA;
    const row = D.in_distribution.rows.find((r) => r.benchmark === "DeepSWE v1.1");
    const st = { base: row.scores.qwen, ours: row.scores.zgcm, delta: row.delta_vs_base };
    const M = E.M;
    st.split = E.el("div", { cls: "abs", style: { inset: "0" } }, root);

    /* left: benchmark score card */
    const L = (st.left = E.box(st.split, 150, 236, 760, 560, "card"));
    E.box(L, 44, 40, 500, 26, "label", "Benchmark score");
    E.box(L, 44, 74, 600, 34, "", `<span style="font:600 28px/34px var(--zg-sans);color:${C.ink}">DeepSWE v1.1</span>`);
    st.num = E.box(L, 38, 128, 520, 170, "big blue");
    st.num.style.fontSize = "176px";
    st.chip = E.box(L, 500, 176, 200, 50, "chip");
    Object.assign(st.chip.style, { background: C.blue100, color: C.blue, fontSize: "26px", justifyContent: "center" });
    st.chip.textContent = "+" + E.fmt(st.delta, 2);
    // rising curve (two real end points; the curve between them is a visual flourish)
    const sv = E.svg("svg", { width: 680, height: 200, class: "svglayer" }, L);
    sv.style.left = "40px"; sv.style.top = "330px";
    E.svg("line", { x1: 10, y1: 170, x2: 670, y2: 170, stroke: C.line, "stroke-width": 2 }, sv);
    st.curve = E.svg("path", { d: "M 22 150 C 160 150, 230 138, 320 112 S 520 40, 640 30", fill: "none", stroke: C.blue, "stroke-width": 5, "stroke-linecap": "round" }, sv);
    st.d0 = E.svg("circle", { cx: 22, cy: 150, r: 9, fill: C.base }, sv);
    st.d1 = E.svg("circle", { cx: 640, cy: 30, r: 11, fill: C.blue, stroke: "#fff", "stroke-width": 4 }, sv);
    st.l0 = E.box(L, 44, 505, 300, 30, "small", `<span class="muted">Qwen3.8-27B</span> <b style="color:${C.ink2}">${E.fmt(st.base, 2)}</b>`);
    st.l1 = E.box(L, 380, 505, 336, 30, "small", `<span class="muted">post-trained</span> <b class="blue">${E.fmt(st.ours, 2)}</b>`);
    st.l1.style.textAlign = "right";

    /* right: agent trace that keeps going */
    const t3 = M("hook1.trace"), tc = M("hook2.calls"), tr = M("hook2.reasoning"), tf = M("hook2.fills"), td = M("hook2.done");
    const calls = [
      ["read_file", '"src/parser.py"'], ["grep", '"parse_header"'], ["run_tests", '"tests/"'],
      ["read_file", '"src/parser.py"', 1], ["grep", '"parse_header"', 1], ["edit_file", '"src/parser.py"'],
      ["run_tests", '"tests/"', 1], ["read_file", '"src/utils.py"'], ["grep", '"parse_header"', 1],
      ["read_file", '"src/parser.py"', 1], ["run_tests", '"tests/"', 1], ["grep", '"parse_header"', 1],
    ];
    const lines = [];
    let t = t3 + 0.15;
    calls.slice(0, 3).forEach((c) => { lines.push({ t, tool: c[0], arg: c[1], rep: c[2] }); t += 0.62; });
    t = Math.max(t, tc - 0.05);
    calls.slice(3, 6).forEach((c) => { lines.push({ t, tool: c[0], arg: c[1], rep: c[2] }); t += 0.36; });
    lines.push({ t: tr, kind: "think", grow: 1.4 });
    t = tr + 0.75;
    calls.slice(6).forEach((c) => { lines.push({ t, tool: c[0], arg: c[1], rep: c[2] }); t += 0.3; });
    const fill = (x) => {
      if (x < t3) return 0;
      if (x < tf) return E.lerp(0.12, 0.86, E.ease.inOutSine(E.prog(x, t3, tf - t3)));
      return E.lerp(0.86, 1, E.tw(x, tf, 0.7, E.ease.outCubic));
    };
    st.trace = K.trace(st.split, 1010, 236, 760, 560, { header: "Agent trace · illustrative", lines, fill, fullAt: td - 0.1, hotCalls: 6, lineH: 44 });

    /* the question */
    const q = (st.q = E.box(root, 160, 380, 1600, 400, ""));
    q.style.textAlign = "center";
    st.qk = E.box(q, 0, 0, 1600, 30, "label", "The central question");
    st.qk.style.color = C.blue;
    st.q1 = E.box(q, 0, 58, 1600, 100, "serif");
    st.q1.style.cssText += ";font-size:82px;line-height:96px;color:" + C.ink + ";letter-spacing:-0.015em";
    st.q1.textContent = "When does benchmark-guided post-training";
    st.q2 = E.box(q, 0, 160, 1600, 100, "serif");
    st.q2.style.cssText += ";font-size:82px;line-height:96px;color:" + C.ink + ";letter-spacing:-0.015em";
    st.q2.innerHTML = `make agents <em style="color:${C.blue};font-style:italic">more useful in practice?</em>`;
    st.q2em = st.q2.querySelector("em");
    st.q2em.style.display = "inline-block";
    return st;
  },
  update(t, st) {
    const M = E.M;
    const tq = M("hook3.q");
    // left card: centered first, then moves aside when the trace appears
    const kL = E.tw(t, 0.15, 0.9);
    const kMove = E.tw(t, M("hook1.trace") - 0.25, 0.9, E.ease.inOutCubic);
    E.show(st.left, kL, E.lerp(430, 0, kMove), (1 - kL) * 24);
    const ts = M("hook1.score");
    E.text(st.num, E.count(t, ts, 1.7, st.base, st.ours, 2));
    E.draw(st.curve, E.tw(t, ts, 1.7, E.ease.inOutCubic));
    E.attr(st.d0, "opacity", E.tw(t, 0.5, 0.5));
    const kd = E.tw(t, ts + 1.45, 0.5, E.ease.outBack);
    E.attr(st.d1, "opacity", E.clamp(kd));
    E.attr(st.d1, "r", (11 * Math.max(0, kd)).toFixed(2));
    E.reveal(st.chip, E.tw(t, ts + 1.5, 0.5), 10);
    E.reveal(st.l0, E.tw(t, 0.6, 0.6), 8);
    E.reveal(st.l1, E.tw(t, ts + 1.5, 0.6), 8);
    // trace card
    const kT = E.tw(t, M("hook1.trace") - 0.1, 0.8);
    E.show(st.trace.card, kT, (1 - kT) * 120, 0);
    st.trace.update(t);
    // recede for the question
    const kR = E.tw(t, tq - 0.55, 0.9, E.ease.inOutCubic);
    E.show(st.split, 1 - 0.9 * kR, 0, 0, 1 - 0.05 * kR, 7 * kR);
    const k1 = E.tw(t, tq - 0.05, 0.9, E.ease.outQuart), k0 = E.tw(t, tq + 0.15, 0.6);
    E.show(st.q, k1 > 0 ? 1 : 0);
    E.reveal(st.qk, k0, 10);
    E.reveal(st.q1, k1, 26, 6);
    const kq2 = E.tw(t, M("hook3.guided") + 0.5, 0.9, E.ease.outQuart);
    E.reveal(st.q2, kq2, 26, 6);
    const ke = E.tw(t, M("hook3.useful") - 0.05, 0.8, E.ease.outQuart);
    E.set(st.q2em, "opacity", (0.25 + 0.75 * ke).toFixed(3));
    E.set(st.q2em, "filter", ke < 0.99 ? `blur(${(4 * (1 - ke)).toFixed(2)}px)` : "none");
  },
});
