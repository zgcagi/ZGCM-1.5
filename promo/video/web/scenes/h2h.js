/* Scene 7 · Head-to-head: wins against much larger models, one square per compared setting. */
E.scene({
  id: "h2h",
  build(root) {
    const C = E.C, D = window.DATA, st = {};
    const rows = D.in_distribution.rows, H = D.in_distribution.derived.head_to_head;
    const P = (id) => D.models.find((m) => m.id === id);
    const zParams = parseFloat(P("zgcm").params);
    const opp = [
      { id: "nex", note: "" },
      { id: "ornith", note: "" },
      { id: "glm", note: "publicly reported scores" },
    ];
    E.box(root, 120, 206, 900, 30, "label", `${P("zgcm").name} against`).style.color = C.blue;
    st.hdr = root.lastChild;
    st.rows = opp.map((o, i) => {
      const m = P(o.id), h = H[o.id];
      // outcome per compared setting, in table order (computed from the scores)
      const out = [];
      rows.forEach((r) => {
        const a = r.scores.zgcm, b = r.scores[o.id];
        if (b === null || b === undefined) return;
        out.push(a > b ? "w" : a === b ? "t" : "l");
      });
      const w = out.filter((x) => x === "w").length, ti = out.filter((x) => x === "t").length;
      if (w !== h.wins || ti !== h.ties || out.length !== h.compared) throw new Error("head-to-head mismatch for " + o.id);
      const y = 262 + i * 196, R = { m, h, out, y };
      R.g = E.box(root, 0, y, 1920, 180, "");
      // size bubbles (area proportional to parameters)
      const params = parseFloat(m.params), rz = 15, ro = rz * Math.sqrt(params / zParams);
      const bub = E.svg("svg", { width: 220, height: 180, viewBox: "0 0 220 180", class: "svglayer" }, R.g);
      bub.style.left = "100px";
      R.big = E.svg("circle", { cx: 110, cy: 90, r: ro, fill: C.other, opacity: 0.55 }, bub);
      R.small = E.svg("circle", { cx: 110, cy: 90 + ro - rz, r: rz, fill: C.blue }, bub);
      R.name = E.box(R.g, 350, 44, 470, 100, "");
      R.name.innerHTML = `<div style="font:600 32px/40px var(--zg-sans);color:${C.ink}">${m.name}</div>` +
        `<div style="font:500 22px/32px var(--zg-sans);color:${C.muted}">${m.params} parameters${o.note ? " · " + o.note : ""}</div>`;
      R.sq = out.map((r, j) => {
        const s = E.box(R.g, 820 + j * 42, 70, 34, 34, "");
        s.style.borderRadius = "7px";
        s.style.background = r === "w" ? C.blue : r === "t" ? "#fff" : "#E3E8EF";
        s.style.border = r === "t" ? `3px solid ${C.blue}` : "none";
        return s;
      });
      R.res = E.box(R.g, 1520, 40, 310, 110, "");
      R.res.innerHTML = `<span class="big" style="font-size:78px;color:${C.blue}">${h.wins}</span>` +
        `<span style="font:500 26px/1 var(--zg-sans);color:${C.ink2};margin-left:12px">of ${h.compared}</span>` +
        `<div style="font:500 20px/28px var(--zg-sans);color:${C.muted};margin-top:4px">${h.ties ? `wins · ${h.ties} tie` : "wins"}</div>`;
      return R;
    });
    st.size = E.box(root, 96, 856, 600, 30, "");
    st.size.innerHTML = `<span style="display:inline-flex;align-items:center;font:500 19px/30px var(--zg-sans);color:${C.muted}"><span style="width:16px;height:16px;border-radius:50%;background:${C.blue};margin-right:9px"></span>27B<span style="width:22px;height:22px;border-radius:50%;background:${C.other};margin:0 9px 0 22px"></span>opponent · circle area scales with parameters</span>`;
    st.legend = E.box(root, 820, 856, 1000, 30, "");
    st.legend.innerHTML = [["win", C.blue, "none"], ["tie", "#fff", `3px solid ${C.blue}`], ["opponent ahead", "#E3E8EF", "none"]]
      .map(([l, bg, bd]) => `<span style="display:inline-flex;align-items:center;margin-right:28px;font:500 19px/30px var(--zg-sans);color:${C.muted}"><span style="width:20px;height:20px;border-radius:5px;background:${bg};border:${bd};box-sizing:border-box;margin-right:9px"></span>${l}</span>`).join("");
    return st;
  },
  update(t, st) {
    const M = E.M;
    const tn = M("g3.nex") - 0.4, tw = M("g3.wins");
    E.reveal(st.hdr, E.tw(t, M("g3.start") - 0.4, 0.6), 8);
    E.reveal(st.legend, E.tw(t, tn + 0.8, 0.6), 8);
    E.reveal(st.size, E.tw(t, tn + 1.0, 0.6), 8);
    st.rows.forEach((R, i) => {
      const s = i === 0 ? tn : tw - 0.7 + (i - 1) * 0.55;
      const k = E.tw(t, s, 0.6, E.ease.outQuart);
      E.show(R.g, k, (1 - k) * 40, 0);
      const kb = E.tw(t, s + 0.1, 0.8, E.ease.outBack);
      E.attr(R.big, "transform", `translate(110 90) scale(${Math.max(0.001, kb).toFixed(4)}) translate(-110 -90)`);
      E.attr(R.small, "opacity", E.tw(t, s + 0.5, 0.4).toFixed(3));
      // squares fill so row 1 reaches its count as the narration says "fifteen"
      const span = i === 0 ? Math.max(0.8, tw - (s + 0.5)) : 0.75;
      R.sq.forEach((q, j) => {
        const kq = E.tw(t, s + 0.5 + (span * j) / R.sq.length, 0.25, E.ease.outBack);
        E.show(q, E.clamp(kq), 0, 0, 0.5 + 0.5 * kq);
      });
      E.reveal(R.res, E.tw(t, s + 0.5 + span, 0.5), 10);
    });
  },
});
