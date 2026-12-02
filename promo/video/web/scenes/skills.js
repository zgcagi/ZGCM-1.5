/* Scene 5 · Skills: FrontierFinance R_all bars, then Toolathlon self-distillation matching the skill-prompted score. */
E.scene({
  id: "skills",
  build(root) {
    const C = E.C, D = window.DATA, st = {};
    const ff = D.frontierfinance_skill_distillation.rows;
    const get = (m, sk) => ff.find((r) => r.model === m && r.skill_at_eval === sk).r_all;
    const tl = D.toolathlon_self_distillation.rows;
    const base = 800, ppu = 5.9; // shared scale for both panels (%, from 0)
    st.base = base; st.ppu = ppu;
    const sv = (st.sv = E.layer(root));
    /* left panel: FrontierFinance */
    st.lhead = E.box(root, 120, 214, 860, 80, "");
    st.lhead.innerHTML = `<div style="font:600 30px/38px var(--zg-sans);color:${C.ink}">FrontierFinance</div>` +
      `<div style="font:500 21px/30px var(--zg-sans);color:${C.muted}">R<sub style="font-size:15px">all</sub> (%) · every model evaluated skill-free</div>`;
    const bars = [
      { v: get("Qwen3.8-27B (base)", false), l1: "Qwen3.8-27B", l2: "base", fill: C.base, col: C.ink2 },
      { v: get("Direct teacher distillation", false), l1: "Direct", l2: "distillation", fill: C.blue300, col: C.navy },
      { v: get("Skill-assisted distillation", false), l1: "Skill-assisted", l2: "distillation", fill: C.blue, col: C.blue, hero: true },
      { v: get("Qwen3.8-Flash (teacher)", false), l1: "Qwen3.8-Flash", l2: "teacher", fill: "rgba(196,204,216,0.45)", col: C.muted, dashed: true },
    ];
    E.svg("line", { x1: 120, y1: base, x2: 960, y2: base, stroke: C.line2, "stroke-width": 2 }, sv);
    st.ff = bars.map((b, i) => {
      const x = 150 + i * 206, w = 150;
      b.x = x; b.w = w;
      b.rect = E.svg("rect", { x, width: w, rx: 8, fill: b.fill, stroke: b.dashed ? C.base : "none", "stroke-width": b.dashed ? 2 : 0, "stroke-dasharray": b.dashed ? "7 6" : "none" }, sv);
      b.num = E.box(root, x - 40, 0, w + 80, 70, "big");
      b.num.style.cssText += `;text-align:center;font-size:${b.hero ? 64 : 50}px;color:${b.col}`;
      b.lab = E.box(root, x - 40, base + 14, w + 80, 60, "");
      b.lab.style.cssText += `;text-align:center;font:600 20px/26px var(--zg-sans);color:${b.hero ? C.blue : C.ink2}`;
      b.lab.innerHTML = `${b.l1}<br><span style="font-weight:500;color:${C.muted}">${b.l2}</span>`;
      return b;
    });
    // skill tag on the hero bar
    st.tag = E.box(root, bars[2].x + 12, 0, 126, 38, "");
    st.tag.style.cssText += `;border-radius:10px;background:${C.lav100};border:1.5px solid ${C.lav500};font:600 17px/35px var(--zg-sans);color:${C.lav};text-align:center`;
    st.tag.textContent = "skill-guided";
    /* right panel: Toolathlon */
    const tb = tl.find((r) => r.model === "Qwen3.8-27B (base)").score;
    const tk = tl.find((r) => r.model.startsWith("Qwen3.8-27B (base, best")).score;
    const ts = tl.find((r) => r.model.startsWith("SFT, expanded")).score;
    st.tvals = { tb, tk, ts };
    st.rhead = E.box(root, 1110, 214, 720, 80, "");
    st.rhead.innerHTML = `<div style="font:600 30px/38px var(--zg-sans);color:${C.ink}">Toolathlon</div>` +
      `<div style="font:500 21px/30px var(--zg-sans);color:${C.muted}">self-distillation · 6 pooled skill versions</div>`;
    st.raxis = E.svg("line", { x1: 1110, y1: base, x2: 1810, y2: base, stroke: C.line2, "stroke-width": 2 }, sv);
    const tbars = [
      { v: tb, l1: "Qwen3.8-27B", l2: "base, skill-free", fill: C.base, col: C.ink, x: 1170 },
      { v: ts, l1: "After SFT", l2: "skill-free", fill: C.blue, col: C.blue, x: 1420, hero: true },
    ];
    st.tl = tbars.map((b) => {
      b.w = 170;
      b.rect = E.svg("rect", { x: b.x, width: b.w, rx: 8, fill: b.fill }, sv);
      b.num = E.box(root, b.x - 40, 0, b.w + 80, 70, "big");
      b.num.style.cssText += `;text-align:center;font-size:${b.hero ? 64 : 50}px;color:${b.col}`;
      b.lab = E.box(root, b.x - 40, base + 14, b.w + 80, 60, "");
      b.lab.style.cssText += `;text-align:center;font:600 20px/26px var(--zg-sans);color:${b.hero ? C.blue : C.ink2}`;
      b.lab.innerHTML = `${b.l1}<br><span style="font-weight:500;color:${C.muted}">${b.l2}</span>`;
      b.inside = !b.hero; // the base value sits inside its bar, clear of the reference line
      return b;
    });
    const yk = base - tk * ppu;
    st.kline = E.svg("line", { x1: 1130, y1: yk, x2: 1800, y2: yk, stroke: C.lav500, "stroke-width": 3, "stroke-dasharray": "10 8" }, sv);
    st.klab = E.box(root, 1620, yk - 82, 200, 72, "");
    st.klab.style.cssText += `;text-align:right;font:600 19px/24px var(--zg-sans);color:${C.lav}`;
    st.klab.innerHTML = `base + best skill<br><span class="big" style="font-size:34px;color:${C.lav}">${tk.toFixed(1)}</span>`;
    return st;
  },
  update(t, st) {
    const M = E.M, C = E.C, base = st.base, ppu = st.ppu;
    const tb = M("s1.base"), tsk = M("s1.skill"), tm = M("s1.match");
    E.reveal(st.lhead, E.tw(t, M("s1.start") - 0.5, 0.7), 12);
    const starts = [tb - 0.25, (tb + tsk) / 2 - 0.1, tsk - 0.25, tsk + 0.9];
    st.ff.forEach((b, i) => {
      const k = E.tw(t, starts[i], 1.0, E.ease.outQuart);
      const h = b.v * ppu * k;
      E.attr(b.rect, "y", (base - h).toFixed(1)); E.attr(b.rect, "height", Math.max(0, h).toFixed(1));
      E.attr(b.rect, "opacity", k > 0 ? 1 : 0);
      E.text(b.num, E.count(t, starts[i], 1.0, 0, b.v, 2));
      E.set(b.num, "top", (base - h - (b.hero ? 80 : 66)).toFixed(1) + "px");
      E.reveal(b.num, E.tw(t, starts[i], 0.35), 0);
      E.reveal(b.lab, E.tw(t, starts[i] - 0.1, 0.5), 10);
    });
    const hero = st.ff[2], kt = E.tw(t, tsk + 0.5, 0.5, E.ease.outBack);
    E.set(st.tag, "top", (base - hero.v * ppu + 14).toFixed(1) + "px");
    E.show(st.tag, E.clamp(kt), 0, 0, 0.7 + 0.3 * kt);
    // Toolathlon
    const kr = E.tw(t, tm - 0.6, 0.6);
    E.reveal(st.rhead, kr, 12);
    E.attr(st.raxis, "opacity", kr.toFixed(3));
    const tstart = [tm - 0.35, tm + 0.55];
    st.tl.forEach((b, i) => {
      const k = E.tw(t, tstart[i], 1.0, E.ease.outQuart);
      const h = b.v * ppu * k;
      E.attr(b.rect, "y", (base - h).toFixed(1)); E.attr(b.rect, "height", Math.max(0, h).toFixed(1));
      E.attr(b.rect, "opacity", k > 0 ? 1 : 0);
      E.text(b.num, E.count(t, tstart[i], 1.0, 0, b.v, 1));
      E.set(b.num, "top", (b.inside ? base - h + 12 : base - h - 80).toFixed(1) + "px");
      E.reveal(b.num, E.tw(t, tstart[i], 0.35), 0);
      E.reveal(b.lab, E.tw(t, tstart[i] - 0.1, 0.5), 10);
    });
    const kk = E.tw(t, tm - 0.1, 0.8, E.ease.inOutCubic);
    E.draw(st.kline, kk);
    E.reveal(st.klab, E.tw(t, tm + 0.2, 0.5), 8);
    const ke = E.env(t, tstart[1] + 0.85, 0.25, tstart[1] + 1.5, 0.7);
    E.attr(st.kline, "stroke-width", (3 + 3 * ke).toFixed(2));
    E.attr(st.kline, "stroke", E.mix(C.lav500, C.blue, ke));
  },
});
