/* Scene 4 · Rollouts: three routes; skills guide rollouts and step aside before SFT. */
E.scene({
  id: "routes",
  build(root) {
    const C = E.C, D = window.DATA, st = {};
    const T = D.training_setup.teachers;
    const lanes = [
      { y: 300, title: "Teacher distillation", sub: T.direct.join(" / "), tint: C.blue200, dot: C.navy2, skill: false },
      { y: 480, title: "Skill-assisted teacher distillation", sub: "Qwen3.8-Flash + SkillOpt-Lite skill", tint: C.blue300, dot: C.blue, skill: true },
      { y: 660, title: "Skill-assisted self-distillation", sub: "Qwen3.8-27B + multiple skills", tint: C.lav300, dot: C.lav500, skill: true },
    ];
    st.lanes = lanes;
    const sv = (st.sv = E.layer(root));
    const LH = 150, tx0 = 640, tx1 = 1090;
    lanes.forEach((L, i) => {
      const g = (L.g = E.el("div", { cls: "abs", style: { inset: "0" } }, root));
      const card = (L.card = E.box(g, 110, L.y, 500, LH - 18, "card"));
      card.style.borderRadius = "16px";
      card.innerHTML = `<div style="position:absolute;left:0;top:0;bottom:0;width:10px;border-radius:16px 0 0 16px;background:${L.tint}"></div>` +
        `<div style="position:absolute;left:34px;top:26px;font:600 25px/32px var(--zg-sans);color:${C.ink};white-space:nowrap">${L.title}</div>` +
        `<div style="position:absolute;left:34px;top:68px;font:500 20px/28px var(--zg-sans);color:${C.muted};white-space:nowrap">${L.sub}</div>`;
      const cyL = L.y + (LH - 18) / 2;
      L.cy = cyL;
      L.trackLine = E.svg("line", { x1: tx0, y1: cyL, x2: tx1, y2: cyL, stroke: C.line2, "stroke-width": 2.5, "stroke-linecap": "round" }, sv);
      L.steps = [];
      for (let k = 0; k < 7; k++) L.steps.push(E.svg("rect", { width: 34, height: 18, rx: 9, y: cyL - 9, fill: L.dot }, sv));
      if (L.skill) {
        const sk = (L.sk = E.box(g, 676, cyL - 76, 150, 46, ""));
        sk.style.cssText += `;border-radius:12px;background:${C.lav100};border:1.5px solid ${C.lav500};font:600 20px/43px var(--zg-sans);color:${C.lav};text-align:center`;
        sk.innerHTML = `<svg width="18" height="22" viewBox="0 0 18 22" style="vertical-align:-4px;margin-right:9px"><path d="M2 1h9l5 5v15H2z" fill="none" stroke="${C.lav}" stroke-width="2" stroke-linejoin="round"/><path d="M5 10h8M5 14h8M5 18h5" stroke="${C.lav}" stroke-width="2" stroke-linecap="round"/></svg>skill`;
        L.clip = E.svg("line", { x1: 751, y1: cyL - 30, x2: 751, y2: cyL - 8, stroke: C.lav500, "stroke-width": 2.5, "stroke-dasharray": "3 4" }, sv);
      }
    });
    E.box(root, tx0, 250, 450, 30, "label", "Rollouts").style.textAlign = "center";
    st.rollLabel = root.lastChild;
    // SFT / student card
    const sx = 1330, sy = 300, sw = 480, sh = 492;
    st.sft = E.box(root, sx, sy, sw, sh, "card");
    st.sft.innerHTML = `<div style="position:absolute;left:36px;top:28px;font:400 52px/60px var(--zg-serif);color:${C.ink}">SFT</div>` +
      `<div style="position:absolute;left:36px;top:94px;font:500 22px/30px var(--zg-sans);color:${C.muted}">student · ${D.meta.base_model}</div>`;
    // in-sample check panel
    st.chk = E.box(st.sft, 36, 156, sw - 72, 170, "");
    st.chk.style.cssText += `;border-radius:14px;background:${C.blue100};`;
    E.box(st.chk, 24, 18, 380, 28, "", `<span style="font:600 21px/28px var(--zg-sans);color:${C.navy}">One-epoch in-sample check</span>`);
    E.box(st.chk, 24, 50, 380, 26, "", `<span style="font:500 18px/26px var(--zg-sans);color:${C.muted}">student score on the training tasks</span>`);
    const bb = E.svg("svg", { width: sw - 72, height: 170, viewBox: `0 0 ${sw - 72} 170`, class: "svglayer" }, st.chk);
    E.svg("line", { x1: 24, y1: 150, x2: 300, y2: 150, stroke: C.line2, "stroke-width": 2 }, bb);
    st.bBefore = E.svg("rect", { x: 60, width: 64, rx: 6, fill: C.base }, bb);
    st.bAfter = E.svg("rect", { x: 170, width: 64, rx: 6, fill: C.blue }, bb);
    // bars rise from the baseline (y 150) and stay under the subtitle (line box ends at y 76)
    // with a 16 px gap, including the ~7.5% overshoot of the AFTER bar's outBack ease
    st.hAfter = Math.floor((150 - 76 - 16) / 1.076);   // 53
    st.hBefore = Math.round((st.hAfter * 70) / 98);    // 38 (same before/after ratio)
    st.tBefore = E.box(st.chk, 44, 152, 100, 20, "", `<span style="font:500 15px/18px var(--zg-sans);color:${C.muted};letter-spacing:.06em;text-transform:uppercase">before</span>`);
    st.tAfter = E.box(st.chk, 160, 152, 100, 20, "", `<span style="font:500 15px/18px var(--zg-sans);color:${C.blue};letter-spacing:.06em;text-transform:uppercase">after</span>`);
    [st.tBefore, st.tAfter].forEach((n) => (n.style.textAlign = "center"));
    st.tBefore.style.left = "42px"; st.tAfter.style.left = "152px";
    st.tick = E.box(st.chk, 322, 84, 60, 60, "");
    st.tick.innerHTML = `<svg width="60" height="60" viewBox="0 0 60 60"><circle cx="30" cy="30" r="27" fill="${C.blue}"/><path d="M17 31l9 9 17-19" fill="none" stroke="${C.paper}" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
    // skill-free chip
    st.free = E.box(st.sft, 36, 356, sw - 72, 100, "");
    st.free.style.cssText += `;border-radius:14px;border:1.5px solid ${C.blue};background:${C.inset};`;
    st.free.innerHTML = `<div style="position:absolute;left:24px;top:16px;font:600 25px/32px var(--zg-sans);color:${C.blue}">Trains and runs skill-free</div>` +
      `<div style="position:absolute;left:24px;top:54px;font:500 19px/28px var(--zg-sans);color:${C.muted}">skill text stripped from training prompts</div>`;
    // converging flows
    st.flows = lanes.map((L, i) => {
      const ty = sy + 120 + i * 120, ex = sx - 8;
      const p = E.svg("path", { d: `M ${tx1 + 10} ${L.cy} C ${tx1 + 130} ${L.cy}, ${ex - 120} ${ty}, ${ex} ${ty}`, fill: "none", stroke: C.blue300, "stroke-width": 2.5 }, sv);
      return p;
    });
    return st;
  },
  update(t, st) {
    const M = E.M, C = E.C;
    const tl = [M("r1.lane1"), M("r1.lane2"), M("r1.lane3")];
    const ts = M("r3.skill"), ta = M("r3.aside"), tf = M("r3.free");
    E.reveal(st.rollLabel, E.tw(t, M("r1.start"), 0.6), 8);
    E.reveal(st.sft, E.tw(t, M("r1.start") - 0.15, 0.8), 18);
    st.lanes.forEach((L, i) => {
      const k = E.tw(t, tl[i] - 0.25, 0.7, E.ease.outQuart);
      E.show(L.card, k, (1 - k) * -40, 0);
      const nxt = i < 2 ? tl[i + 1] - 0.15 : M("r2.start") - 0.2;
      const hl = E.env(t, tl[i] - 0.2, 0.3, nxt, 0.35);
      E.set(L.card, "border-color", hl > 0 ? E.mix(C.line2, L.dot, hl) : C.line2);
      E.set(L.card, "box-shadow", hl > 0 ? `0 0 0 ${(5 * hl).toFixed(1)}px ${L.dot}1f, 0 10px 30px rgba(3,7,17,0.24)` : "0 1px 2px rgba(30,42,60,0.04), 0 10px 30px rgba(3,7,17,0.24)");
      E.attr(L.trackLine, "opacity", k.toFixed(3));
      E.draw(st.flows[i], E.tw(t, tl[i] + 0.2, 0.8, E.ease.inOutSine));
      // trajectory capsules move along the track (pure function of t)
      L.steps.forEach((r, j) => {
        const u = (((t - tl[i]) * 0.32 + j / L.steps.length) % 1 + 1) % 1;
        const x = 640 + u * 420;
        const o = t < tl[i] ? 0 : E.clamp((t - tl[i]) / 0.4) * Math.min(1, u * 8, (1 - u) * 8);
        E.attr(r, "x", (x - 17).toFixed(1));
        E.attr(r, "opacity", o.toFixed(3));
      });
      if (L.sk) {
        const kin = E.tw(t, tl[i] + 0.15, 0.6, E.ease.outBack);
        const lift = E.tw(t, ta - 0.1, 0.9, E.ease.inOutCubic);
        const glow = E.env(t, ts - 0.1, 0.3, ta - 0.3, 0.4);
        E.show(L.sk, E.clamp(kin) * (1 - lift), 0, (1 - E.clamp(kin)) * 16 - lift * 70, 1 + 0.06 * glow, 0);
        E.set(L.sk, "box-shadow", glow > 0 ? `0 0 0 ${(7 * glow).toFixed(1)}px rgba(143,134,190,0.25)` : "none");
        E.attr(L.clip, "opacity", (E.clamp(kin) * (1 - E.clamp(lift * 3))).toFixed(3));
      }
    });
    // in-sample check
    const kc = E.tw(t, M("r2.check") - 0.2, 0.6);
    E.reveal(st.chk, kc, 14);
    const hb = st.hBefore * E.tw(t, M("r2.check") + 0.15, 0.5), ha = st.hAfter * E.tw(t, M("r2.learns") - 0.1, 0.7, E.ease.outBack);
    E.attr(st.bBefore, "y", (150 - hb).toFixed(1)); E.attr(st.bBefore, "height", Math.max(0, hb).toFixed(1));
    E.attr(st.bAfter, "y", (150 - ha).toFixed(1)); E.attr(st.bAfter, "height", Math.max(0, ha).toFixed(1));
    const kt = E.tw(t, M("r2.learns") + 0.45, 0.5, E.ease.outBack);
    E.show(st.tick, E.clamp(kt), 0, 0, 0.6 + 0.4 * kt);
    // skill-free
    const kf = E.tw(t, tf - 0.2, 0.7, E.ease.outQuart);
    E.reveal(st.free, kf, 14);
  },
});
