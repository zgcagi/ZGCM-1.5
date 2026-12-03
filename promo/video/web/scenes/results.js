/* Scene 6 · Results: 16 gain bars (all positive), 16/16 counter, then the paper's three headline examples. */
E.scene({
  id: "results",
  build(root) {
    const C = E.C, D = window.DATA, st = {};
    const rows = D.in_distribution.rows;
    st.n = rows.length;
    const y0 = 236, RH = 40, nx = 470, bx = 492, ppu = 22;
    const maxPct = Math.max(...rows.filter((r) => r.unit === "%").map((r) => r.delta_vs_base));
    E.box(root, 96, 192, 820, 28, "label", "Change vs Qwen3.8-27B · points").style.color = C.muted;
    st.hdr = root.lastChild;
    const bandLayer = E.el("div", { cls: "abs", style: { inset: "0" } }, root);
    const sv = (st.sv = E.layer(root));
    E.svg("line", { x1: bx, y1: y0 - 6, x2: bx, y2: y0 + st.n * RH - 6, stroke: C.line2, "stroke-width": 2 }, sv);
    st.rows = rows.map((r, i) => {
      const y = y0 + i * RH;
      const R = { r, y };
      R.band = E.box(bandLayer, 96, y - 4, 860, RH - 4, "");
      R.band.style.borderRadius = "8px"; R.band.style.background = C.blue100;
      R.name = E.box(root, 96, y, nx - 96, RH - 8, "");
      R.name.style.cssText += `;text-align:right;font:500 20px/${RH - 8}px var(--zg-sans);color:${C.ink2};white-space:nowrap`;
      R.name.textContent = r.benchmark;
      const elo = r.unit === "Elo";
      R.len = elo ? maxPct * ppu : Math.max(3, r.delta_vs_base * ppu);
      R.rect = E.svg("rect", { x: bx, y: y + 6, height: RH - 20, rx: 5, fill: elo ? C.blue300 : C.blue }, sv);
      if (elo) { // scale break: a different unit
        R.brk = E.svg("path", { d: `M ${bx + R.len * 0.62} ${y + 2} l -9 ${RH - 12} M ${bx + R.len * 0.62 + 9} ${y + 2} l -9 ${RH - 12}`, stroke: C.paper, "stroke-width": 4 }, sv);
      }
      R.val = E.box(root, bx + R.len + 12, y, 200, RH - 8, "");
      R.val.style.cssText += `;font:600 20px/${RH - 8}px var(--zg-sans);color:${C.blue};white-space:nowrap`;
      R.val.textContent = "+" + (elo ? `${r.delta_vs_base} Elo` : E.fmt(r.delta_vs_base, 2));
      return R;
    });
    /* counter */
    st.ctr = E.box(root, 1030, 300, 790, 460, "");
    st.ctr.innerHTML = `<div style="display:flex;align-items:baseline;justify-content:center;gap:18px">` +
      `<span class="big" id="rc" style="font-size:300px;color:${C.blue}">0</span>` +
      `<span class="big" style="font-size:120px;color:${C.muted}">/ ${st.n}</span></div>` +
      `<div style="text-align:center;font:500 30px/40px var(--zg-sans);color:${C.ink2};margin-top:10px">targeted settings improve<br>over the Qwen3.8-27B base</div>`;
    st.rc = st.ctr.querySelector("#rc");
    st.mascot = K.kangaroo(st.ctr, 335, 434, 174);
    /* tiles: the paper's three headline examples, named in the narration */
    const pick = ["DeepSWE v1.1", "Terminal-Bench 2.1", "GDPval-AA v2"];
    st.tiles = pick.map((name, i) => {
      const r = rows.find((x) => x.benchmark === name), elo = r.unit === "Elo";
      const T = { r, i, elo, row: st.rows[rows.indexOf(r)] };
      T.el = E.box(root, 1030, 236 + i * 212, 794, 192, "card");
      T.el.innerHTML = `<div style="position:absolute;left:34px;top:30px;font:600 28px/36px var(--zg-sans);color:${C.ink}">${name.replace(" v1.1", "")}</div>` +
        `<div style="position:absolute;left:34px;top:72px;font:500 20px/28px var(--zg-sans);color:${C.muted}">${elo ? "Elo" : "score, %"}</div>` +
        `<div class="chip" style="position:absolute;left:34px;top:118px;background:${C.blue100};color:${C.blue};font-size:22px">+${elo ? r.delta_vs_base + " Elo" : E.fmt(r.delta_vs_base, 2)}</div>`;
      T.from = E.box(T.el, 300, 66, 170, 70, "big");
      T.from.style.cssText += `;text-align:right;font-size:52px;color:${C.base}`;
      T.from.textContent = elo ? String(r.scores.qwen) : E.fmt(r.scores.qwen, 2);
      T.arrow = E.box(T.el, 482, 72, 50, 50, "");
      T.arrow.innerHTML = `<svg width="50" height="50" viewBox="0 0 50 50"><path d="M6 25h34M30 14l11 11-11 11" fill="none" stroke="${C.blue}" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
      T.to = E.box(T.el, 540, 36, 230, 120, "big");
      T.to.style.cssText += `;text-align:right;font-size:${elo ? 100 : 96}px;color:${C.blue}`;
      return T;
    });
    return st;
  },
  update(t, st) {
    const M = E.M, C = E.C;
    const tb = M("g1.bars") - 0.35, ta = M("g1.all");
    E.reveal(st.hdr, E.tw(t, M("g1.start") - 0.3, 0.6), 8);
    let done = 0;
    st.rows.forEach((R, i) => {
      const s = tb + i * 0.11;
      const kn = E.tw(t, M("g1.start") - 0.3 + i * 0.035, 0.5);
      E.reveal(R.name, kn, 0);
      const k = E.tw(t, s, 0.75, E.ease.outQuart);
      E.attr(R.rect, "width", (R.len * k).toFixed(1));
      E.attr(R.rect, "opacity", k > 0 ? 1 : 0);
      if (R.brk) E.attr(R.brk, "opacity", E.tw(t, s + 0.5, 0.2).toFixed(3));
      E.show(R.val, E.tw(t, s + 0.35, 0.4), (1 - E.tw(t, s + 0.35, 0.4)) * -8, 0);
      if (t >= s + 0.6) done++;
      E.set(R.band, "opacity", "0");
    });
    // counter (g1) then tiles (g2)
    const kc = E.tw(t, tb - 0.1, 0.6), kout = E.tw(t, M("g2.start") - 0.3, 0.5, E.ease.inOutSine);
    E.show(st.ctr, kc * (1 - kout), 0, (1 - kc) * 20 - kout * 30, 1 + 0.04 * E.env(t, ta - 0.05, 0.25, ta + 0.4, 0.5));
    E.text(st.rc, String(done));
    st.mascot.update(t, tb + 0.50, ta, "hop");
    const tt = [M("g2.t1"), M("g2.t2"), M("g2.t3")];
    st.tiles.forEach((T, i) => {
      const s = tt[i] - 0.45;
      const k = E.tw(t, s, 0.6, E.ease.outQuart);
      E.show(T.el, k, (1 - k) * 60, 0);
      const r = T.r;
      E.text(T.to, T.elo ? E.count(t, s + 0.15, 0.75, r.scores.qwen, r.scores.zgcm, 0, { final: String(r.scores.zgcm) }) : E.count(t, s + 0.15, 0.75, r.scores.qwen, r.scores.zgcm, 2));
      const hb = E.env(t, s, 0.4, s + 99, 0.1);
      E.set(T.row.band, "opacity", (0.95 * hb).toFixed(3));
      E.set(T.row.name, "color", hb > 0.5 ? C.blue : C.ink2);
      E.set(T.row.name, "font-weight", hb > 0.5 ? "600" : "500");
    });
  },
});
