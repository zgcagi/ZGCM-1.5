/* Scene 8 · Held-out: diverging change-vs-base bars; gains where capabilities align. */
E.scene({
  id: "heldout",
  build(root) {
    const C = E.C, D = window.DATA, st = {};
    const R = D.out_of_distribution.rows;
    const pick = [
      ["OfficeQA-Pro V2", "OfficeQA-Pro V2", ""],
      ["SWE-bench Pro (110-task subset)", "SWE-bench Pro", "110-task subset"],
      ["HLE w/ Tools (216-task subset)", "HLE w/ tools", "216-task subset"],
      ["ALE (Pass Rate)", "ALE", "pass rate"],
      ["BankerToolBench (Pass@1)", "BankerToolBench", "Pass@1"],
      ["TerminalWorld", "TerminalWorld", ""],
    ];
    const zx = 950, ppu = 40, RH = 86;
    st.zx = zx;
    const sv = (st.sv = E.layer(root));
    st.items = pick.map(([key, name, sub], i) => {
      const r = R.find((x) => x.benchmark === key);
      const y = 262 + i * RH + (i >= 4 ? 34 : 0);
      const neg = r.delta_vs_base < 0;
      const it = { r, y, neg, d: r.delta_vs_base };
      it.name = E.box(root, 96, y, 450, RH - 14, "");
      it.name.style.cssText += `;text-align:right;white-space:nowrap`;
      it.name.innerHTML = `<div style="font:600 26px/34px var(--zg-sans);color:${C.ink}">${name}</div>` +
        (sub ? `<div style="font:500 18px/24px var(--zg-sans);color:${C.muted}">${sub}</div>` : "");
      it.len = Math.abs(it.d) * ppu;
      it.rect = E.svg("rect", { y: y + 8, height: 44, rx: 6, fill: neg ? C.amber500 : C.blue }, sv);
      it.val = E.box(root, 0, y + 4, 160, 52, "big");
      it.val.style.cssText += `;font-size:40px;line-height:52px;color:${neg ? C.amber : C.blue};text-align:${neg ? "right" : "left"}`;
      it.val.textContent = E.fmt(it.d, 2, true);
      it.vx = neg ? zx - it.len - 172 : zx + it.len + 14;
      return it;
    });
    st.axis = E.svg("line", { x1: zx, y1: 244, x2: zx, y2: 262 + 6 * RH + 34 - 4, stroke: C.ink2, "stroke-width": 2 }, sv);
    st.axl = E.box(root, zx - 200, 210, 400, 28, "label", "Change vs Qwen3.8-27B");
    st.axl.style.textAlign = "center";
    // capability notes (right side)
    st.up = E.box(root, 1500, 262, 324, 300, "");
    st.up.innerHTML = `<div style="border-left:4px solid ${C.blue};padding-left:22px">` +
      `<div style="font:600 19px/26px var(--zg-sans);letter-spacing:.08em;text-transform:uppercase;color:${C.blue}">Aligned capabilities</div>` +
      `<div style="font:400 28px/38px var(--zg-serif);color:${C.ink};margin-top:10px">planning · documents<br>tools · error recovery</div></div>`;
    st.dn = E.box(root, 1500, 262 + 4 * RH + 34, 324, 200, "");
    st.dn.innerHTML = `<div style="border-left:4px solid ${C.amber500};padding-left:22px">` +
      `<div style="font:600 19px/26px var(--zg-sans);letter-spacing:.08em;text-transform:uppercase;color:${C.amber}">Different demands</div>` +
      `<div style="font:400 26px/34px var(--zg-serif);color:${C.ink};margin-top:10px">low-level terminal ops<br>strict end-to-end<br>finance deliverables</div></div>`;
    st.foot = E.box(root, 96, 852, 1300, 30, "");
    st.foot.innerHTML = `<span style="font:italic 400 23px/30px var(--zg-serif);color:${C.muted}">Held-out benchmarks · same task subsets and harness for both models</span>`;
    return st;
  },
  update(t, st) {
    const M = E.M;
    const ta = M("o1.axis") - 0.3;
    E.draw(st.axis, E.tw(t, ta, 0.8, E.ease.inOutCubic));
    E.reveal(st.axl, E.tw(t, ta, 0.6), 8);
    E.reveal(st.foot, E.tw(t, ta + 0.6, 0.6), 8);
    const starts = [M("o2.up") - 0.15, M("o2.up3") - 0.15, M("o2.up2") - 0.15, M("o2.up") + 0.35, M("o2.fin") - 0.15, M("o2.neg") - 0.15];
    st.items.forEach((it, i) => {
      E.reveal(it.name, E.tw(t, ta + 0.2 + i * 0.12, 0.6), 10);
      const k = E.tw(t, starts[i], 0.8, E.ease.outQuart);
      const w = it.len * k;
      E.attr(it.rect, "x", (it.neg ? st.zx - w : st.zx).toFixed(1));
      E.attr(it.rect, "width", Math.max(0, w).toFixed(1));
      E.attr(it.rect, "opacity", k > 0 ? 1 : 0);
      const kv = E.tw(t, starts[i] + 0.35, 0.45);
      E.set(it.val, "left", it.vx + "px");
      E.show(it.val, kv, (1 - kv) * (it.neg ? 10 : -10), 0);
      E.text(it.val, E.count(t, starts[i], 0.8, 0, it.d, 2, { sign: true }));
    });
    E.reveal(st.up, E.tw(t, M("o1.follow") - 0.1, 0.7), 14);
    E.reveal(st.dn, E.tw(t, M("o2.neg") + 0.3, 0.7), 14);
  },
});
