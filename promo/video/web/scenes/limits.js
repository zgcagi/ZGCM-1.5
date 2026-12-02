/* Scene 10 · Limits: 2.6x tool calls on FrontierFinance; a long trace fills the context before delivery. */
E.scene({
  id: "limits",
  build(root) {
    const C = E.C, D = window.DATA, st = {};
    const F = D.frontierfinance_skill_distillation;
    const b = F.tool_calls_per_task_before, a = F.tool_calls_per_task_after;
    const r0 = F.rows.find((r) => r.model === "Qwen3.8-27B (base)" && !r.skill_at_eval).r_all;
    const r1 = F.rows.find((r) => r.model === "Skill-assisted distillation").r_all;
    st.v = { b, a, r0, r1, ratio: a / b };
    /* left: tool calls per task (centered first, slides aside when the trace appears) */
    const LP = (st.left = E.el("div", { cls: "abs", style: { inset: "0" } }, root));
    st.head = E.box(LP, 110, 214, 800, 80, "");
    st.head.innerHTML = `<div style="font:600 30px/38px var(--zg-sans);color:${C.ink}">FrontierFinance</div>` +
      `<div style="font:500 21px/30px var(--zg-sans);color:${C.muted}">tool calls per task, before and after skill-assisted SFT</div>`;
    const x0 = 110, W = 600, ppu = W / a;
    st.bars = [
      { v: b, y: 420, lab: "Qwen3.8-27B base", fill: C.base, num: C.ink2 },
      { v: a, y: 560, lab: "After skill-assisted SFT", fill: C.amber500, num: C.amber },
    ].map((B) => {
      B.lab_ = E.box(LP, x0, B.y - 40, 600, 32, "");
      B.lab_.style.cssText += `;font:600 22px/32px var(--zg-sans);color:${C.ink2}`;
      B.lab_.textContent = B.lab;
      B.bar = E.box(LP, x0, B.y, 10, 56, "");
      B.bar.style.borderRadius = "8px"; B.bar.style.background = B.fill;
      B.len = B.v * ppu;
      B.num = E.box(LP, x0 + B.len + 18, B.y - 8, 220, 70, "big");
      B.num.style.cssText += `;font-size:58px;line-height:70px;color:${B.num}`;
      return B;
    });
    st.ratio = E.box(LP, 110, 668, 800, 140, "");
    st.ratio.innerHTML = `<span class="big" style="font-size:132px;color:${C.amber}">${st.v.ratio.toFixed(1)}×</span>` +
      `<span style="font:500 26px/34px var(--zg-sans);color:${C.ink2};margin-left:22px;display:inline-block;vertical-align:28px">as many tool calls<br>per task</span>`;
    st.score = E.box(LP, 110, 820, 800, 34, "");
    st.score.innerHTML = `<span style="font:500 22px/34px var(--zg-sans);color:${C.muted}">while R<sub style="font-size:15px">all</sub> rises ${E.fmt(r0, 2)} → <b style="color:${C.blue}">${E.fmt(r1, 2)}</b></span>`;
    /* right: a held-out long-horizon trace */
    const M = E.M;
    const t0 = M("l2.trace") - 0.1, tr = M("l2.repeat"), tf = M("l2.fill"), td = M("l2.deliver");
    const L = [];
    let t = t0 + 0.2;
    const push = (o, dt) => { L.push({ t, ...o }); t += dt; };
    push({ tool: "open_file", arg: '"filing_2024.pdf"' }, 0.45);
    push({ tool: "extract_table", arg: '"p. 41"' }, 0.45);
    push({ kind: "think", grow: 0.9 }, 0.7);
    push({ tool: "run_python", arg: '"reconcile.py"' }, 0.4);
    t = Math.max(t, tr - 0.2);
    push({ kind: "think", grow: 0.8 }, 0.5);
    push({ tool: "extract_table", arg: '"p. 41"', rep: 1 }, 0.32);
    push({ tool: "run_python", arg: '"reconcile.py"', rep: 1 }, 0.32);
    push({ kind: "think", grow: 0.6 }, 0.38);
    push({ tool: "open_file", arg: '"filing_2024.pdf"', rep: 1 }, 0.3);
    push({ tool: "extract_table", arg: '"p. 41"', rep: 1 }, 0.3);
    push({ kind: "think", grow: 0.5 }, 0.3);
    push({ tool: "run_python", arg: '"reconcile.py"', rep: 1 }, 0.3);
    const fill = (x) => {
      if (x < t0) return 0;
      if (x < tf) return E.lerp(0.1, 0.9, E.ease.inOutSine(E.prog(x, t0, tf - t0)));
      return E.lerp(0.9, 1, E.tw(x, tf, 0.6, E.ease.outCubic));
    };
    st.trace = K.trace(root, 1000, 214, 824, 650, { header: "Long-horizon task · illustrative", lines: L, fill, fullAt: td - 0.25, hotCalls: 4, lineH: 46 });
    return st;
  },
  update(t, st) {
    const M = E.M;
    const tc = M("l1.cost"), tx = M("l1.x"), tff = M("l1.ff");
    E.reveal(st.head, E.tw(t, M("l1.start") - 0.3, 0.7), 12);
    const km = E.tw(t, M("l2.trace") - 0.75, 0.9, E.ease.inOutCubic);
    E.show(st.left, 1, E.lerp(440, 0, km), 0);
    const starts = [tc - 0.1, tx - 0.55];
    st.bars.forEach((B, i) => {
      E.reveal(B.lab_, E.tw(t, starts[i] - 0.2, 0.5), 8);
      const k = E.tw(t, starts[i], i ? 1.3 : 0.9, E.ease.outQuart);
      E.set(B.bar, "width", Math.max(0, B.len * k).toFixed(1) + "px");
      E.set(B.bar, "opacity", k > 0 ? "1" : "0");
      E.set(B.num, "left", (110 + B.len * k + 18).toFixed(1) + "px");
      E.reveal(B.num, E.tw(t, starts[i] + 0.1, 0.4), 0);
      E.text(B.num, E.count(t, starts[i], i ? 1.3 : 0.9, 0, B.v, 2));
    });
    const kr = E.tw(t, tx + 0.25, 0.7, E.ease.outBack);
    E.show(st.ratio, E.clamp(kr), 0, (1 - E.clamp(kr)) * 16, 0.92 + 0.08 * kr);
    E.reveal(st.score, E.tw(t, tff - 0.3, 0.7), 10);
    const kt = E.tw(t, M("l2.trace") - 0.45, 0.8);
    E.show(st.trace.card, kt, (1 - kt) * 90, 0);
    st.trace.update(t);
  },
});
