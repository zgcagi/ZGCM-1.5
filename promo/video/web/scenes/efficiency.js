/* Scene 11 · Efficiency: the SFT speedup waterfall (B0..B11) and measured W4A8 serving performance. */
E.scene({
  id: "efficiency",
  build(root) {
    const C = E.C, D = window.DATA, st = {};
    const S = D.sft_speedup, TS = D.training_setup;
    const one = D.mxfp4.serving.single_gpu, two = D.mxfp4.serving.two_gpus;
    const fmtT = (s) => s.replace(/(\d+)h(\d+)m/, "$1 h $2 min");
    /* left: readout + waterfall */
    st.lab = E.box(root, 96, 204, 900, 30, "label", `Joint SFT · ${TS.epochs} epochs · ${TS.gpus} GPUs`);
    st.ctr = E.box(root, 90, 236, 420, 130, "big");
    st.ctr.style.cssText += `;font-size:124px;line-height:130px;color:${C.blue}`;
    st.time = E.box(root, 470, 262, 540, 90, "");
    st.time.innerHTML = `<div style="font:500 22px/30px var(--zg-sans);color:${C.muted}">training time</div>` +
      `<div style="font:600 30px/40px var(--zg-sans);color:${C.ink2}"><span style="color:${C.muted};font-weight:500">${fmtT(S.baseline_time)}</span> → <span style="color:${C.blue}">${fmtT(S.projected_final.time)}</span></div>`;
    const y0 = 396, RH = 40, bx = 560, ppx = 106;
    const sv = E.layer(root);
    E.svg("line", { x1: bx, y1: y0 - 8, x2: bx, y2: y0 + 12 * RH, stroke: C.line2, "stroke-width": 2 }, sv);
    let prev = 0;
    st.rows = S.stages.map((s, i) => {
      const y = y0 + i * RH, R = { s, y, a: i === 0 ? 0 : prev, b: s.speedup };
      prev = s.speedup;
      R.id = E.box(root, 96, y, 60, RH - 6, "");
      R.id.style.cssText += `;font:700 19px/${RH - 6}px var(--zg-sans);color:${C.ink}`;
      R.id.textContent = s.id;
      R.name = E.box(root, 160, y, 390, RH - 6, "");
      R.name.style.cssText += `;font:500 19px/${RH - 6}px var(--zg-sans);color:${C.ink2};white-space:nowrap`;
      R.name.textContent = s.label;
      const col = i === 0 ? C.base : C.blue;
      R.rect = E.svg("rect", { y: y + 4, height: RH - 14, rx: 3, fill: col }, sv);
      if (i > 0) R.link = E.svg("line", { x1: bx + R.a * ppx, y1: y - RH + 4, x2: bx + R.a * ppx, y2: y + 4, stroke: C.base, "stroke-width": 1.5 }, sv);
      R.val = E.box(root, 0, y, 140, RH - 6, "");
      R.val.style.cssText += `;font:${i === S.stages.length - 1 ? 700 : 500} 19px/${RH - 6}px var(--zg-sans);color:${C.ink};white-space:nowrap`;
      R.val.textContent = s.speedup.toFixed(2) + "×";
      R.vx = bx + Math.max(R.b, 1) * ppx + 10;
      return R;
    });
    st.bx = bx; st.ppx = ppx;
    /* right: measured output throughput, followed by the single-GPU comparison */
    const gx = 1042;
    st.serving = E.box(root, gx, 204, 790, 710, "");
    E.box(st.serving, 0, 0, 780, 32, "label", "MXFP4 quantization-aware post-training");
    st.ratio = E.box(st.serving, -5, 32, 364, 130, "big serving-ratio", two.throughput_ratio.toFixed(2) + "×");
    E.box(st.serving, 320, 67, 475, 78, "serving-title", "Output throughput<br>on two GPUs");

    const chart = E.box(st.serving, 0, 186, 782, 258, "card serving-chart");
    E.box(chart, 25, 22, 730, 32, "label", "Output tokens per second");
    st.bars = [["One sharded BF16 replica", two.bf16_tok_s, C.base],
               ["Two W4A8 replicas", two.w4a8_tok_s, C.blue]].map(([label, value, color], i) => {
      const y = 70 + i * 72;
      E.box(chart, 25, y - 9, 436, 35, "serving-row", label);
      E.box(chart, 535, y - 10, 220, 35, "serving-value", value.toLocaleString("en-US"));
      const bar = E.box(chart, 26, y + 30, 728 * value / two.w4a8_tok_s, 13, "serving-bar");
      bar.style.background = color;
      return bar;
    });
    E.box(chart, 25, 215, 742, 30, "small",
      `${two.concurrent_requests} concurrent requests · ${two.input_tokens} input / ${two.output_tokens} output tokens`);

    st.single = E.box(st.serving, 0, 476, 782, 215, "card");
    E.box(st.single, 25, 21, 730, 30, "label", `One ${one.gpu_mem_gb} GB GPU · BF16 → W4A8`);
    E.box(st.single, 25, 65, 738, 38, "serving-row",
      `Weight memory <b>${one.bf16_footprint_gib} → ${one.w4a8_footprint_gib} GiB</b>`);
    E.box(st.single, 25, 115, 738, 38, "serving-row",
      `P95 time to first token <b>${one.bf16_p95_ttft_s} → ${one.w4a8_p95_ttft_s} s</b>`);
    E.box(st.single, 25, 169, 738, 31, "small",
      `Latency at ${one.concurrent_4k} concurrent requests · ${one.prompt_tokens_4k.toLocaleString("en-US")}-token prompts`);
    return st;
  },
  update(t, st) {
    const ta = E.M("e1.training") - 0.3;
    const servingAt = E.M("e1.serving") - 0.20;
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
    E.text(st.ctr, cur.toFixed(2) + "×");
    E.reveal(st.ctr, E.tw(t, ta, 0.5), 10);
    E.reveal(st.time, E.tw(t, ta + 0.55 + (st.rows.length - 1) * 0.2, 0.6), 10);
    E.reveal(st.serving, E.tw(t, servingAt, 0.65), 12);
    st.bars.forEach((bar, i) => {
      const k = E.tw(t, servingAt + 0.3 + i * 0.36, 0.8);
      E.set(bar, "transform", `scaleX(${k.toFixed(3)})`);
    });
    E.reveal(st.ratio, E.tw(t, E.M("e1.throughput") - 0.45, 0.55), 9);
    E.reveal(st.single, E.tw(t, servingAt + 1.2, 0.65), 10);
  },
});
