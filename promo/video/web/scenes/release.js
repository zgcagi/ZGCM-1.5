/* Scene 12 · Open release: four artifacts + links with QR codes. */
E.scene({
  id: "release",
  build(root) {
    const C = E.C, D = window.DATA, st = {};
    const icon = (k) => {
      const s = `fill="none" stroke="${C.blue}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"`;
      return {
        w: `<svg width="64" height="64" viewBox="0 0 64 64"><path d="M32 6 54 18v28L32 58 10 46V18z" ${s}/><path d="M10 18l22 12 22-12M32 30v28" ${s}/></svg>`,
        d: `<svg width="64" height="64" viewBox="0 0 64 64"><ellipse cx="32" cy="14" rx="20" ry="7" ${s}/><path d="M12 14v36c0 4 9 7 20 7s20-3 20-7V14M12 26c0 4 9 7 20 7s20-3 20-7M12 38c0 4 9 7 20 7s20-3 20-7" ${s}/></svg>`,
        e: `<svg width="64" height="64" viewBox="0 0 64 64"><rect x="7" y="11" width="50" height="42" rx="6" ${s}/><path d="M7 21h50M17 33l7 6-7 6M30 45h14" ${s}/></svg>`,
        i: `<svg width="64" height="64" viewBox="0 0 64 64"><path d="M23 18 9 32l14 14M41 18l14 14-14 14M36 12l-8 40" ${s}/></svg>`,
      }[k];
    };
    const cards = [
      ["w", "Model weights", D.meta.short],
      ["d", "Training data", "verified trajectories"],
      ["e", "Environments", "executable tasks"],
      ["i", "FP8 training code", `${Math.round(D.training_setup.max_seq_len / 1000)}K context · Megatron-LM`],
    ];
    const cw = (1728 - 3 * 32) / 4;
    st.cards = cards.map(([k, a, b], i) => {
      const n = E.box(root, 96 + i * (cw + 32), 226, cw, 230, "card");
      n.innerHTML = `<div style="position:absolute;left:34px;top:32px">${icon(k)}</div>` +
        `<div style="position:absolute;left:34px;top:118px;font:600 31px/38px var(--zg-sans);color:${C.ink}">${a}</div>` +
        `<div style="position:absolute;left:34px;top:162px;font:500 21px/30px var(--zg-sans);color:${C.muted}">${b}</div>`;
      return n;
    });
    const L = D.meta.links;
    const links = [["code", "Code", "GitHub · fp8-training/"], ["model", "Model", "Hugging Face · weights"],
      ["data", "Data", "Hugging Face · trajectories"], ["paper", "Technical report", "GitHub · PDF"]].filter(([key]) => L[key]);
    const column = 1728 / links.length;
    st.links = links.map(([key, label, detail], i) => {
      const n = E.box(root, 96 + i * column, 512, column, 390, "");
      n.style.textAlign = "center";
      const im = E.el("img", { src: window.BRAND.releaseQrs[key], alt: label + " QR code" }, n);
      Object.assign(im.style, { width: "246px", height: "246px", display: "block", margin: "0 auto", background: "#fff", borderRadius: "10px" });
      E.el("div", {}, n, `<span style="font:600 28px/36px var(--zg-sans);color:${C.ink}">${label}</span>`).style.marginTop = "18px";
      E.el("div", {}, n, `<span style="font:500 21px/28px var(--zg-sans);color:${C.navy}">${detail}</span>`);
      return n;
    });
    return st;
  },
  update(t, st) {
    const M = E.M;
    const tc = [M("c1.w"), M("c1.d"), M("c1.e"), M("c1.i")];
    st.cards.forEach((n, i) => {
      const k = E.tw(t, tc[i] - 0.2, 0.6, E.ease.outQuart);
      E.show(n, k, 0, (1 - k) * 30, 0.96 + 0.04 * k);
    });
    const to = M("c1.open") - 0.35;
    st.links.forEach((n, i) => E.reveal(n, E.tw(t, to + i * 0.15, 0.7, E.ease.outQuart), 20));
  },
});
