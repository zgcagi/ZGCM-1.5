/* Scene 2 · Title card: official model badge, wordmark, paper title, team and seals. */
E.scene({
  id: "title",
  enter: "fade",
  build(root, info) {
    const C = E.C, st = {};
    st.mark = E.el("img", { cls: "abs", src: "../../shared/brand/zgcm-1.5-badge.png", alt: "ZGCM-1.5 model badge",
      style: { top: "262px", width: "174px", height: "174px", objectFit: "contain" } }, root);
    st.wm = K.wordmark(root, 612, 290, 128, true);
    st.wm.style.lineHeight = "128px";
    const sub = (st.sub = E.box(root, 160, 470, 1600, 150, "serif"));
    sub.style.cssText += `;text-align:center;font-size:56px;line-height:70px;color:${C.ink};letter-spacing:-0.01em`;
    sub.innerHTML = `<div>A Fully Open Study of the <em class="g" style="color:${C.blue}">Gains</em> and <em class="l" style="color:${C.amber}">Limits</em></div><div>of Benchmaxxing in Post-Training</div>`;
    st.sub1 = sub.children[0]; st.sub2 = sub.children[1];
    st.g = sub.querySelector(".g"); st.l = sub.querySelector(".l");
    [st.g, st.l].forEach((n) => (n.style.display = "inline-block"));
    st.rule = E.box(root, 760, 668, 400, 1.5, "");
    st.rule.style.background = C.line2;
    st.team = E.box(root, 160, 700, 1600, 40, "");
    st.team.style.cssText += `;text-align:center;font:600 28px/40px var(--zg-sans);color:${C.ink};letter-spacing:0.01em`;
    st.team.textContent = "ZGCM Team";
    // affiliations with seals
    st.aff = E.box(root, 0, 770, 1920, 96, "");
    const a1 = (st.a1 = E.box(st.aff, 300, 0, 560, 96, ""));
    st.mascot = K.kangaroo(a1, 0, -29, 147);
    K.seal(a1, "zgca", 125, 4, 88);
    E.box(a1, 233, 26, 460, 40, "", `<span style="font:500 26px/40px var(--zg-sans);color:${C.ink2}">Zhongguancun Academy</span>`);
    const a2 = (st.a2 = E.box(st.aff, 830, 0, 820, 96, ""));
    K.seal(a2, "zgcai", 0, 4, 88);
    E.box(a2, 108, 26, 720, 40, "", `<span style="font:500 26px/40px var(--zg-sans);color:${C.ink2}">Zhongguancun Institute of Artificial Intelligence</span>`);
    return st;
  },
  update(t, st, info) {
    const M = E.M, t0 = info.t0;
    if (!st.laid) {
      st.laid = true;
      const ww = st.wm.offsetWidth, gw = 174 + 36 + ww, gx = Math.round((1920 - gw) / 2);
      st.mark.style.left = gx + "px"; st.wm.style.left = gx + 210 + "px";
      const w1 = st.a1.lastChild.offsetLeft + st.a1.lastChild.firstChild.offsetWidth, w2 = 108 + st.a2.lastChild.firstChild.offsetWidth;
      const gap = 90, ax = Math.round((1920 - (w1 + gap + w2)) / 2);
      st.a1.style.left = ax + "px"; st.a2.style.left = ax + w1 + gap + "px";
    }
    E.reveal(st.mark, E.tw(t, t0 + 0.05, 0.75), 12);
    const tn = M("title1.name") - 0.2;
    const kw = E.tw(t, tn, 1.0, E.ease.outQuart);
    E.set(st.wm, "clip-path", `inset(-20px ${((1 - kw) * 100).toFixed(2)}% -20px 0)`);
    E.show(st.wm, kw > 0 ? 1 : 0, (1 - kw) * -30, 0);
    const ks1 = E.tw(t, tn + 0.75, 0.9, E.ease.outQuart), ks2 = E.tw(t, tn + 0.95, 0.9, E.ease.outQuart);
    E.reveal(st.sub1, ks1, 22, 5);
    E.reveal(st.sub2, ks2, 22, 5);
    const kg = E.tw(t, tn + 1.5, 0.8, E.ease.outQuart), kl = E.tw(t, tn + 1.75, 0.8, E.ease.outQuart);
    E.set(st.g, "transform", `translateY(${((1 - kg) * -6).toFixed(2)}px)`);
    E.set(st.l, "transform", `translateY(${((1 - kl) * 6).toFixed(2)}px)`);
    E.set(st.g, "color", E.mix(E.C.ink, E.C.blue, kg));
    E.set(st.l, "color", E.mix(E.C.ink, E.C.amber, kl));
    const kr = E.tw(t, tn + 1.9, 0.9, E.ease.outQuart);
    E.set(st.rule, "transform", `scaleX(${kr.toFixed(4)})`);
    const to = M("title1.open") - 0.45;
    E.reveal(st.team, E.tw(t, to, 0.7), 14);
    E.reveal(st.a1, E.tw(t, to + 0.25, 0.8), 16);
    E.reveal(st.a2, E.tw(t, to + 0.45, 0.8), 16);
    st.mascot.update(t, to + 0.30, M("title1.model") - 0.35, "nod");
  },
});
