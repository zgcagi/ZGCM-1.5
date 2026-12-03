/* Scene 13 · End card: mark + wordmark, tagline, three lessons, team and seals. */
E.scene({
  id: "end",
  enter: "fade",
  build(root) {
    const C = E.C, D = window.DATA, st = {};
    st.mark = K.mark(root, 0, 196, 150);
    st.wm = K.wordmark(root, 0, 212, 112, true);
    st.wm.style.lineHeight = "112px";
    st.mascot = K.kangaroo(root, 0, 155, 181);
    st.tag = E.box(root, 160, 372, 1600, 80, "serif");
    st.tag.style.cssText += `;text-align:center;font-size:60px;line-height:76px;color:${C.ink};letter-spacing:-0.01em`;
    st.tag.innerHTML = `The <em style="color:${C.blue}">gains</em>, and the <em style="color:${C.amber}">limits</em>, of benchmaxxing.`;
    const lessons = [
      ["1", "Skills belong at rollout time", C.blue],
      ["2", "Transfer follows capabilities", C.blue],
      ["3", "Higher scores can cost user experience", C.amber],
    ];
    st.lk = E.box(root, 160, 500, 1600, 28, "label", "Three lessons");
    st.lk.style.textAlign = "center";
    st.lessons = lessons.map(([n, s, c], i) => {
      const b = E.box(root, 136 + i * 560, 546, 528, 110, "");
      b.style.cssText += `;border-top:2px solid ${c};padding-top:16px;text-align:center`;
      b.innerHTML = `<span class="big" style="font-size:40px;color:${c};margin-right:14px;vertical-align:-3px">${n}</span>` +
        `<span style="font:600 25px/34px var(--zg-sans);color:${C.ink}">${s}</span>`;
      return b;
    });
    st.team = E.box(root, 0, 720, 1920, 90, "");
    st.team.innerHTML = `<div style="display:flex;align-items:center;justify-content:center;gap:22px">` +
      `<img src="${window.BRAND.seals.zgca}" style="width:72px;height:72px" alt="">` +
      `<img src="${window.BRAND.seals.zgcai}" style="width:72px;height:72px" alt="">` +
      `<div style="text-align:left;margin-left:8px"><div style="font:600 24px/32px var(--zg-sans);color:${C.ink}">ZGCM Team</div>` +
      `<div style="font:500 21px/30px var(--zg-sans);color:${C.ink2}">${D.meta.affiliations.join(" · ")}</div></div></div>`;
    st.url = E.box(root, 0, 838, 1920, 34, "");
    st.url.style.cssText += `;text-align:center;font:500 21px/34px var(--zg-mono);color:${C.blue}`;
    st.url.textContent = [D.meta.links.code, D.meta.links.model].map((u) => u.replace("https://", "")).join("   ·   ");
    return st;
  },
  update(t, st, info) {
    const M = E.M, t0 = info.t0;
    if (!st.laid) {
      st.laid = true;
      const logoWidth = 150 + 30 + st.wm.offsetWidth, mascotGap = 38;
      const gx = Math.round((1920 - logoWidth - mascotGap - st.mascot.el.offsetWidth) / 2);
      st.mark.svg.style.left = gx + "px"; st.wm.style.left = gx + 180 + "px";
      st.mascot.el.style.left = gx + logoWidth + mascotGap + "px";
    }
    st.mark.update(E.prog(t, t0 + 0.05, 1.4));
    const kw = E.tw(t, t0 + 0.55, 0.9, E.ease.outQuart);
    st.mascot.update(t, t0 + 0.80, M("z1.bm") + 0.65, "nod");
    E.set(st.wm, "clip-path", `inset(-20px ${((1 - kw) * 100).toFixed(2)}% -20px 0)`);
    E.show(st.wm, kw > 0 ? 1 : 0, (1 - kw) * -24, 0);
    E.reveal(st.tag, E.tw(t, M("z1.gains") - 0.6, 0.9, E.ease.outQuart), 18, 5);
    const tl = M("z1.limits") + 0.25;
    E.reveal(st.lk, E.tw(t, tl, 0.6), 8);
    st.lessons.forEach((b, i) => E.reveal(b, E.tw(t, tl + 0.15 + i * 0.22, 0.7, E.ease.outQuart), 16));
    E.reveal(st.team, E.tw(t, M("z1.bm") + 0.55, 0.8), 12);
    E.reveal(st.url, E.tw(t, M("z1.bm") + 0.85, 0.8), 8);
  },
});
