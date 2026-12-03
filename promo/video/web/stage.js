/* Stage: background, scene containers, title chrome, captions, transitions, seek(t). */
(function () {
  const E = window.E, TL = window.TL, C = E.C;
  const stage = document.getElementById("stage");
  const XF = TL.xfade;

  /* ---------- night sky: paint the dust and stars once; only a few stars twinkle ---------- */
  const bg = E.el("div", { id: "bg", "aria-hidden": "true" }, stage);
  const sky = E.el("canvas", { width: E.W, height: E.H }, bg).getContext("2d");
  const random = E.rng(1547);
  const bandY = (x) => 1.12 - 1.05 * x + 0.065 * Math.sin(7 * x);

  // Smooth, seeded density variations give the diagonal band irregular edges and dark lanes.
  const lattice = Array.from({ length: 64 * 64 }, random);
  function noise(x, y) {
    const ix = Math.floor(x), iy = Math.floor(y);
    const at = (a, b) => lattice[(a & 63) + (b & 63) * 64];
    const smooth = (u) => u * u * (3 - 2 * u);
    const u = smooth(x - ix), v = smooth(y - iy);
    return E.lerp(E.lerp(at(ix, iy), at(ix + 1, iy), u), E.lerp(at(ix, iy + 1), at(ix + 1, iy + 1), u), v);
  }
  const dust = E.el("canvas", { width: 480, height: 270 });
  const dustCtx = dust.getContext("2d");
  const cloud = dustCtx.createImageData(dust.width, dust.height);
  for (let y = 0; y < dust.height; y++) {
    for (let x = 0; x < dust.width; x++) {
      const u = x / dust.width, v = y / dust.height;
      const broad = noise(u * 8, v * 5), fine = noise(u * 28 + 13, v * 16);
      const offset = v - bandY(u) + 0.20 * (broad - 0.5);
      const band = Math.exp(-28 * offset * offset);
      const dustLane = 1 - 0.76 * Math.exp(-340 * (offset - 0.07 * fine) ** 2);
      const density = band * dustLane * (0.23 + 0.51 * broad + 0.26 * fine);
      const i = 4 * (y * dust.width + x);
      cloud.data[i] = 64 + 26 * u;
      cloud.data[i + 1] = 78 - 12 * u;
      cloud.data[i + 2] = 129;
      cloud.data[i + 3] = 155 * density;
    }
  }
  dustCtx.putImageData(cloud, 0, 0);
  sky.drawImage(dust, 0, 0, E.W, E.H);
  const starColors = ["#e4edff", "#adcafa", "#d4c5f8", "#ffe2ad"];
  for (let i = 0; i < 840; i++) {
    const x = random();
    const y = i < 360 ? random() : bandY(x) + (random() + random() + random() - 1.5) * 0.29;
    const radius = 0.55 + 1.5 * random() ** 3;
    sky.globalAlpha = 0.32 + 0.59 * random();
    sky.fillStyle = starColors[Math.floor(random() * starColors.length)];
    sky.beginPath();
    sky.arc(x * E.W, y * E.H, radius, 0, 2 * Math.PI);
    sky.fill();
  }
  const glints = [[106, 316, 14], [318, 813, 12], [514, 147, 8], [939, 885, 8],
    [1278, 274, 10], [1508, 81, 16], [1748, 584, 9], [1832, 343, 12]].map(([x, y, size], i) => {
    const star = E.box(bg, x, y, size, size * 1.4, "sky-glint");
    star.style.color = starColors[i % starColors.length];
    return star;
  });
  const titleTiming = E.sceneInfo("title"), endTiming = E.sceneInfo("end");
  function drawBg(t) {
    const titleLight = E.env(t, titleTiming.t0 - XF, XF, titleTiming.t1 - XF, XF);
    const light = Math.max(1 - E.tw(t, 0.3, 0.5), titleLight, E.tw(t, endTiming.t0 - XF, XF));
    E.set(bg, "opacity", (0.47 + 0.53 * light).toFixed(3));
    glints.forEach((star, i) => E.set(star, "opacity", (0.52 + 0.24 * Math.sin(t * (0.62 + i * 0.07) + i * 2)).toFixed(3)));
  }

  /* ---------- scene containers ---------- */
  const order = TL.scenes.map((s) => s.id);
  const defs = {};
  E.scenes.forEach((d) => (defs[d.id] = d));
  const scenes = TL.scenes.map((info, i) => {
    const def = defs[info.id];
    if (!def) throw new Error("no scene module for " + info.id);
    const wrap = E.el("div", { cls: "scene", "data-id": info.id }, stage);
    const st = def.build(wrap, info) || {};
    return { info, def, wrap, st, i };
  });

  /* ---------- title chrome ---------- */
  const chrome = E.el("div", { id: "chrome" }, stage);
  const rule = E.el("div", { cls: "rule" }, chrome);
  const parseTitle = (s) => s.replace(/\*(.+?)\*/g, '<em>$1</em>');
  scenes.forEach((S) => {
    if (!S.info.title) return;
    const row = E.el("div", { cls: "titlerow" + (S.info.tone === "limit" ? " limit" : "") }, chrome);
    const k = E.el("span", { cls: "kicker" }, row, `${S.info.kicker}<span class="sep">·</span>`);
    const ti = E.el("span", { cls: "title" }, row, parseTitle(S.info.title));
    S.title = { row, k, ti, em: ti.querySelector("em") };
  });

  /* ---------- captions (two slots for crossfades) ---------- */
  const capLayer = E.el("div", { id: "caps" }, stage);
  const slots = [E.el("div", { cls: "cap" }, capLayer), E.el("div", { cls: "cap" }, capLayer)];
  const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;");
  function capHTML(c) {
    const spans = [];
    for (let h of c.hl) {
      const amber = h.startsWith("!");
      if (amber) h = h.slice(1);
      const i = c.text.indexOf(h);
      if (i >= 0 && !spans.some((s) => i < s[1] && i + h.length > s[0])) spans.push([i, i + h.length, amber]);
    }
    spans.sort((a, b) => a[0] - b[0]);
    let out = "", p = 0;
    for (const [a, b, am] of spans) {
      out += esc(c.text.slice(p, a)) + `<span class="hl${am ? " amber" : ""}">${esc(c.text.slice(a, b))}</span>`;
      p = b;
    }
    return out + esc(c.text.slice(p));
  }
  const FI = 0.22, FO = 0.16;
  const chunks = TL.chunks.map((c, i) => ({ ...c, a: c.t0 - 0.08, html: capHTML(c), slot: i % 2 }));
  chunks.forEach((c, i) => {
    const nx = chunks[i + 1];
    c.b = nx ? Math.min(c.t1 + 0.5, nx.a - FO - 0.01) : c.t1 + 0.9;
    c.b = Math.max(c.b, c.a + 0.3);
  });
  function drawCaps(t) {
    if (window.HIDE_CAPS) { slots.forEach((n) => E.show(n, 0)); return; }
    for (let s = 0; s < 2; s++) {
      const n = slots[s];
      const c = chunks.find((c) => c.slot === s && !c.nocap && t >= c.a - 0.01 && t <= c.b + FO + 0.01);
      if (!c) { E.show(n, 0); continue; }
      E.html(n, c.html);
      const kin = E.tw(t, c.a, FI, E.ease.outCubic), kout = E.tw(t, c.b, FO, E.ease.inOutSine);
      E.show(n, Math.min(kin, 1 - kout), 0, (1 - kin) * 8 - kout * 4);
    }
  }

  /* ---------- transitions ---------- */
  function sceneK(S, t) {
    const { t0, t1 } = S.info, first = S.i === 0, last = S.i === scenes.length - 1;
    const kin = first ? 1 : E.tw(t, t0 - XF * 0.25, XF, E.ease.outCubic);
    const kout = last ? 0 : E.tw(t, t1 - XF * 0.62, XF * 0.72, E.ease.inOutSine);
    const vis = (first || t >= t0 - XF * 0.25) && (last || t <= t1 + XF * 0.12);
    return { kin, kout, vis };
  }
  const titled = (S) => !!(S && S.info.title);

  function drawTitle(S, t, kin, kout) {
    const T = S.title, info = S.info;
    const prevTitled = titled(scenes[S.i - 1]);
    const a = info.t0 + (prevTitled ? 0.0 : 0.25);
    const kk = E.tw(t, a + 0.02, 0.6), kt = E.tw(t, a + 0.08, 0.75, E.ease.outQuart);
    const accT = info.accent_mark ? E.M(info.accent_mark) : a + 0.85;
    const ke = E.tw(t, accT, 0.9, E.ease.outQuart);
    E.show(T.row, 1 - kout, 0, -kout * 10);
    E.show(T.k, kk, (1 - kk) * -14, 0);
    E.set(T.ti, "opacity", kt.toFixed(3));
    E.set(T.ti, "transform", `translateY(${((1 - kt) * 14).toFixed(2)}px)`);
    if (T.em) {
      E.set(T.em, "opacity", ke.toFixed(3));
      E.set(T.em, "filter", ke < 0.99 ? `blur(${((1 - ke) * 6).toFixed(2)}px)` : "none");
      E.set(T.em, "display", "inline-block");
      E.set(T.em, "transform", `translateX(${((1 - ke) * 18).toFixed(2)}px)`);
    }
  }

  function drawRule(t) {
    // find the scene that owns t (by window)
    let cur = scenes.find((S) => t >= S.info.t0 && t < S.info.t1) || scenes[scenes.length - 1];
    let k = 0, origin = "left";
    if (titled(cur)) {
      const prev = scenes[cur.i - 1], next = scenes[cur.i + 1];
      k = titled(prev) ? 1 : E.tw(t, cur.info.t0 + 0.1, 1.0, E.ease.outQuart);
      if (next && !titled(next)) k = Math.min(k, 1 - E.tw(t, cur.info.t1 - 0.45, 0.45, E.ease.inOutSine));
    } else {
      const prev = scenes[cur.i - 1];
      if (titled(prev)) k = 1 - E.tw(t, cur.info.t0 - 0.45, 0.45, E.ease.inOutSine);
    }
    E.set(rule, "transform-origin", origin);
    E.set(rule, "transform", `scaleX(${k.toFixed(4)})`);
    E.set(rule, "opacity", k > 0 ? "1" : "0");
  }

  /* ---------- seek ---------- */
  const titleCard = scenes.find(s => s.info.id === "title");
  window.seek = function (t) {
    const coverOpacity = titleCard ? 1 - E.tw(t, 0.30, 0.22, E.ease.inOutSine) : 0;
    const hookOpacity = titleCard ? E.tw(t, 0.52, 0.30, E.ease.inOutSine) : 1;
    drawBg(t);
    for (const S of scenes) {
      if (S === titleCard && coverOpacity > 0) {
        E.set(S.wrap, "display", "block");
        E.show(S.wrap, coverOpacity);
        S.def.update(S.info.t1 - 0.5, S.st, S.info);
        continue;
      }
      const { kin, kout, vis } = sceneK(S, t);
      if (!vis) {
        E.set(S.wrap, "display", "none");
        if (S.title) E.set(S.title.row, "display", "none");
        continue;
      }
      E.set(S.wrap, "display", "block");
      const mode = S.def.enter || "push", outMode = S.def.exit || (scenes[S.i + 1] && scenes[S.i + 1].def.enter) || "push";
      let dx = 0, sc = 1, blur = 0;
      if (kin < 1) {
        if (mode === "push") dx += (1 - kin) * 90;
        if (mode === "zoom") sc *= 1 + (1 - kin) * 0.035;
        if (mode === "fade") blur = (1 - kin) * 4;
      }
      if (kout > 0) {
        if (outMode === "push") dx -= kout * 70;
        if (outMode === "zoom") sc *= 1 - kout * 0.03;
        if (outMode === "fade") blur = Math.max(blur, kout * 4);
      }
      const opacity = Math.min(kin, 1 - kout) * (S.i === 0 ? hookOpacity : 1);
      E.show(S.wrap, opacity, dx, 0, sc, blur);
      if (S.title) {
        E.set(S.title.row, "display", "flex");
        drawTitle(S, t, kin, kout);
      }
      S.def.update(t, S.st, S.info);
    }
    drawRule(t);
    drawCaps(t);
    return true;
  };

  /* ---------- dev scrubber (only with ?dev in the URL; capture never uses it) ---------- */
  if (/[?&]dev\b/.test(location.search)) {
    const bar = E.el("div", { style: { position: "fixed", left: "0", right: "0", top: "1080px", padding: "10px 16px", background: "#1E2A3C", color: "#fff", font: "14px var(--zg-sans)", display: "flex", gap: "12px", alignItems: "center" } }, document.body);
    const btn = E.el("button", {}, bar, "play");
    const rng = E.el("input", { type: "range", min: "0", max: String(TL.duration), step: "0.0333", value: "0", style: { flex: "1" } }, bar);
    const lab = E.el("span", { style: { width: "220px" } }, bar);
    let playing = false, t0 = 0, w0 = 0;
    const show = (t) => { rng.value = t; window.seek(t); const sc = TL.scenes.find((s) => t >= s.t0 && t < s.t1); lab.textContent = `${t.toFixed(2)} s · ${sc ? sc.id : ""}`; };
    rng.oninput = () => { playing = false; btn.textContent = "play"; show(+rng.value); };
    btn.onclick = () => { playing = !playing; btn.textContent = playing ? "pause" : "play"; t0 = +rng.value; w0 = performance.now(); if (playing) requestAnimationFrame(tick); };
    const tick = () => { if (!playing) return; const t = Math.min(TL.duration, t0 + (performance.now() - w0) / 1000); show(t); if (t < TL.duration) requestAnimationFrame(tick); };
    window.addEventListener("keydown", (e) => { if (e.key === " ") { e.preventDefault(); btn.onclick(); } });
  }

  /* ---------- readiness: fonts (all subsets) + images decoded ---------- */
  window.READY = (async () => {
    const faces = [...document.fonts];
    await Promise.all(faces.map((f) => f.load().catch(() => null)));
    await document.fonts.ready;
    await Promise.all([...document.images].map((im) => (im.complete ? im.decode().catch(() => null) : new Promise((r) => { im.onload = () => im.decode().then(r, r); im.onerror = r; }))));
    window.seek(0);
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    return { duration: TL.duration, fps: TL.fps, faces: faces.length, images: document.images.length };
  })();
})();
