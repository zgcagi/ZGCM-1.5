/* Reusable components: brand mark, wordmark, seals, agent trace card. */
(function () {
  const E = window.E, C = E.C, B = window.BRAND;
  const K = (window.K = {});
  let uid = 0;

  /* ---------- brand mark (draw-on) ---------- */
  K.mark = (parent, x, y, size) => {
    const id = "zgmark" + uid++;
    const svg = E.svg("svg", { width: size, height: size, viewBox: "0 0 100 100", class: "svglayer" }, parent);
    svg.style.left = x + "px"; svg.style.top = y + "px";
    const defs = E.svg("defs", {}, svg);
    const g = E.svg("linearGradient", { id, gradientUnits: "userSpaceOnUse", x1: B.grad.x1, y1: B.grad.y1, x2: B.grad.x2, y2: B.grad.y2 }, defs);
    B.grad.stops.forEach((s) => E.svg("stop", { offset: s.o, "stop-color": s.c }, g));
    const loop = E.svg("path", { d: B.loop, fill: "none", stroke: `url(#${id})`, "stroke-width": B.stroke, "stroke-linecap": "round", "stroke-linejoin": "round" }, svg);
    const arrow = E.svg("path", { d: B.arrow, fill: B.head || C.blue, stroke: B.head || C.blue, "stroke-width": 2.5, "stroke-linejoin": "round" }, svg);
    arrow.style.transformBox = "fill-box"; arrow.style.transformOrigin = "50% 35%";
    return {
      svg,
      /** k: 0..1 overall draw progress */
      update(k) {
        E.draw(loop, E.ease.inOutCubic(E.clamp(k / 0.78)));
        const ka = E.ease.outBack(E.clamp((k - 0.62) / 0.38));
        E.attr(arrow, "opacity", E.clamp((k - 0.62) / 0.12));
        E.set(arrow, "transform", `scale(${Math.max(0.001, ka).toFixed(4)})`);
      },
    };
  };

  /* ---------- wordmark: ZGCM (700) + -1.5 (400, blue) [+ -27B] ---------- */
  K.wordmark = (parent, x, y, px, withSize = true) => {
    const n = E.box(parent, x, y, null, null, "wordmark");
    n.style.font = `700 ${px}px/1 var(--zg-sans)`;
    n.style.letterSpacing = "-0.025em";
    n.style.whiteSpace = "nowrap";
    n.innerHTML = `<span style="color:${C.ink}">ZGCM</span><span style="color:${C.blue};font-weight:400">-1.5</span>` +
      (withSize ? `<span style="color:${C.blue};font-weight:300;opacity:.85">-27B</span>` : "");
    return n;
  };

  /* ---------- seals ---------- */
  K.seal = (parent, which, x, y, size) => {
    const im = E.el("img", { src: B.seals[which], cls: "abs", alt: "" }, parent);
    Object.assign(im.style, { left: x + "px", top: y + "px", width: size + "px", height: size + "px", objectFit: "contain" });
    return im;
  };

  /* The mascot lands on a fixed baseline. The shadow stays on that baseline as the feet lift. */
  K.kangaroo = (parent, x, y, height) => {
    const width = height * 269 / 395;
    const el = E.box(parent, x, y, width, height, "kangaroo");
    const shadow = E.el("span", { cls: "kangaroo-shadow" }, el);
    const image = E.el("img", { src: "../../shared/brand/zhongguancun-kangaroo.png", alt: "Zhongguancun kangaroo mascot" }, el);
    return {
      el,
      update(t, entryTime, gestureTime, gesture) {
        const entry = E.prog(t, entryTime, 0.75);
        const hopIn = Math.sin(Math.PI * entry);
        const beat = E.prog(t, gestureTime, 0.8);
        const accent = Math.sin(Math.PI * beat) ** 2;
        const lift = 0.14 * hopIn + (gesture === "hop" ? 0.19 * accent : 0);
        const tilt = -7 * hopIn + (gesture === "nod" ? 8 * accent : 0);
        const landing = Math.sin(Math.PI * E.prog(t, entryTime + 0.75, 0.2));
        E.show(el, E.tw(t, entryTime, 0.22), -0.35 * height * (1 - E.ease.outCubic(entry)));
        E.set(image, "transform", `translateY(${(-height * lift).toFixed(2)}px) rotate(${tilt.toFixed(2)}deg) scale(${(1 + 0.045 * landing).toFixed(4)},${(1 - 0.045 * landing).toFixed(4)})`);
        E.set(shadow, "transform", `scaleX(${(1 - 1.9 * lift).toFixed(4)})`);
        E.set(shadow, "opacity", (1 - 2.8 * lift).toFixed(3));
      },
    };
  };

  /* ---------- agent trace card ----------
     spec.lines: [{t, kind:'call'|'think', tool, arg, rep}]   t = appear time (s)
     spec.fill(t) -> 0..1 context usage;  spec.full = text shown when the bar is full */
  K.trace = (parent, x, y, w, h, spec) => {
    const card = E.box(parent, x, y, w, h, "card trace");
    card.style.overflow = "hidden";
    const head = E.box(card, 30, 24, w - 60, 30, "label", spec.header || "Agent trace");
    const tally = E.box(card, 250, 24, w - 280, 30, "");
    tally.style.textAlign = "right"; tally.style.lineHeight = "26px"; tally.style.whiteSpace = "nowrap"; tally.style.overflow = "hidden";
    const view = E.box(card, 24, 70, w - 48, h - 70 - 112, "");
    view.style.overflow = "hidden";
    const list = E.box(view, 0, 0, w - 48, null, "");
    const LH = spec.lineH || 46;
    const rows = spec.lines.map((L, i) => {
      const r = E.box(list, 0, i * LH, w - 48, LH - 6, "");
      r.style.borderRadius = "10px";
      r.style.font = "500 21px/40px var(--zg-mono)";
      r.style.whiteSpace = "nowrap"; r.style.overflow = "hidden";
      if (L.kind === "think") {
        r.innerHTML = `<span style="color:${C.lav};font-style:italic;font-family:var(--zg-serif);font-size:23px;padding-left:12px">reasoning</span>`;
        const bar = E.box(r, 140, 14, 10, 12, "");
        bar.style.borderRadius = "6px"; bar.style.background = C.lav300;
        L._bar = bar;
      } else {
        r.innerHTML = `<span style="color:${C.muted};display:inline-block;width:52px;text-align:right;margin-right:16px">${String(i + 1).padStart(2, "0")}</span>` +
          `<span style="color:${C.navy};font-weight:700">${L.tool}</span><span style="color:${C.ink2}">(${L.arg})</span>`;
        if (L.rep) {
          const tag = E.box(r, w - 48 - 150, 6, 136, 28, "");
          tag.style.cssText += `;border-radius:999px;background:${C.amber100};color:${C.amber};font:600 16px/28px var(--zg-sans);text-align:center;letter-spacing:.03em`;
          tag.textContent = "repeat";
          L._tag = tag;
        }
      }
      return r;
    });
    // context window bar
    const foot = E.box(card, 30, h - 100, w - 60, 80, "");
    const fl = E.box(foot, 0, 0, 400, 28, "label", "Context window");
    const fr = E.box(foot, w - 60 - 520, 0, 520, 28, "");
    fr.style.textAlign = "right"; fr.style.font = "600 20px/28px var(--zg-sans)";
    const track = E.box(foot, 0, 40, w - 60, 22, "");
    track.style.borderRadius = "11px"; track.style.background = "#E4EAF1";
    const fill = E.box(track, 0, 0, w - 60, 22, "");
    fill.style.borderRadius = "11px";
    fill.style.background = `linear-gradient(90deg, ${C.blue} 0px, ${C.blue} ${0.6 * (w - 60)}px, ${C.amber500} ${0.88 * (w - 60)}px, ${C.amber500} ${w - 60}px)`;
    fill.style.backgroundSize = `${w - 60}px 22px`; fill.style.backgroundRepeat = "no-repeat";
    const TW = w - 60;
    const cap = spec.visible || Math.floor((h - 70 - 112) / LH);

    return {
      card,
      update(t) {
        let shown = 0, calls = 0, scroll = 0;
        spec.lines.forEach((L, i) => {
          const k = E.tw(t, L.t, 0.35, E.ease.outCubic);
          if (t >= L.t) shown = i + 1;
          if (t >= L.t && L.kind !== "think") calls++;
          if (i >= cap) scroll += LH * E.tw(t, L.t - 0.05, 0.32, E.ease.inOutCubic);
          E.show(rows[i], k, (1 - k) * 24, 0);
          const hot = L.rep ? E.tw(t, L.t + 0.15, 0.4) : 0;
          E.set(rows[i], "background", hot > 0 ? `rgba(247,234,223,${(0.85 * hot).toFixed(3)})` : "transparent");
          if (L._tag) E.set(L._tag, "opacity", hot.toFixed(3));
          if (L._bar) {
            const kb = E.tw(t, L.t + 0.1, L.grow || 1.6, E.ease.outCubic);
            E.set(L._bar, "width", (10 + kb * (w - 48 - 170)).toFixed(1) + "px");
          }
        });
        E.set(list, "transform", `translateY(${(-scroll).toFixed(2)}px)`);
        // tally: one dot per tool call (a visual count, no digits)
        while (tally.childNodes.length < calls) {
          const d = E.el("span", {}, tally);
          d.style.cssText = "display:inline-block;width:9px;height:9px;border-radius:50%;margin-left:5px;vertical-align:middle";
        }
        while (tally.childNodes.length > calls) tally.removeChild(tally.lastChild);
        [...tally.childNodes].forEach((d, i) => E.set(d, "background", i >= (spec.hotCalls || 12) ? C.amber500 : C.base));
        const f = E.clamp(spec.fill(t));
        const hotf = E.clamp((f - 0.72) / 0.22);
        E.set(fill, "width", (Math.max(0, f) * TW).toFixed(1) + "px");
        const full = f >= 0.999 ? E.tw(t, spec.fullAt || 0, 0.5) : 0;
        E.text(fr, spec.full || "Full before delivery");
        E.set(fr, "color", C.amber);
        E.set(fr, "opacity", full.toFixed(3));
        E.set(fl, "color", E.mix(C.muted, C.amber, hotf));
      },
    };
  };
})();
