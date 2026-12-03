/* Closing illustration: the team's two models, then ZGCM-1.5's three RSI rounds. */
(function () {
  function buildPortraits(root) {
    const pair = E.box(root, 735, 621, 451, 279, "ascent-portraits");
    const first = E.box(pair, 0, 0, 238, 279, "ascent-portrait first-model");
    E.el("img", { src: "assets/zgcm-1-kangaroo.png", alt: "ZGCM-1 mascot with a paw under its chin" }, first);
    E.el("div", { cls: "ascent-caption" }, first, "ZGCM<span>-1</span><small>7B · Pretraining</small>");

    const arrow = E.box(pair, 204, 228, 39, 2, "ascent-version-arrow");
    const current = E.box(pair, 213, 0, 238, 279, "ascent-portrait");
    const mascot = K.kangaroo(current, 50, -4, 204);
    E.el("div", { cls: "ascent-caption" }, current, "ZGCM<span>-1.5</span><small>27B · Post-training</small>");

    const currentAt = E.M("z2.name");
    return function drawPortraits(t, t0) {
      // The opening close-up pulls back to the foot of the constellation.
      const closeUp = 1 - E.tw(t, E.M("z2.post") - 0.28, 1.25, E.ease.inOutSine);
      E.show(pair, 1, 247 * closeUp, -410 * closeUp, 1 + 0.8 * closeUp);
      const entrance = E.tw(t, t0 + 0.08, 0.7);
      const makeRoom = E.tw(t, currentAt - 0.55, 0.95, E.ease.inOutSine);
      E.show(first, entrance, 106 * (1 - makeRoom), 10 * (1 - entrance));
      E.show(arrow, E.tw(t, currentAt - 0.21, 0.55));
      E.show(current, E.tw(t, currentAt - 0.10, 0.50));
      mascot.update(t, currentAt - 0.12, E.M("z2.post") - 0.62, "nod");
    };
  }

  function buildAscent(root) {
    const C = E.C;
    const origin = { x: 1160, y: 791 };
    const angle = -54, cos = Math.cos(angle * Math.PI / 180), sin = Math.sin(angle * Math.PI / 180);
    const toStage = (x, y) => ({ x: origin.x + x * cos - y * sin, y: origin.y + x * sin + y * cos });
    const roundLength = 212;
    const roundIndices = [0, 1, 2];
    const launchAt = E.M("z3.start"), limitAt = E.M("z3.limit");
    const roundStep = (limitAt - launchAt) / roundIndices.length;
    const roundDuration = roundStep * 0.93;
    const lastStop = roundIndices.length * roundLength;
    const map = E.layer(root);
    const defs = E.svg("defs", {}, map);
    const grad = E.svg("linearGradient", { id: "ascent-ink", gradientUnits: "userSpaceOnUse", x1: 0, x2: lastStop, y1: 0, y2: 0 }, defs);
    [[0, C.blue], [0.54, C.lav], [1, "#ffda91"]].forEach(([offset, color]) => E.svg("stop", { offset, "stop-color": color }, grad));
    const track = E.svg("g", { transform: `translate(${origin.x} ${origin.y}) rotate(${angle})` }, map);
    const rounds = roundIndices.map((index) => {
      // Each sweep crosses its own outbound path and leaves on the tangent of the next round.
      const x = roundLength * index;
      const d = `M ${x} 0 c 31 0 69 4 111 -16 c 58 -27 54 -76 22 -78 c -44 -4 -64 58 -23 79 c 24 12 70 15 102 15`;
      E.svg("path", { d, fill: "none", stroke: C.lav, opacity: 0.36, "stroke-width": 2, "stroke-dasharray": "3 8", "stroke-linecap": "round" }, track);
      const line = E.svg("path", { d, fill: "none", stroke: "url(#ascent-ink)", "stroke-width": 4.5, "stroke-linecap": "round" }, track);
      const stop = E.svg("circle", { cx: x + roundLength, cy: 0, r: 6, fill: C.paper, stroke: C.lav, "stroke-width": 2 }, track);
      const center = toStage(x + 163, 0);
      const label = E.box(root, center.x + 32, center.y + 5, 190, 36, "ascent-round", `RSI · 0${index + 1}`);
      return { line, stop, label, start: launchAt + index * roundStep };
    });
    E.svg("circle", { cx: 0, cy: 0, r: 8, fill: C.paper, stroke: C.blue, "stroke-width": 3 }, track);

    // Leave clear space at both ends of the unresolved stretch, outside the two emblems.
    const goalDistance = lastStop + 170;
    const dashStart = lastStop + 42, dashEnd = goalDistance - 70;
    const gap = E.svg("line", { x1: dashStart, x2: dashEnd, y1: 0, y2: 0, stroke: C.amber,
      "stroke-width": 3.2, "stroke-dasharray": "8 8", "stroke-linecap": "round" }, track);
    const questionAt = toStage((dashStart + dashEnd) / 2, 27);
    const question = E.box(root, questionAt.x - 18, questionAt.y - 22, 36, 44, "ascent-question", "?");
    const settledAt = rounds[rounds.length - 1].start + roundDuration;
    const goal = toStage(goalDistance, 0);
    const star = E.box(root, goal.x - 130, goal.y - 130, 260, 260, "astra-star");
    const halo = E.el("span", { cls: "astra-halo" }, star);
    E.el("span", { cls: "astra-ring" }, star);
    const rays = E.svg("svg", { width: 172, height: 172, viewBox: "-86 -86 172 172", fill: "#ffe7ac" }, star);
    [0, 90, 180, 270].forEach((a) => E.svg("path", { d: "M0 -86 L2 -70 L0 -64 L-2 -70 Z", transform: `rotate(${a})` }, rays));
    E.el("img", { src: "assets/openai-blossom-white.svg", alt: "OpenAI" }, star);
    const astra = E.box(root, goal.x + 91, goal.y - 44, 199, 110, "astra-name", "GPT <i>Astra</i>");

    const traveler = E.box(root, origin.x - 33, origin.y - 33, 66, 66, "ascent-model");
    K.mark(traveler, 5, 5, 52).update(1);

    return function drawAscent(t) {
      const revealAt = launchAt - 0.18;
      E.show(root, E.tw(t, revealAt, 0.60));
      E.reveal(astra, E.tw(t, revealAt, 0.95), 9);
      E.show(star, E.tw(t, revealAt, 0.7));
      let point = { x: 0, y: 0 };
      rounds.forEach(({ line, label, stop, start }) => {
        const progress = E.tw(t, start, roundDuration, E.ease.inOutSine);
        E.draw(line, progress);
        if (progress > 0) point = line.getPointAtLength(progress * line.__len);
        E.attr(stop, "fill", progress === 1 ? C.lav : C.paper);
        E.set(label, "opacity", (0.46 + 0.54 * progress).toFixed(3));
      });
      const position = toStage(point.x, point.y);
      E.show(traveler, E.tw(t, launchAt - 0.40, 0.40), position.x - origin.x, position.y - origin.y);
      E.attr(gap, "opacity", E.tw(t, settledAt, 0.32).toFixed(3));
      E.reveal(question, E.tw(t, limitAt, 0.36), 4);
      E.set(halo, "opacity", (0.54 + 0.26 * E.tw(t, settledAt - 0.8, 1.4) + 0.06 * Math.sin((t - launchAt) * 2)).toFixed(3));
    };
  }

  E.scene({
    id: "end",
    enter: "fade",
    build(root) {
      const st = {}, D = window.DATA;
      st.ascent = buildAscent(E.box(root, 0, 0, E.W, E.H, "ascent-map"));
      st.portraits = buildPortraits(root);
      st.verse = E.box(root, 140, 131, 850, 249, "end-verse");
      st.verse.innerHTML = '<div lang="la">Per <em>Aspera</em><br><span>Ad <em>Astra</em><i class="verse-star"></i><i class="verse-star"></i></span></div>';
      st.translation = E.box(root, 148, 388, 800, 80, "end-translation");
      st.translation.lang = "zh-Hans";
      st.translation.innerHTML = '循此<em>苦旅</em>，以达<em>繁星</em>';
      st.tag = E.box(root, 144, 514, 850, 84, "end-tag");
      st.tag.innerHTML = 'The <em class="blue">gains</em>, and the <em class="amber">limits</em>, of benchmaxxing.';
      st.lessons = E.box(root, 147, 604, 835, 205, "end-lessons");
      st.lessons.innerHTML = '<div class="label">Three lessons</div><ol><li>Skills belong at rollout time</li><li>Transfer follows capabilities</li><li>Higher scores can cost user experience</li></ol>';
      st.credits = E.box(root, 144, 925, 1632, 100, "end-credits");
      K.seal(st.credits, "zgca", 0, 22, 56);
      K.seal(st.credits, "zgcai", 69, 22, 56);
      E.el("div", { cls: "end-team" }, st.credits, `<strong>${D.meta.team}</strong><br>${D.meta.affiliations.join(" · ")}`);
      const links = E.el("div", { cls: "end-links" }, st.credits);
      [D.meta.links.code, D.meta.links.model].forEach((url) => E.el("div", {}, links).textContent = url.replace("https://", ""));
      return st;
    },
    update(t, st, info) {
      const elapsed = t - info.t0;
      st.portraits(t, info.t0);
      st.ascent(t);
      E.reveal(st.verse, E.tw(elapsed, 0.06, 0.8), 16);
      E.reveal(st.translation, E.tw(elapsed, 0.42, 0.8), 12);
      E.reveal(st.tag, E.tw(t, E.M("z3.gains") - 0.55, 0.7), 10);
      E.reveal(st.lessons, E.tw(t, E.M("z3.limit") - 0.6, 0.65), 10);
      E.reveal(st.credits, E.tw(t, E.M("z3.limit"), 0.7), 7);
    },
  });
})();
