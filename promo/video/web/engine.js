/* ZGCM-1.5 intro video: deterministic frame engine.
   Every visual property is a pure function of the global time t (seconds).
   window.seek(t) renders frame t. Scenes register with E.scene({...}). */
(function () {
  const E = (window.E = {});
  E.W = 1920; E.H = 1080;
  const TL = window.TL;

  /* ---------- math + easing ---------- */
  E.clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
  E.lerp = (a, b, k) => a + (b - a) * k;
  E.prog = (t, t0, dur) => (dur <= 0 ? (t >= t0 ? 1 : 0) : E.clamp((t - t0) / dur));
  E.ease = {
    lin: (x) => x,
    outCubic: (x) => 1 - Math.pow(1 - x, 3),
    outQuart: (x) => 1 - Math.pow(1 - x, 4),
    outQuint: (x) => 1 - Math.pow(1 - x, 5),
    outExpo: (x) => (x >= 1 ? 1 : 1 - Math.pow(2, -10 * x)),
    inCubic: (x) => x * x * x,
    inOutCubic: (x) => (x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2),
    inOutSine: (x) => -(Math.cos(Math.PI * x) - 1) / 2,
    outBack: (x) => { const c1 = 1.45, c3 = c1 + 1; return 1 + c3 * Math.pow(x - 1, 3) + c1 * Math.pow(x - 1, 2); },
  };
  /** eased progress of a tween starting at t0 lasting dur */
  E.tw = (t, t0, dur, ease) => (ease || E.ease.outCubic)(E.prog(t, t0, dur));
  /** in-then-out envelope: rises over [a, a+fi], falls over [b, b+fo] */
  E.env = (t, a, fi, b, fo) => Math.min(E.tw(t, a, fi), 1 - E.tw(t, b, fo, E.ease.inOutSine));

  /* ---------- timeline marks ---------- */
  E.M = (name) => {
    const v = TL.marks[name];
    if (v === undefined) throw new Error("unknown mark " + name);
    return v;
  };
  E.sceneInfo = (id) => TL.scenes.find((s) => s.id === id);

  /* ---------- number formatting ---------- */
  E.fmt = (v, dec = 2, sign = false) => {
    const s = Math.abs(v).toFixed(dec);
    if (v < 0 && Number(s) !== 0) return "−" + s;
    return (sign ? "+" : "") + s;
  };
  /** count-up text: shows the exact final string once the tween completes */
  E.count = (t, t0, dur, a, b, dec, opts = {}) => {
    const k = E.tw(t, t0, dur, opts.ease || E.ease.outQuart);
    if (k >= 1) return opts.final || E.fmt(b, dec, opts.sign);
    return E.fmt(E.lerp(a, b, k), dec, opts.sign);
  };

  /* ---------- DOM helpers ---------- */
  const SVGNS = "http://www.w3.org/2000/svg";
  E.el = (tag, attrs = {}, parent = null, html = null) => {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "style") Object.assign(n.style, v);
      else if (k === "cls") n.className = v;
      else n.setAttribute(k, v);
    }
    if (html !== null) n.innerHTML = html;
    if (parent) parent.appendChild(n);
    return n;
  };
  E.svg = (tag, attrs = {}, parent = null) => {
    const n = document.createElementNS(SVGNS, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (parent) parent.appendChild(n);
    return n;
  };
  /** absolutely positioned div */
  E.box = (parent, x, y, w, h, cls = "", html = null) => {
    const st = { left: x + "px", top: y + "px" };
    if (w != null) st.width = w + "px";
    if (h != null) st.height = h + "px";
    return E.el("div", { cls: "abs " + cls, style: st }, parent, html);
  };
  /** full-stage svg layer */
  E.layer = (parent) => E.svg("svg", { width: E.W, height: E.H, viewBox: `0 0 ${E.W} ${E.H}`, class: "svglayer" }, parent);

  /* cached style writes (cheap + keeps frames pure) */
  E.set = (n, prop, val) => {
    const c = n.__c || (n.__c = {});
    if (c[prop] !== val) { c[prop] = val; n.style[prop] = val; }
  };
  E.attr = (n, name, val) => {
    const c = n.__a || (n.__a = {});
    val = String(val);
    if (c[name] !== val) { c[name] = val; n.setAttribute(name, val); }
  };
  E.text = (n, s) => { if (n.__t !== s) { n.__t = s; n.textContent = s; } };
  E.html = (n, s) => { if (n.__h !== s) { n.__h = s; n.innerHTML = s; } };
  /** opacity + translate (+ optional scale / blur) in one call */
  E.show = (n, o, dx = 0, dy = 0, sc = 1, blur = 0) => {
    E.set(n, "opacity", o <= 0.001 ? "0" : o >= 0.999 ? "1" : o.toFixed(3));
    E.set(n, "visibility", o <= 0.001 ? "hidden" : "visible");
    const tr = (dx || dy ? `translate(${dx.toFixed(2)}px,${dy.toFixed(2)}px)` : "") + (sc !== 1 ? ` scale(${sc.toFixed(4)})` : "");
    E.set(n, "transform", tr || "none");
    E.set(n, "filter", blur > 0.05 ? `blur(${blur.toFixed(2)}px)` : "none");
  };
  /** standard reveal: fade + rise, driven by progress k in [0,1] */
  E.reveal = (n, k, rise = 18, blur = 0) => E.show(n, k, 0, (1 - k) * rise, 1, (1 - k) * blur);

  /** stroke draw-on for an SVG path/line; length computed once */
  E.draw = (p, k) => {
    if (p.__len === undefined) {
      p.__len = p.getTotalLength();
      p.setAttribute("stroke-dasharray", `${p.__len} ${p.__len}`);
    }
    E.attr(p, "stroke-dashoffset", (p.__len * (1 - E.clamp(k))).toFixed(2));
    E.attr(p, "opacity", k <= 0 ? 0 : 1);
  };

  /* ---------- color helpers ---------- */
  E.C = {
    ink: "#1E2A3C", ink2: "#3D4A63", muted: "#6A7489", line: "#DCE3EC", line2: "#C3CEDC",
    navy: "#244E78", navy2: "#3C547E", blue: "#2B5C9E", blue300: "#B6D4E6", blue200: "#D8E4EA", blue100: "#EAF1F6",
    lav: "#6F6A9E", lav500: "#8F86BE", lav300: "#CDC7DA", lav100: "#EEEBF4",
    amber: "#A65B24", amber500: "#C9803F", amber300: "#E9C39F", amber100: "#F7EADF",
    base: "#9AA6B8", other: "#C4CCD8", paper: "#F6F8FB", white: "#FFFFFF",
  };
  E.mix = (c1, c2, k) => {
    const a = parseInt(c1.slice(1), 16), b = parseInt(c2.slice(1), 16);
    const r = Math.round(E.lerp(a >> 16, b >> 16, k)), g = Math.round(E.lerp((a >> 8) & 255, (b >> 8) & 255, k));
    const bl = Math.round(E.lerp(a & 255, b & 255, k));
    return "#" + ((1 << 24) | (r << 16) | (g << 8) | bl).toString(16).slice(1);
  };

  /* ---------- deterministic PRNG ---------- */
  E.rng = (seed) => () => {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
    let x = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    x = (x + Math.imul(x ^ (x >>> 7), 61 | x)) ^ x;
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
  };

  /* ---------- scenes ---------- */
  E.scenes = [];
  E.scene = (def) => E.scenes.push(def);
})();
