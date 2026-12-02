/* ZGCM-1.5 project page: hand-drawn SVG chart kit.
   Every chart reads window.ZGCM_DATA and re-renders at its container width,
   so text stays legible from 390 px phones to wide desktops. */
(function () {
  'use strict';

  var NS = 'http://www.w3.org/2000/svg';
  var MINUS = '−';
  var DASH = '—';

  /* Palette mirrors tokens.css, dark edition (semantic: ZGCM blue, base grey, declines amber,
     skills lavender). `white` is the card surface: point rings and knockouts cut into the panel. */
  var C = {
    ink: '#EDF1F8', ink2: '#B7C2D4', muted: '#8995AC', line: '#232D44', lineStrong: '#34415E', grid: '#1D263B',
    blue: '#6AA0F0', blue300: '#33557F', blue200: '#22385A', blue100: '#18284A', navy: '#8FB8F5', navy2: '#4C5E82',
    lav: '#B9AEF2', lav500: '#9A8FE0', lav300: '#433E74', lav100: '#211F42',
    amber: '#F0A469', amber500: '#D7884A', amber300: '#6E4A2E', amber100: '#3A2416',
    base: '#7F8BA3', other: '#46536E', white: '#121A2C', night: '#0D1530', paper: '#0A101E',
    teal: '#4CC3C9', violet: '#9C7CF4', rose: '#E77FAE', peach: '#F2BD8E', gold: '#D9B86A', green: '#6CC596'
  };

  /* ---------------- formatting ---------------- */
  function round(v, dp) { var m = Math.pow(10, dp); return Math.round(v * m) / m; }
  function fmt(v, dp) {
    if (dp === undefined) dp = 2;
    if (v === null || v === undefined || isNaN(v)) return DASH;
    var r = round(v, dp);
    return (r < 0 ? MINUS : '') + Math.abs(r).toFixed(dp);
  }
  function fmtS(v, dp) {
    if (dp === undefined) dp = 2;
    if (v === null || v === undefined || isNaN(v)) return DASH;
    var r = round(v, dp);
    if (r === 0) return Math.abs(r).toFixed(dp);
    return (r > 0 ? '+' : MINUS) + Math.abs(r).toFixed(dp);
  }
  function fmtTime(s) {
    return String(s).replace(/(\d+)h(\d+)m/g, function (_, h, m) { return h + '\u00a0h\u00a0' + m + '\u00a0min'; });
  }

  /* ---------------- DOM helpers ---------------- */
  function el(tag, attrs, parent) {
    var e = document.createElementNS(NS, tag);
    if (attrs) {
      for (var k in attrs) {
        var v = attrs[k];
        if (v !== null && v !== undefined && v !== false) e.setAttribute(k, v);
      }
    }
    if (parent) parent.appendChild(e);
    return e;
  }
  function txt(parent, x, y, str, cls, attrs) {
    var a = { x: x, y: y };
    if (cls) a['class'] = cls;
    if (attrs) for (var k in attrs) a[k] = attrs[k];
    var t = el('text', a, parent);
    t.textContent = str;
    return t;
  }
  function root(container, w, h, label) {
    var svg = el('svg', { viewBox: '0 0 ' + w + ' ' + h, width: w, height: h, focusable: 'false' }, container);
    if (label) svg.setAttribute('aria-label', label);
    return svg;
  }

  var measureCtx = null;
  function textW(str, size, weight, family) {
    if (!measureCtx) measureCtx = document.createElement('canvas').getContext('2d');
    measureCtx.font = (weight || 500) + ' ' + (size || 13.5) + 'px ' + (family || 'Inter') + ', system-ui, sans-serif';
    return measureCtx.measureText(str).width;
  }

  /* horizontal bar path with a rounded data end and a square baseline end */
  function hbar(x0, x1, y, h, r) {
    if (r === undefined) r = 4;
    var len = Math.abs(x1 - x0);
    if (len < 0.5) return 'M' + x0 + ',' + y + 'h0.5v' + h + 'h-0.5Z';
    r = Math.min(r, len, h / 2);
    if (x1 >= x0) {
      return 'M' + x0 + ',' + y + 'H' + (x1 - r) + 'A' + r + ',' + r + ' 0 0 1 ' + x1 + ',' + (y + r) +
        'V' + (y + h - r) + 'A' + r + ',' + r + ' 0 0 1 ' + (x1 - r) + ',' + (y + h) + 'H' + x0 + 'Z';
    }
    return 'M' + x0 + ',' + y + 'H' + (x1 + r) + 'A' + r + ',' + r + ' 0 0 0 ' + x1 + ',' + (y + r) +
      'V' + (y + h - r) + 'A' + r + ',' + r + ' 0 0 0 ' + (x1 + r) + ',' + (y + h) + 'H' + x0 + 'Z';
  }
  function zeroTick(parent, x, cy, half) {
    el('line', { x1: x, x2: x, y1: cy - half, y2: cy + half, 'class': 'ax-zero' }, parent);
  }
  function linScale(d0, d1, r0, r1) {
    return function (v) { return r0 + (v - d0) / (d1 - d0) * (r1 - r0); };
  }
  function spread(items, gap, lo, hi) {
    /* items: [{y}] → nudges y apart by at least `gap`, keeping inside [lo, hi] */
    items.sort(function (a, b) { return a.y - b.y; });
    for (var i = 1; i < items.length; i++) {
      if (items[i].y - items[i - 1].y < gap) items[i].y = items[i - 1].y + gap;
    }
    var over = items.length ? items[items.length - 1].y - hi : 0;
    if (over > 0) {
      for (var j = items.length - 1; j >= 0; j--) {
        items[j].y -= over;
        if (j > 0 && items[j].y - items[j - 1].y >= gap) break;
        over = j > 0 ? items[j - 1].y - (items[j].y - gap) : 0;
        if (over <= 0) break;
      }
    }
    if (items.length && items[0].y < lo) {
      var d = lo - items[0].y;
      items.forEach(function (it) { it.y += d; });
    }
    return items;
  }

  /* ---------------- tooltip ---------------- */
  var Tip = {
    node: null,
    anchor: null,
    get: function () { return this.node || (this.node = document.getElementById('tooltip')); },
    show: function (content, anchor, evt) {
      var n = this.get();
      if (!n) return;
      n.textContent = '';
      if (content.title) {
        var t = document.createElement('div');
        t.className = 'tt__title';
        t.textContent = content.title;
        n.appendChild(t);
      }
      (content.rows || []).forEach(function (r) {
        var row = document.createElement('div');
        row.className = 'tt__row';
        var k = document.createElement('span');
        k.className = 'tt__key';
        if (r.color) {
          var i = document.createElement('i');
          i.style.background = r.color;
          k.appendChild(i);
        }
        k.appendChild(document.createTextNode(r.key));
        var v = document.createElement('span');
        v.className = 'tt__val';
        v.textContent = r.val;
        row.appendChild(k);
        row.appendChild(v);
        n.appendChild(row);
      });
      if (content.note) {
        var nt = document.createElement('div');
        nt.className = 'tt__note';
        nt.textContent = content.note;
        n.appendChild(nt);
      }
      n.hidden = false;
      n.classList.add('is-on');
      this.anchor = anchor;
      this.place(anchor, evt);
    },
    place: function (anchor, evt) {
      var n = this.get();
      if (!n || n.hidden) return;
      var pad = 10, w = n.offsetWidth, h = n.offsetHeight, x, y;
      var usePointer = evt && evt.clientX !== undefined && evt.type && evt.type.indexOf('pointer') === 0 && evt.pointerType !== 'touch';
      if (usePointer) {
        x = evt.clientX + 16;
        y = evt.clientY - h - 14;
        if (x + w > window.innerWidth - pad) x = evt.clientX - w - 16;
        if (y < pad) y = evt.clientY + 20;
      } else {
        var r = anchor.getBoundingClientRect();
        x = r.left + r.width / 2 - w / 2;
        y = r.top - h - 10;
        if (y < pad) y = r.bottom + 10;
      }
      x = Math.max(pad, Math.min(x, window.innerWidth - w - pad));
      n.style.left = Math.round(x) + 'px';
      n.style.top = Math.round(y) + 'px';
    },
    hide: function () {
      var n = this.get();
      if (!n) return;
      n.classList.remove('is-on');
      n.hidden = true;
      this.anchor = null;
    },
    /* keep the tooltip on its mark while the page scrolls (focus can scroll a chart into view) */
    follow: function () {
      var a = this.anchor;
      if (!a) return;
      if (!document.contains(a)) { this.hide(); return; }
      if (a !== document.activeElement) {
        var r = a.getBoundingClientRect();
        if (r.bottom < 0 || r.top > window.innerHeight) { this.hide(); return; }
      }
      this.place(a);
    }
  };
  window.addEventListener('scroll', function () { Tip.follow(); }, { passive: true });

  function bindTip(node, getContent) {
    node.addEventListener('pointerenter', function (e) { Tip.show(getContent(), node, e); });
    node.addEventListener('pointermove', function (e) { if (e.pointerType !== 'touch') Tip.place(node, e); });
    node.addEventListener('pointerleave', function (e) { if (e.pointerType !== 'touch') Tip.hide(); });
    node.addEventListener('focus', function (e) { Tip.show(getContent(), node, e); });
    node.addEventListener('blur', function () { Tip.hide(); });
  }

  /* one tab stop per chart; arrow keys move between marks */
  function roving(container, items) {
    items.forEach(function (it, i) { it.setAttribute('tabindex', i === 0 ? '0' : '-1'); });
    container.addEventListener('keydown', function (e) {
      var idx = items.indexOf(document.activeElement);
      if (idx < 0) return;
      var n = null;
      if (e.key === 'ArrowDown' || e.key === 'ArrowRight') n = Math.min(items.length - 1, idx + 1);
      else if (e.key === 'ArrowUp' || e.key === 'ArrowLeft') n = Math.max(0, idx - 1);
      else if (e.key === 'Home') n = 0;
      else if (e.key === 'End') n = items.length - 1;
      else if (e.key === 'Escape') { Tip.hide(); return; }
      if (n !== null && n !== idx) {
        e.preventDefault();
        items[idx].setAttribute('tabindex', '-1');
        items[n].setAttribute('tabindex', '0');
        items[n].focus();
      }
    });
  }

  function hitRow(svg, x, y, w, h, label) {
    var g = el('g', { 'class': 'hit-row', role: 'img', 'aria-label': label }, svg);
    el('rect', { x: x, y: y, width: w, height: h, rx: 7, 'class': 'hit-bg' }, g);
    return g;
  }

  /* ---------------- registry: re-render on width change ---------------- */
  var charts = [];
  function draw(c) {
    var w = Math.round(c.el.clientWidth);
    if (!w) return;
    c.w = w;
    c.el.textContent = '';
    c.render(c.el, w);
  }
  function register(node, render) {
    if (!node) return null;
    var c = { el: node, render: render, w: 0 };
    c.redraw = function () { draw(c); };
    charts.push(c);
    draw(c);
    if ('ResizeObserver' in window) {
      var raf = 0;
      new ResizeObserver(function () {
        cancelAnimationFrame(raf);
        raf = requestAnimationFrame(function () {
          if (Math.round(node.clientWidth) !== c.w) draw(c);
        });
      }).observe(node);
    }
    return c;
  }
  function redrawAll() { charts.forEach(draw); }

  function labelLayout(labels, w, opts) {
    opts = opts || {};
    var size = opts.size || 13.5, frac = opts.frac || 0.42, minPlot = opts.minPlot || 240;
    var lw = 0;
    labels.forEach(function (s) { lw = Math.max(lw, textW(s, size, opts.weight || 500)); });
    lw = Math.ceil(lw) + (opts.pad || 16);
    var narrow = lw > w * frac || w - lw < minPlot;
    return { narrow: narrow, labelW: narrow ? 0 : lw };
  }

  /* =====================================================================
     CHARTS
     ===================================================================== */

  /* Dumbbell: base (grey) → ZGCM-1.5-27B (blue) on the percentage settings */
  function gains(container, w, st) {
    var D = window.ZGCM_DATA;
    var all = D.in_distribution.rows;
    var rows = all.filter(function (r) { return r.unit !== 'Elo'; });
    if (st.sort === 'gain') rows = rows.slice().sort(function (a, b) { return b.delta_vs_base - a.delta_vs_base; });
    var L = labelLayout(all.map(function (r) { return r.benchmark; }), w, { frac: 0.4 });
    var rightW = 64, rowH = L.narrow ? 48 : 32, top = 26, bottom = 4;
    var x0 = L.narrow ? 6 : L.labelW, x1 = w - rightW;
    var H = top + rows.length * rowH + bottom;
    var svg = root(container, w, H);
    if (L.narrow) svg.classList.add('is-narrow');
    var xs = linScale(0, 100, x0, x1);
    [0, 20, 40, 60, 80, 100].forEach(function (t) {
      el('line', { x1: xs(t), x2: xs(t), y1: top - 4, y2: H - bottom, 'class': 'ax-grid' }, svg);
      txt(svg, xs(t), top - 11, t === 100 ? '100%' : String(t), 'ax-tick', { 'text-anchor': 'middle' });
    });
    txt(svg, w, top - 11, 'Δ pp', 'ax-title', { 'text-anchor': 'end' });
    var items = [];
    rows.forEach(function (r, i) {
      var yTop = top + i * rowH, cy = yTop + (L.narrow ? 32 : rowH / 2);
      var b = r.scores.qwen, z = r.scores.zgcm;
      var g = hitRow(svg, 0, yTop + 1, w, rowH - 2,
        r.benchmark + ': Qwen3.8-27B ' + fmt(b) + ', ZGCM-1.5-27B ' + fmt(z) + ', gain ' + fmtS(r.delta_vs_base) + ' points');
      if (L.narrow) txt(g, x0, yTop + 15, r.benchmark, 'row-label');
      else txt(g, x0 - 14, cy + 4.5, r.benchmark, 'row-label', { 'text-anchor': 'end' });
      el('line', { x1: xs(b), x2: xs(z), y1: cy, y2: cy, stroke: C.blue300, 'stroke-width': 4, 'stroke-linecap': 'round' }, g);
      el('circle', { cx: xs(b), cy: cy, r: 5, fill: C.base, stroke: C.white, 'stroke-width': 2 }, g);
      el('circle', { cx: xs(z), cy: cy, r: 6, fill: C.blue, stroke: C.white, 'stroke-width': 2 }, g);
      txt(g, w - 2, cy + 4.5, fmtS(r.delta_vs_base), 'val val--pos', { 'text-anchor': 'end' });
      bindTip(g, function () {
        return {
          title: r.benchmark,
          rows: [
            { key: 'Qwen3.8-27B', color: C.base, val: fmt(b) },
            { key: 'ZGCM-1.5-27B', color: C.blue, val: fmt(z) },
            { key: 'Gain', val: fmtS(r.delta_vs_base) + ' pp' }
          ]
        };
      });
      items.push(g);
    });
    roving(svg, items);
  }

  /* GDPval-AA v2 lives on an Elo scale: its own axis, same layout */
  function gainsElo(container, w) {
    var D = window.ZGCM_DATA;
    var all = D.in_distribution.rows;
    var r = all.filter(function (x) { return x.unit === 'Elo'; })[0];
    var L = labelLayout(all.map(function (x) { return x.benchmark; }), w, { frac: 0.4 });
    var rightW = 64, rowH = L.narrow ? 48 : 34, top = 24;
    var x0 = L.narrow ? 6 : L.labelW, x1 = w - rightW;
    var H = top + rowH + 4;
    var svg = root(container, w, H);
    if (L.narrow) svg.classList.add('is-narrow');
    var xs = linScale(1200, 1700, x0, x1);
    [1200, 1300, 1400, 1500, 1600, 1700].forEach(function (t) {
      el('line', { x1: xs(t), x2: xs(t), y1: top - 4, y2: H - 4, 'class': 'ax-grid' }, svg);
      txt(svg, xs(t), top - 10, t === 1700 ? '1700 Elo' : String(t), 'ax-tick', { 'text-anchor': 'middle' });
    });
    var cy = top + (L.narrow ? 32 : rowH / 2);
    var b = r.scores.qwen, z = r.scores.zgcm;
    var g = hitRow(svg, 0, top + 1, w, rowH - 2, 'GDPval-AA v2: Qwen3.8-27B ' + b + ' Elo, ZGCM-1.5-27B ' + z + ' Elo, gain ' + fmtS(r.delta_vs_base, 0) + ' Elo');
    var label = 'GDPval-AA v2 (Elo)';
    if (L.narrow) txt(g, x0, top + 15, label, 'row-label');
    else txt(g, x0 - 14, cy + 4.5, label, 'row-label', { 'text-anchor': 'end' });
    el('line', { x1: xs(b), x2: xs(z), y1: cy, y2: cy, stroke: C.blue300, 'stroke-width': 4, 'stroke-linecap': 'round' }, g);
    el('circle', { cx: xs(b), cy: cy, r: 5, fill: C.base, stroke: C.white, 'stroke-width': 2 }, g);
    el('circle', { cx: xs(z), cy: cy, r: 6, fill: C.blue, stroke: C.white, 'stroke-width': 2 }, g);
    txt(g, w - 2, cy + 4.5, fmtS(r.delta_vs_base, 0), 'val val--pos', { 'text-anchor': 'end' });
    bindTip(g, function () {
      return {
        title: 'GDPval-AA v2',
        rows: [
          { key: 'Qwen3.8-27B', color: C.base, val: b + ' Elo' },
          { key: 'ZGCM-1.5-27B', color: C.blue, val: z + ' Elo' },
          { key: 'Gain', val: fmtS(r.delta_vs_base, 0) + ' Elo' }
        ]
      };
    });
    roving(svg, [g]);
  }

  /* Diverging bars around zero: blue gains, amber declines.
     spec: {groups:[{title?, rows:[{label, value, tip}]}], domain:[lo,hi], ticks:[...], unit} */
  function diverging(container, w, spec) {
    var flat = [];
    spec.groups.forEach(function (gr) {
      if (gr.title) flat.push({ header: gr.title });
      gr.rows.forEach(function (r) { flat.push(r); });
    });
    var labels = flat.filter(function (r) { return !r.header; }).map(function (r) { return r.label; });
    var L = labelLayout(labels, w, { frac: spec.frac || 0.44, minPlot: 220 });
    var rowH = L.narrow ? 46 : 34, headH = 30, barH = 16, top = 8, axisH = 26;
    var x0 = L.narrow ? 0 : L.labelW, x1 = w - 2;
    var plot0 = x0 + 56, plot1 = x1 - 56;
    var H = top;
    flat.forEach(function (r) { H += r.header ? headH : rowH; });
    H += axisH;
    var svg = root(container, w, H);
    if (L.narrow) svg.classList.add('is-narrow');
    var xs = linScale(spec.domain[0], spec.domain[1], plot0, plot1);
    var yAxis = H - axisH + 4;
    spec.ticks.forEach(function (t) {
      if (!(L.narrow && t === 0)) el('line', { x1: xs(t), x2: xs(t), y1: top, y2: yAxis, 'class': t === 0 ? 'ax-zero' : 'ax-grid' }, svg);
      txt(svg, xs(t), yAxis + 16, t === 0 ? '0' : fmtS(t, 0), 'ax-tick', { 'text-anchor': 'middle' });
    });
    if (L.narrow) zeroTick(svg, xs(0), yAxis - 3, 3);
    if (spec.axisTitle) txt(svg, plot1 + 56, yAxis + 16, spec.axisTitle, 'ax-title', { 'text-anchor': 'end' });
    var y = top, items = [];
    flat.forEach(function (r) {
      if (r.header) {
        txt(svg, L.narrow ? 0 : 0, y + 20, r.header.toUpperCase(), 'row-sub', { 'letter-spacing': '1.1', 'font-weight': 600 });
        y += headH;
        return;
      }
      var cy = y + (L.narrow ? 30 : rowH / 2);
      var g = hitRow(svg, 0, y + 1, w, rowH - 2, r.label + ': ' + fmtS(r.value) + (spec.unit ? ' ' + spec.unit : ''));
      if (L.narrow) txt(g, 0, y + 14, r.label, 'row-label');
      else txt(g, x0 - 14, cy + 4.5, r.label, 'row-label', { 'text-anchor': 'end' });
      var pos = r.value >= 0;
      if (L.narrow) zeroTick(g, xs(0), cy, barH / 2 + 5);
      el('path', { d: hbar(xs(0), xs(r.value), cy - barH / 2, barH, 4), fill: pos ? C.blue : C.amber500 }, g);
      txt(g, pos ? xs(r.value) + 8 : xs(r.value) - 8, cy + 4.5, fmtS(r.value), 'val ' + (pos ? 'val--pos' : 'val--neg'), { 'text-anchor': pos ? 'start' : 'end' });
      if (r.tip) bindTip(g, r.tip);
      items.push(g);
      y += rowH;
    });
    roving(svg, items);
  }

  /* Horizontal bars from zero with an optional dashed reference line.
     spec: {rows:[{label, value, color, tip, strong}], domain:[0,max], ticks, tickFmt, ref:{value,label}, valueFmt} */
  function bars(container, w, spec) {
    var rows = spec.rows;
    var L = labelLayout(rows.map(function (r) { return r.label; }), w, { frac: 0.46, minPlot: 200 });
    var rowH = L.narrow ? (spec.rowH || 36) + 14 : (spec.rowH || 36), barH = spec.barH || 18;
    var top = spec.ref ? 30 : 8, axisH = spec.ticks ? 24 : 4;
    var x0 = L.narrow ? 0 : L.labelW, x1 = w - (spec.rightPad || 64);
    var H = top + rows.length * rowH + axisH;
    var svg = root(container, w, H);
    if (L.narrow) svg.classList.add('is-narrow');
    var xs = linScale(spec.domain[0], spec.domain[1], x0, x1);
    var yAxis = top + rows.length * rowH;
    if (spec.ticks) {
      spec.ticks.forEach(function (t) {
        var isZero = t === spec.domain[0];
        if (!(L.narrow && isZero)) el('line', { x1: xs(t), x2: xs(t), y1: top - 2, y2: yAxis, 'class': isZero ? 'ax-zero' : 'ax-grid' }, svg);
        txt(svg, xs(t), yAxis + 16, spec.tickFmt ? spec.tickFmt(t) : String(t), 'ax-tick', { 'text-anchor': isZero && L.narrow ? 'start' : 'middle' });
      });
    } else if (!L.narrow) {
      el('line', { x1: xs(spec.domain[0]), x2: xs(spec.domain[0]), y1: top - 2, y2: yAxis, 'class': 'ax-zero' }, svg);
    }
    var items = [];
    rows.forEach(function (r, i) {
      var yTop = top + i * rowH, cy = yTop + (L.narrow ? rowH - (spec.rowH || 36) / 2 - 2 : rowH / 2);
      var g = hitRow(svg, 0, yTop + 1, w, rowH - 2, r.label + ': ' + (spec.valueFmt ? spec.valueFmt(r.value) : fmt(r.value)));
      if (L.narrow) txt(g, 0, yTop + 15, r.label, 'row-label');
      else txt(g, x0 - 14, cy + 4.5, r.label, 'row-label', { 'text-anchor': 'end' });
      if (L.narrow) zeroTick(g, xs(spec.domain[0]), cy, barH / 2 + 4);
      if (r.outline) {
        el('path', { d: hbar(xs(spec.domain[0]) + 0.75, xs(r.value) - 0.75, cy - barH / 2 + 0.75, barH - 1.5, 4), fill: C.white, stroke: r.outline, 'stroke-width': 1.5, 'stroke-dasharray': '4 3' }, g);
      } else {
        el('path', { d: hbar(xs(spec.domain[0]), xs(r.value), cy - barH / 2, barH, 4), fill: r.color }, g);
      }
      txt(g, xs(r.value) + 8, cy + 4.5, spec.valueFmt ? spec.valueFmt(r.value) : fmt(r.value), 'val' + (r.strong ? '' : ' val--muted'), { 'text-anchor': 'start' });
      if (r.tip) bindTip(g, r.tip);
      items.push(g);
    });
    if (spec.ref) {
      var rx = xs(spec.ref.value);
      el('line', { x1: rx, x2: rx, y1: top - 10, y2: yAxis, stroke: C.ink2, 'stroke-width': 1.25, 'stroke-dasharray': '4 4' }, svg);
      var lw = textW(spec.ref.label, 11.5, 600);
      var flip = rx + 6 + lw > w;
      txt(svg, flip ? rx - 6 : rx + 6, top - 15, spec.ref.label, 'row-sub', { 'text-anchor': flip ? 'end' : 'start', 'font-weight': 600, fill: C.ink2 });
    }
    roving(svg, items);
  }

  /* Dot plot on a zoomed axis (dots carry no zero-baseline implication). */
  function dots(container, w, spec) {
    var rows = spec.rows;
    var L = labelLayout(rows.map(function (r) { return r.label; }), w, { frac: 0.5, minPlot: 170, size: 13 });
    var rowH = L.narrow ? 44 : 32, top = spec.guide ? 22 : 6, axisH = 24;
    var x0 = L.narrow ? 4 : L.labelW, x1 = w - 46;
    var H = top + rows.length * rowH + axisH;
    var svg = root(container, w, H);
    if (L.narrow) svg.classList.add('is-narrow');
    var xs = linScale(spec.domain[0], spec.domain[1], x0, x1);
    var yAxis = top + rows.length * rowH;
    spec.ticks.forEach(function (t) {
      el('line', { x1: xs(t), x2: xs(t), y1: top - 2, y2: yAxis, 'class': 'ax-grid' }, svg);
      txt(svg, xs(t), yAxis + 16, String(t), 'ax-tick', { 'text-anchor': 'middle' });
    });
    if (spec.guide) {
      var gx = xs(spec.guide.value);
      el('line', { x1: gx, x2: gx, y1: top - 8, y2: yAxis, stroke: C.lav, 'stroke-width': 1.25, 'stroke-dasharray': '3 4' }, svg);
      txt(svg, gx, top - 11, spec.guide.label, 'row-sub', { 'text-anchor': 'middle', fill: C.lav, 'font-weight': 600 });
    }
    var items = [];
    rows.forEach(function (r, i) {
      var yTop = top + i * rowH, cy = yTop + (L.narrow ? 30 : rowH / 2);
      var g = hitRow(svg, 0, yTop + 1, w, rowH - 2, r.label + ': ' + fmt(r.value, spec.dp));
      if (L.narrow) txt(g, x0, yTop + 14, r.label, 'row-label', { 'font-size': 13 });
      else txt(g, x0 - 14, cy + 4.5, r.label, 'row-label', { 'text-anchor': 'end', 'font-size': 13 });
      el('line', { x1: x0, x2: xs(r.value), y1: cy, y2: cy, stroke: C.grid, 'stroke-width': 1.5 }, g);
      if (r.hollow) el('circle', { cx: xs(r.value), cy: cy, r: 6, fill: C.white, stroke: r.color, 'stroke-width': 2.5 }, g);
      else el('circle', { cx: xs(r.value), cy: cy, r: 6.5, fill: r.color, stroke: r.stroke || C.white, 'stroke-width': r.stroke ? 1.5 : 2 }, g);
      if (r.labelLeft) txt(g, xs(r.value) - 12, cy + 4.5, fmt(r.value, spec.dp), 'val' + (r.strong ? '' : ' val--muted'), { 'text-anchor': 'end' });
      else txt(g, xs(r.value) + 12, cy + 4.5, fmt(r.value, spec.dp), 'val' + (r.strong ? '' : ' val--muted'));
      if (r.tip) bindTip(g, r.tip);
      items.push(g);
    });
    roving(svg, items);
  }

  /* A single estimate with its 95% interval, on a percentage-point axis. */
  function ci(container, w, spec) {
    var top = 30, H = 92;
    var svg = root(container, w, H);
    var xs = linScale(spec.domain[0], spec.domain[1], 14, w - 14);
    var cy = 48, yAxis = 68;
    spec.ticks.forEach(function (t) {
      el('line', { x1: xs(t), x2: xs(t), y1: top - 6, y2: yAxis, 'class': t === 0 ? 'ax-zero' : 'ax-grid' }, svg);
      txt(svg, xs(t), yAxis + 16, t === 0 ? '0' : fmtS(t, 0), 'ax-tick', { 'text-anchor': 'middle' });
    });
    var g = hitRow(svg, 0, top - 10, w, yAxis - top + 12, spec.aria);
    el('line', { x1: xs(spec.lo), x2: xs(spec.hi), y1: cy, y2: cy, stroke: C.lav, 'stroke-width': 2 }, g);
    [spec.lo, spec.hi].forEach(function (v) {
      el('line', { x1: xs(v), x2: xs(v), y1: cy - 7, y2: cy + 7, stroke: C.lav, 'stroke-width': 2 }, g);
    });
    el('circle', { cx: xs(spec.value), cy: cy, r: 7, fill: C.lav500, stroke: C.white, 'stroke-width': 2 }, g);
    txt(g, xs(spec.value), cy - 14, fmtS(spec.value) + ' pp', 'val', { 'text-anchor': 'middle' });
    txt(g, xs(spec.lo), cy - 12, fmt(spec.lo), 'val val--muted', { 'text-anchor': 'middle', 'font-size': 11.5 });
    txt(g, xs(spec.hi), cy - 12, fmt(spec.hi), 'val val--muted', { 'text-anchor': 'middle', 'font-size': 11.5 });
    if (spec.tip) bindTip(g, spec.tip);
    roving(svg, [g]);
  }

  /* Slope chart: change vs base within each APEX-Agents version. */
  function slope(container, w, spec) {
    var narrow = w < 460;
    var H = narrow ? 300 : 320, top = 22, bottom = 40, left = 40, right = narrow ? 118 : 172;
    var svg = root(container, w, H);
    var xA = left + 58, xB = w - right;
    var ys = linScale(spec.domain[0], spec.domain[1], H - bottom, top);
    el('rect', { x: left, y: ys(0), width: w - left, height: ys(spec.domain[0]) - ys(0), fill: C.amber100, opacity: 0.55 }, svg);
    spec.ticks.forEach(function (t) {
      el('line', { x1: left, x2: w, y1: ys(t), y2: ys(t), 'class': t === 0 ? 'ax-zero' : 'ax-grid' }, svg);
      txt(svg, left - 8, ys(t) + 4, t === 0 ? '0' : fmtS(t, 0), 'ax-tick', { 'text-anchor': 'end' });
    });
    txt(svg, w, ys(0) - 7, 'Qwen3.8-27B (base)', 'row-sub', { 'text-anchor': 'end', 'font-weight': 600, fill: C.ink2 });
    txt(svg, left + 8, ys(spec.domain[0]) - 8, 'below the base', 'note-text', { 'text-anchor': 'start', fill: C.amber });
    [[xA, spec.xLabels[0]], [xB, spec.xLabels[1]]].forEach(function (p) {
      el('line', { x1: p[0], x2: p[0], y1: top - 6, y2: H - bottom, stroke: C.lineStrong, 'stroke-width': 1 }, svg);
      txt(svg, p[0], H - bottom + 22, p[1], 'row-label', { 'text-anchor': 'middle', 'font-size': 13 });
    });
    var leftLabels = [], rightLabels = [], items = [];
    spec.series.forEach(function (s) {
      var a = s.values[0], b = s.values[1];
      var g = el('g', { 'class': 'hit-row', role: 'img', 'aria-label': s.name + ': ' + fmtS(a) + ' on ' + spec.xLabels[0] + ', ' + fmtS(b) + ' on ' + spec.xLabels[1] }, svg);
      el('line', { x1: xA, x2: xB, y1: ys(a), y2: ys(b), stroke: 'transparent', 'stroke-width': 18 }, g);
      el('line', { x1: xA, x2: xB, y1: ys(a), y2: ys(b), stroke: s.color, 'stroke-width': s.strong ? 3 : 2.25, 'stroke-linecap': 'round' }, g);
      el('circle', { cx: xA, cy: ys(a), r: 5.5, fill: a < 0 ? C.amber500 : s.color, stroke: C.white, 'stroke-width': 2 }, g);
      el('circle', { cx: xB, cy: ys(b), r: 6, fill: b < 0 ? C.amber500 : s.color, stroke: C.white, 'stroke-width': 2 }, g);
      leftLabels.push({ y: ys(a), y0: ys(a), text: fmtS(a), neg: a < 0, g: g });
      rightLabels.push({ y: ys(b), y0: ys(b), name: s.name, text: fmtS(b), neg: b < 0, g: g, color: s.color });
      bindTip(g, function () {
        return {
          title: s.name,
          rows: [
            { key: spec.xLabels[0] + ' vs base', color: s.color, val: fmtS(a) + ' pp' },
            { key: spec.xLabels[1] + ' vs base', color: s.color, val: fmtS(b) + ' pp' }
          ],
          note: s.note
        };
      });
      items.push(g);
    });
    spread(leftLabels, 16, top, H - bottom);
    spread(rightLabels, narrow ? 30 : 20, top + 8, H - bottom - 6);
    leftLabels.forEach(function (l) {
      txt(l.g, xA - 12, l.y + 4.5, l.text, 'val ' + (l.neg ? 'val--neg' : 'val--muted'), { 'text-anchor': 'end', 'font-size': 12.5 });
    });
    rightLabels.forEach(function (l) {
      if (Math.abs(l.y - l.y0) > 3) el('line', { x1: xB + 7, x2: xB + 13, y1: l.y0, y2: l.y, stroke: C.lineStrong, 'stroke-width': 1 }, l.g);
      if (narrow) {
        txt(l.g, xB + 16, l.y - 3, l.name, 'row-label', { 'font-size': 12.5, 'font-weight': 600 });
        txt(l.g, xB + 16, l.y + 13, l.text, 'val ' + (l.neg ? 'val--neg' : 'val--pos'), { 'font-size': 13 });
      } else {
        var t = txt(l.g, xB + 16, l.y + 4.5, l.text, 'val ' + (l.neg ? 'val--neg' : 'val--pos'), { 'font-size': 13 });
        var tw = textW(l.text, 13, 600);
        txt(l.g, xB + 16 + tw + 7, l.y + 4.5, l.name, 'row-label', { 'font-size': 12.5, 'font-weight': 600 });
      }
    });
    roving(svg, items);
  }

  /* Waterfall of cumulative SFT speedup, B0–B11. */
  function waterfall(container, w, spec) {
    var stages = spec.stages;
    var labels = stages.map(function (s) { return s.label; });
    var idW = 34;
    var lw = 0;
    labels.forEach(function (s) { lw = Math.max(lw, textW(s, 13.5, 500)); });
    lw = Math.ceil(lw) + idW + 18;
    var narrow = lw > w * 0.46 || w - lw < 260;
    var labelW = narrow ? 0 : lw;
    var rowH = narrow ? 44 : 30, barH = narrow ? 14 : 16, top = 6, axisH = 26;
    var x0 = labelW, x1 = w - 62;
    var H = top + stages.length * rowH + axisH;
    var svg = root(container, w, H);
    if (narrow) svg.classList.add('is-narrow');
    var xs = linScale(0, 3.5, x0, x1);
    var yAxis = top + stages.length * rowH;
    [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5].forEach(function (t) {
      if (!(narrow && t === 0)) el('line', { x1: xs(t), x2: xs(t), y1: top, y2: yAxis, 'class': t === 0 ? 'ax-zero' : 'ax-grid' }, svg);
      txt(svg, xs(t), yAxis + 17, (t === 0 ? '0' : fmt(t, t % 1 ? 1 : 0)) + '×', 'ax-tick', { 'text-anchor': narrow && t === 0 ? 'start' : 'middle' });
    });
    var items = [], prev = 0;
    stages.forEach(function (s, i) {
      var yTop = top + i * rowH, cy = yTop + (narrow ? 30 : rowH / 2);
      var g = hitRow(svg, 0, yTop + 1, w, rowH - 2,
        s.id + ' ' + s.label + ': ' + (s.projected ? 'approximately ' : '') + fmt(s.speedup) + ' times' + (s.time ? ', ' + s.time : ''));
      if (narrow) {
        txt(g, 0, yTop + 14, s.id, 'row-label', { 'font-weight': 700, 'font-size': 12.5 });
        txt(g, idW, yTop + 14, s.label, 'row-label', { 'font-size': 13 });
      } else {
        txt(g, 0, cy + 4.5, s.id, 'row-label', { 'font-weight': 700, 'font-size': 12.5 });
        txt(g, idW, cy + 4.5, s.label, 'row-label');
      }
      if (narrow) zeroTick(g, xs(0), cy, barH / 2 + 4);
      var a = xs(prev), b = Math.max(xs(s.speedup), a + 2);
      var fill = i === 0 ? C.base : (s.projected ? C.blue300 : C.blue);
      el('rect', { x: a, y: cy - barH / 2, width: b - a, height: barH, rx: 3, fill: fill }, g);
      if (i < stages.length - 1) {
        var nextCy = top + (i + 1) * rowH + (narrow ? 30 : rowH / 2);
        el('line', { x1: b, x2: b, y1: cy + barH / 2, y2: nextCy - barH / 2, stroke: C.lineStrong, 'stroke-width': 1 }, svg);
      }
      var strong = s.id === spec.measuredId || s.id === spec.projectedId;
      txt(g, b + 8, cy + 4.5, (s.projected ? '≈' : '') + fmt(s.speedup) + '×', 'val' + (strong ? '' : ' val--muted'), { 'font-weight': strong ? 700 : 500 });
      bindTip(g, function () {
        var rows = [{ key: 'Speedup vs B0', color: fill, val: (s.projected ? '≈' : '') + fmt(s.speedup) + '×' }];
        if (s.time) rows.push({ key: s.timeKey || 'Three-epoch time', val: s.time });
        return { title: s.id + ' · ' + s.label, rows: rows, note: s.note };
      });
      items.push(g);
      prev = s.speedup;
    });
    roving(svg, items);
  }

  /* 20 × 20 grid: one square per screened decoder matrix, plus the LM head. */
  function mxgrid(container, w, spec) {
    var cols = 20, gap = 3;
    var gw = Math.min(w, 460);
    var cell = Math.floor((gw - gap * (cols - 1)) / cols);
    var gridW = cell * cols + gap * (cols - 1);
    var rowsN = Math.ceil(spec.total / cols);
    var gridH = rowsN * cell + gap * (rowsN - 1);
    var headH = cell + 4;
    var H = gridH + 14 + headH + 4;
    var svg = root(container, gridW, H);
    svg.style.maxWidth = gridW + 'px';
    for (var i = 0; i < spec.total; i++) {
      var r = Math.floor(i / cols), c = i % cols;
      var isW8 = i >= spec.mx;
      var sq = el('rect', {
        x: c * (cell + gap), y: r * (cell + gap), width: cell, height: cell, rx: Math.max(1.5, cell * 0.18),
        fill: isW8 ? C.lav500 : C.blue, 'class': 'mx-cell'
      }, svg);
      sq.style.setProperty('--i', String(i));
    }
    var y = gridH + 14;
    el('rect', { x: 0, y: y, width: gridW, height: headH, rx: Math.max(2, cell * 0.2), fill: C.lav500, 'class': 'mx-cell' }, svg)
      .style.setProperty('--i', String(spec.total));
    txt(svg, 10, y + headH / 2 + 4.5, 'LM head · W8A16', null, { fill: C.paper, 'font-size': 12, 'font-weight': 600, 'font-family': 'Inter, system-ui, sans-serif' });

    var leg = document.createElement('div');
    leg.className = 'mx-legend';
    leg.style.maxWidth = gridW + 'px';
    [
      { cls: 'mx-key--mx', n: spec.mx, label: 'MXFP4 decoder matrices' },
      { cls: 'mx-key--w8', n: spec.total - spec.mx, label: 'W8A16 decoder matrices' },
      { cls: 'mx-key--w8', n: spec.w8 - (spec.total - spec.mx), label: 'LM head in W8A16' }
    ].forEach(function (k) {
      var p = document.createElement('p');
      var i = document.createElement('i');
      i.className = 'mx-key ' + k.cls;
      var b = document.createElement('b');
      b.textContent = String(k.n);
      p.appendChild(i);
      p.appendChild(b);
      p.appendChild(document.createTextNode(' ' + k.label));
      leg.appendChild(p);
    });
    container.appendChild(leg);
  }

  /* AI4AI autonomy ratings: mean bar, ±1 SD, every participant as a dot. */
  function ai4ai(container, w, spec) {
    var dims = spec.dims;
    var narrow = w < 560;
    var lw = 0;
    var lines = dims.map(function (d) { return wrap(d.dimension, narrow ? 60 : 24); });
    lines.forEach(function (ls) { ls.forEach(function (s) { lw = Math.max(lw, textW(s, 13.5, 500)); }); });
    lw = Math.ceil(lw) + 18;
    var labelW = narrow ? 0 : lw;
    var rowH = narrow ? 70 : 56, barH = 30, top = 8, axisH = 34, rightW = 44;
    var x0 = labelW, x1 = w - rightW;
    var H = top + dims.length * rowH + axisH;
    var svg = root(container, w, H);
    if (narrow) svg.classList.add('is-narrow');
    var xs = linScale(0, 5, x0, x1);
    var yAxis = top + dims.length * rowH;
    [0, 1, 2, 3, 4, 5].forEach(function (t) {
      if (!(narrow && t === 0)) el('line', { x1: xs(t), x2: xs(t), y1: top, y2: yAxis, 'class': t === 0 ? 'ax-zero' : 'ax-grid' }, svg);
      txt(svg, xs(t), yAxis + 17, t === 0 ? '0' : 'L' + t, 'ax-tick', { 'text-anchor': narrow && t === 0 ? 'start' : 'middle', 'font-weight': t ? 600 : 400 });
    });
    txt(svg, (x0 + x1) / 2, yAxis + 32, 'AI autonomy level', 'ax-title', { 'text-anchor': 'middle' });
    var items = [];
    dims.forEach(function (d, i) {
      var yTop = top + i * rowH;
      var cy = narrow ? yTop + rowH - barH / 2 - 8 : yTop + rowH / 2;
      var g = hitRow(svg, 0, yTop + 1, w, rowH - 2,
        d.dimension + ': mean ' + fmt(d.mean) + ', SD ' + fmt(d.sd) + ', ' + levelsText(d.counts));
      if (narrow) {
        txt(g, 0, yTop + 16, lines[i].join(' '), 'row-label', { 'font-size': 13 });
      } else {
        var ly = cy + 4.5 - (lines[i].length - 1) * 8.5;
        lines[i].forEach(function (s, k) { txt(g, x0 - 14, ly + k * 17, s, 'row-label', { 'text-anchor': 'end' }); });
      }
      if (narrow) zeroTick(g, xs(0), cy, barH / 2 + 3);
      el('path', { d: hbar(xs(0), xs(d.mean), cy - barH / 2, barH, 4), fill: 'rgba(76, 195, 201, .22)' }, g);
      /* individual ratings, stacked in columns of four around each level */
      [1, 2, 3, 4, 5].forEach(function (L) {
        var n = d.counts['L' + L] || 0;
        if (!n) return;
        var perCol = 4, ncol = Math.ceil(n / perCol), sp = 6.6;
        for (var k = 0; k < n; k++) {
          var col = Math.floor(k / perCol), row = k % perCol;
          var inCol = Math.min(perCol, n - col * perCol);
          var dx = (col - (ncol - 1) / 2) * sp, dy = (row - (inCol - 1) / 2) * sp;
          el('circle', { cx: xs(L) + dx, cy: cy + dy, r: 2.7, fill: C.teal, stroke: C.white, 'stroke-width': 1 }, g);
        }
      });
      var lo = xs(Math.max(0, d.mean - d.sd)), hi = xs(Math.min(5, d.mean + d.sd));
      el('line', { x1: lo, x2: hi, y1: cy, y2: cy, stroke: C.ink2, 'stroke-width': 1.5 }, g);
      el('line', { x1: lo, x2: lo, y1: cy - 6, y2: cy + 6, stroke: C.ink2, 'stroke-width': 1.5 }, g);
      el('line', { x1: hi, x2: hi, y1: cy - 6, y2: cy + 6, stroke: C.ink2, 'stroke-width': 1.5 }, g);
      txt(g, w - 2, cy + 4.5, fmt(d.mean), 'val', { 'text-anchor': 'end' });
      bindTip(g, function () {
        var rows = [{ key: 'Mean', val: fmt(d.mean) }, { key: 'SD', val: fmt(d.sd) }];
        [1, 2, 3, 4, 5].forEach(function (L) {
          var n = d.counts['L' + L];
          if (n) rows.push({ key: 'L' + L + ' · ' + spec.levels['L' + L], color: C.teal, val: n + ' of ' + spec.participants });
        });
        return { title: d.dimension, rows: rows };
      });
      items.push(g);
    });
    roving(svg, items);
  }
  function levelsText(counts) {
    return ['L1', 'L2', 'L3', 'L4', 'L5'].filter(function (k) { return counts[k]; })
      .map(function (k) { return counts[k] + ' at ' + k; }).join(', ');
  }
  function wrap(s, max) {
    var words = s.split(' '), out = [], cur = '';
    words.forEach(function (wd) {
      if ((cur + ' ' + wd).trim().length > max && cur) { out.push(cur); cur = wd; }
      else cur = (cur + ' ' + wd).trim();
    });
    if (cur) out.push(cur);
    return out;
  }

  /* Environment–Task RSI loop: eight stages on a circle, keyboard-operable tabs. */
  function loop(container, w, spec) {
    var stages = spec.stages, n = stages.length;
    var compact = w < 520;
    var W = w;
    var nodeR = compact ? 19 : 22;
    var R = compact ? Math.min(W * 0.36, 150) : Math.min(W * 0.27, 165);
    var labelPad = compact ? 0 : 92;
    var H = Math.round(2 * R + 2 * nodeR + (compact ? 28 : 2 * 46));
    var cx = W / 2, cy = H / 2;
    var svg = el('svg', { viewBox: '0 0 ' + W + ' ' + H, width: W, height: H, role: 'tablist', 'aria-label': 'Stages of the Environment–Task RSI loop', focusable: 'false' }, container);
    var ang = function (i) { return -Math.PI / 2 + (i / n) * Math.PI * 2; };
    var pt = function (a, r) { return [cx + r * Math.cos(a), cy + r * Math.sin(a)]; };

    el('circle', { cx: cx, cy: cy, r: R, 'class': 'loop-track' }, svg);
    el('circle', { cx: cx, cy: cy, r: R, 'class': 'loop-flow' }, svg);
    for (var k = 0; k < n; k++) {
      var am = ang(k + 0.5), p = pt(am, R), deg = am * 180 / Math.PI + 90;
      el('path', { d: 'M-4.5,-4 L4.5,0 L-4.5,4 Z', 'class': 'loop-arrow', transform: 'translate(' + p[0].toFixed(1) + ' ' + p[1].toFixed(1) + ') rotate(' + (deg - 90 + 90).toFixed(1) + ')' }, svg);
    }
    /* feedback chord: issues found in rollouts → task composition */
    if (spec.chord) {
      var a1 = ang(spec.chord[0]), a2 = ang(spec.chord[1]);
      var p1 = pt(a1, R - nodeR - 4), p2 = pt(a2, R - nodeR - 4);
      var mid = pt((a1 + a2) / 2, R * 0.42);
      el('path', { d: 'M' + p1[0] + ',' + p1[1] + ' Q' + mid[0] + ',' + mid[1] + ' ' + p2[0] + ',' + p2[1], 'class': 'loop-chord', 'marker-end': '' }, svg);
      var ah = pt(a2, R - nodeR - 4);
      var dx = ah[0] - mid[0], dy = ah[1] - mid[1], dl = Math.sqrt(dx * dx + dy * dy);
      var rot = Math.atan2(dy / dl, dx / dl) * 180 / Math.PI;
      el('path', { d: 'M-5,-4 L3,0 L-5,4 Z', fill: C.lav500, transform: 'translate(' + ah[0].toFixed(1) + ' ' + ah[1].toFixed(1) + ') rotate(' + rot.toFixed(1) + ')' }, svg);
      if (!compact) {
        var qx = 0.25 * p1[0] + 0.5 * mid[0] + 0.25 * p2[0];
        var qy = 0.25 * p1[1] + 0.5 * mid[1] + 0.25 * p2[1];
        var inward = qy > cy ? -10 : 18;
        txt(svg, qx, qy + inward, spec.chordLabel, 'loop-chord-label');
      }
    }
    /* centre */
    var centre = el('g', { 'class': 'loop-centre', 'aria-hidden': 'true' }, svg);
    if (compact) {
      txt(centre, cx, cy - 10, 'STAGE ' + (spec.active + 1) + ' OF ' + n, 'loop-center-k');
      var tl = wrap(stages[spec.active].title, 14);
      tl.forEach(function (s, i) { txt(centre, cx, cy + 14 + i * 22 - (tl.length - 1) * 8, s, 'loop-center-t', { 'font-size': 19 }); });
    } else {
      el('use', { href: '#zg-mark', x: cx - 30, y: cy - 44, width: 60, height: 60 }, centre);
      txt(centre, cx, cy + 34, 'ENVIRONMENT–TASK RSI', 'loop-center-k');
    }

    var token = el('circle', { r: 6.5, 'class': 'loop-token' }, svg);
    var tp = pt(ang(spec.active) + 0.0001, R);
    token.setAttribute('cx', tp[0]);
    token.setAttribute('cy', tp[1]);
    token.style.display = 'none';

    var nodes = [];
    stages.forEach(function (s, i) {
      var a = ang(i), p = pt(a, R);
      var g = el('g', {
        'class': 'lnode' + (i === spec.active ? ' is-active' : ''),
        role: 'tab', id: 'loop-tab-' + i,
        'aria-selected': i === spec.active ? 'true' : 'false',
        'aria-controls': 'loop-panel',
        'aria-label': 'Stage ' + (i + 1) + ': ' + s.title,
        tabindex: i === spec.active ? '0' : '-1'
      }, svg);
      el('circle', { cx: p[0], cy: p[1], r: nodeR + 5, 'class': 'lnode__ring' }, g);
      el('circle', { cx: p[0], cy: p[1], r: nodeR, 'class': 'lnode__c' }, g);
      txt(g, p[0], p[1] + 0.5, String(i + 1), 'lnode__n');
      if (!compact) {
        var lp = pt(a, R + nodeR + 14), cos = Math.cos(a), sin = Math.sin(a);
        var anchor = cos > 0.35 ? 'start' : (cos < -0.35 ? 'end' : 'middle');
        var lines = s.short;
        var baseY = lp[1] + 4.5 + (sin > 0.5 ? 10 : (sin < -0.5 ? -10 - (lines.length - 1) * 16 : -(lines.length - 1) * 8));
        lines.forEach(function (line, li) {
          txt(g, lp[0], baseY + li * 16, line, 'lnode__label', { 'text-anchor': anchor });
        });
      }
      /* one hit area covering the circle and its label */
      var bb = g.getBBox();
      var hit = el('rect', { x: bb.x - 8, y: bb.y - 6, width: bb.width + 16, height: bb.height + 12, rx: 10, 'class': 'lnode__hit' });
      g.insertBefore(hit, g.firstChild);
      g.addEventListener('click', function () { spec.onSelect(i, true, true); });
      nodes.push(g);
    });
    svg.addEventListener('keydown', function (e) {
      var idx = nodes.indexOf(document.activeElement);
      if (idx < 0) return;
      var nx = null;
      if (e.key === 'ArrowRight' || e.key === 'ArrowDown') nx = (idx + 1) % n;
      else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') nx = (idx - 1 + n) % n;
      else if (e.key === 'Home') nx = 0;
      else if (e.key === 'End') nx = n - 1;
      else if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); spec.onSelect(idx, true); return; }
      if (nx !== null) { e.preventDefault(); spec.onSelect(nx, true, true); }
    });

    /* animate a token along the loop from the previous stage to the active one */
    if (spec.from !== null && spec.from !== undefined && spec.from !== spec.active && !spec.reduced) {
      var start = ang(spec.from), end = ang(spec.active);
      if (end <= start) end += Math.PI * 2;
      var t0 = performance.now(), dur = Math.min(900, 260 + (end - start) * 160);
      token.style.display = '';
      var step = function (now) {
        var t = Math.min(1, (now - t0) / dur);
        var e2 = t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
        var p = pt(start + (end - start) * e2, R);
        token.setAttribute('cx', p[0].toFixed(2));
        token.setAttribute('cy', p[1].toFixed(2));
        if (t < 1) requestAnimationFrame(step);
        else token.style.display = 'none';
      };
      requestAnimationFrame(step);
    }
    if (spec.focus) nodes[spec.active].focus();
    return { nodes: nodes };
  }

  window.ZGCMViz = {
    C: C, fmt: fmt, fmtS: fmtS, fmtTime: fmtTime, el: el, txt: txt, Tip: Tip, bindTip: bindTip,
    register: register, redrawAll: redrawAll, textW: textW,
    gains: gains, gainsElo: gainsElo, diverging: diverging, bars: bars, dots: dots, ci: ci,
    slope: slope, waterfall: waterfall, mxgrid: mxgrid, ai4ai: ai4ai, loop: loop
  };
})();
