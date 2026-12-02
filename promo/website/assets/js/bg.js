/* ZGCM-1.5 project page: living background.
   1) body[data-tone] follows the section in view, so the fixed ambient glows (CSS) shift hue.
   2) A canvas of slow particle trajectories drifts behind the page, tinted with the current tones.
   Pauses when the tab is hidden; draws a single still frame under prefers-reduced-motion. */
(function () {
  'use strict';
  var reduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  /* ---------- section tones ---------- */
  function initTones() {
    var map = [
      ['top', 'hero'], ['video', 'hero'], ['overview', 'overview'], ['method', 'method'], ['results', 'results'],
      ['findings', 'skills'], ['lesson-1', 'skills'], ['lesson-2', 'transfer'], ['lesson-3', 'cost'],
      ['efficiency', 'efficiency'], ['release', 'release'], ['cite', 'cite']
    ];
    var els = map.map(function (m) { return [document.getElementById(m[0]), m[1]]; }).filter(function (m) { return m[0]; });
    if (!els.length) return;
    var ticking = false;
    function update() {
      ticking = false;
      var probe = window.innerHeight * 0.42, tone = 'hero';
      for (var i = 0; i < els.length; i++) {
        var r = els[i][0].getBoundingClientRect();
        if (r.top <= probe) tone = els[i][1];
      }
      if (document.body.dataset.tone !== tone) document.body.dataset.tone = tone;
    }
    window.addEventListener('scroll', function () { if (!ticking) { ticking = true; requestAnimationFrame(update); } }, { passive: true });
    window.addEventListener('resize', update);
    update();
  }

  /* ---------- trajectory canvas ---------- */
  function initFlow() {
    var cv = document.querySelector('.bg__flow');
    if (!cv || !cv.getContext) return;
    var ctx = cv.getContext('2d');
    var dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    var W = 0, H = 0, parts = [], tones = ['#6AA0F0', '#9C7CF4', '#F2BD8E'], t = 0, raf = 0, running = false;

    function readTones() {
      var cs = getComputedStyle(document.body);
      ['--tone-a', '--tone-b', '--tone-c'].forEach(function (k, i) {
        var v = cs.getPropertyValue(k).trim();
        if (v) tones[i] = v;
      });
    }
    function resize() {
      W = window.innerWidth; H = window.innerHeight;
      cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
      cv.style.width = W + 'px'; cv.style.height = H + 'px';
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      var n = Math.round(Math.min(110, Math.max(36, W * H / 15000)));
      parts = [];
      for (var i = 0; i < n; i++) parts.push(spawn(true));
    }
    function spawn(anywhere) {
      return {
        x: Math.random() * W, y: Math.random() * H,
        k: i3(), life: 260 + Math.random() * 520, age: anywhere ? Math.random() * 400 : 0,
        s: 0.35 + Math.random() * 0.55
      };
    }
    function i3() { var r = Math.random(); return r < 0.46 ? 0 : r < 0.82 ? 1 : 2; }
    /* smooth, divergence-poor flow made of a few sine layers (no noise library needed) */
    function angle(x, y) {
      var a = Math.sin(x * 0.0021 + t * 0.00021) + Math.cos(y * 0.0026 - t * 0.00017);
      var b = Math.sin((x + y) * 0.0013 + t * 0.00011) * 0.8;
      return (a + b) * 1.15 + 0.35;
    }
    function step(dt) {
      ctx.globalCompositeOperation = 'destination-out';
      ctx.fillStyle = 'rgba(0,0,0,0.055)';
      ctx.fillRect(0, 0, W, H);
      ctx.globalCompositeOperation = 'lighter';
      ctx.lineWidth = 1.15; ctx.lineCap = 'round';
      for (var i = 0; i < parts.length; i++) {
        var p = parts[i], a = angle(p.x, p.y), sp = p.s * dt * 0.06;
        var nx = p.x + Math.cos(a) * sp, ny = p.y + Math.sin(a) * sp;
        var f = Math.min(1, p.age / 60) * Math.min(1, (p.life - p.age) / 80);
        ctx.strokeStyle = tones[p.k];
        ctx.globalAlpha = 0.22 * Math.max(0, f);
        ctx.beginPath(); ctx.moveTo(p.x, p.y); ctx.lineTo(nx, ny); ctx.stroke();
        p.x = nx; p.y = ny; p.age += dt * 0.06;
        if (p.age > p.life || p.x < -20 || p.x > W + 20 || p.y < -20 || p.y > H + 20) parts[i] = spawn(false);
      }
      ctx.globalAlpha = 1;
    }
    var last = 0, toneClock = 0;
    function frame(now) {
      if (!running) return;
      var dt = last ? Math.min(48, now - last) : 16;
      last = now; t = now;
      toneClock += dt;
      if (toneClock > 400) { toneClock = 0; readTones(); }
      step(dt);
      raf = requestAnimationFrame(frame);
    }
    function start() { if (running || reduced) return; running = true; last = 0; raf = requestAnimationFrame(frame); }
    function stop() { running = false; cancelAnimationFrame(raf); }

    resize(); readTones();
    if (reduced) {
      /* one still frame: a few hundred steps of trails */
      t = 12000;
      for (var k = 0; k < 220; k++) step(16);
    } else {
      start();
    }
    var rt = 0;
    window.addEventListener('resize', function () { clearTimeout(rt); rt = setTimeout(function () { resize(); if (reduced) for (var k = 0; k < 220; k++) step(16); }, 180); });
    document.addEventListener('visibilitychange', function () { document.hidden ? stop() : start(); });
  }

  function boot() { initTones(); initFlow(); }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
  else boot();
})();
