/* ZGCM-1.5 project page: page behaviour.
   Numbers come from window.ZGCM_DATA (generated from shared/data.json),
   links and media paths from window.ZGCM_CONFIG (assets/js/site.config.js). */
(function () {
  'use strict';

  const D = window.ZGCM_DATA;
  const CFG = window.ZGCM_CONFIG || {};
  const V = window.ZGCMViz;
  if (!D || !V) return;

  const { C, fmt, fmtS } = V;
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const $ = (s, r) => (r || document).querySelector(s);
  const $$ = (s, r) => Array.from((r || document).querySelectorAll(s));
  const h = (tag, cls, text) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined && text !== null) n.textContent = text;
    return n;
  };

  const ID = D.in_distribution;
  const MODELS = Object.fromEntries(D.models.map((m) => [m.id, m]));
  const SHORT_GROUP = {
    'Software engineering and terminal tasks': 'SWE & terminal',
    'Professional workflows and financial research': 'Professional & finance',
    'Tool use and procedural skills': 'Tool use & skills',
    'Document and workspace workflows': 'Workspace',
    'Biological data analysis': 'Biology'
  };
  /* colour key per benchmark group (CSS: [data-g] -> --g) */
  const GKEY = {
    'Software engineering and terminal tasks': 'swe',
    'Professional workflows and financial research': 'pro',
    'Tool use and procedural skills': 'tool',
    'Document and workspace workflows': 'work',
    'Biological data analysis': 'bio'
  };
  const FAMILY_G = {
    'DeepSWE': 'swe', 'NL2Repo': 'swe', 'SWE Atlas QnA': 'swe', 'Terminal-Bench': 'swe',
    'GDPval-AA': 'pro', 'AutomationBench': 'pro', 'APEX-Agents': 'pro', 'FrontierFinance': 'pro',
    'Toolathlon': 'tool', 'SkillsBench': 'tool', 'Workspace-Bench': 'work', 'BioMysteryBench': 'bio'
  };
  /* house naming (brief §2): "HLE w/ tools" */
  const nice = (s) => String(s).replace('w/ Tools', 'w/ tools');

  /* ---------------- data access ---------------- */
  const FF = D.frontierfinance_skill_distillation;
  const WS = D.workspace_self_distillation;
  const TL = D.toolathlon_self_distillation;
  const APEX = D.apex_version_transfer;
  const FFK = {
    base: ['Qwen3.8-27B (base)', false], baseSkill: ['Qwen3.8-27B (base)', true],
    teacher: ['Qwen3.8-Flash (teacher)', false], teacherSkill: ['Qwen3.8-Flash (teacher)', true],
    direct: ['Direct teacher distillation', false], skill: ['Skill-assisted distillation', false]
  };
  const WSK = { base: ['Qwen3.8-27B (base)', false], baseSkill: ['Qwen3.8-27B (base)', true], sft: ['Qwen3.8-27B (after SFT)', false] };
  const APEXK = { base: 'Qwen3.8-27B (base)', expert: 'Domain Expert (APEX 1.0 data only)', mix: 'DomainMix', zgcm: 'ZGCM-1.5-27B' };
  const ffRow = (k) => FF.rows.find((r) => r.model === FFK[k][0] && r.skill_at_eval === FFK[k][1]);
  const wsRow = (k) => WS.rows.find((r) => r.model === WSK[k][0] && r.skill_at_eval === WSK[k][1]);
  const tlRow = (k) => TL.rows.find((r) => ({
    base: r.model === 'Qwen3.8-27B (base)' && !r.skill_at_eval,
    skill: r.skill_at_eval === true,
    initial: r.model.indexOf('SFT, initial') === 0,
    expanded: r.model.indexOf('SFT, expanded') === 0
  })[k]);
  const apexRow = (k) => APEX.rows.find((r) => r.model === APEXK[k]);
  const aiDim = (name) => D.ai4ai_autonomy.dimensions.find((d) => d.dimension === name);

  function getPath(obj, path) {
    const re = /([^.[\]]+)|\[([^\]]*)\]/g;
    let m;
    let cur = obj;
    while ((m = re.exec(path)) && cur !== undefined && cur !== null) {
      if (m[1] !== undefined) {
        cur = (m[1] === 'length' && Array.isArray(cur)) ? cur.length : cur[m[1]];
      } else if (/^\d+$/.test(m[2])) {
        cur = cur[+m[2]];
      } else {
        const conds = m[2].split('&').map((c) => c.split('='));
        cur = (cur || []).find((it) => conds.every(([k, v]) => String(it[k]) === v));
      }
    }
    return cur;
  }

  function resolve(key) {
    const i = key.indexOf(':');
    const ns = key.slice(0, i);
    const rest = key.slice(i + 1).split(':');
    switch (ns) {
      case 'p': return getPath(D, rest.join(':'));
      case 'id': {
        const row = ID.rows.find((r) => r.benchmark === rest[0]);
        if (!row) return undefined;
        if (rest[1] === 'delta') return row.delta_vs_base;
        if (rest[1] === 'rank') return row.rank_below_400B;
        return row.scores[rest[1]];
      }
      case 'ood': {
        const row = D.out_of_distribution.rows.find((r) => r.benchmark === rest[0]);
        if (!row) return undefined;
        return rest[1] === 'delta' ? row.delta_vs_base : row[rest[1]];
      }
      case 'abood': {
        const row = D.ablation_ood.rows.find((r) => r.benchmark === rest[0]);
        return row ? row[rest[1]] : undefined;
      }
      case 'h2h': return (ID.derived.head_to_head[rest[0]] || {})[rest[1]];
      case 'ff': { const r = ffRow(rest[0]); return r ? r[rest[1]] : undefined; }
      case 'ws': { const r = wsRow(rest[0]); return r ? r[rest[1]] : undefined; }
      case 'tool': { const r = tlRow(rest[0]); return r ? r.score : undefined; }
      case 'apex': { const r = apexRow(rest[0]); return r ? r[rest[1] + '_delta'][+rest[2]] : undefined; }
      case 'ai': {
        const d = aiDim(rest[0]);
        if (!d) return undefined;
        return /^L\d$/.test(rest[1]) ? d.counts[rest[1]] : d[rest[1]];
      }
      case 'calc': {
        if (rest[0] === 'toolratio') return FF.tool_calls_per_task_after / FF.tool_calls_per_task_before;
        if (rest[0] === 'solgen45') { const d = aiDim('Solution generation'); return d.counts.L4 + d.counts.L5; }
        return undefined;
      }
      default: return undefined;
    }
  }

  function formatV(v, f) {
    if (v === undefined || v === null) return null;
    if (f === 'text') return String(v);
    if (f === 'time') return V.fmtTime(v);
    if (f === 'int') return Number(v).toLocaleString('en-US');
    if (f && f[0] === 's') return fmtS(+v, +f.slice(1));
    if (f && f.indexOf('abs') === 0) return fmt(Math.abs(+v), +f.slice(3));
    if (f && /^\d$/.test(f)) return fmt(+v, +f);
    if (typeof v === 'number') return Number.isInteger(v) ? String(v) : fmt(v, 2);
    return String(v);
  }

  /* Every [data-v] element shows the value from data.json. The static text in
     the HTML is the no-JS fallback; differences are recorded for QA. */
  const qa = { mismatches: [], unresolved: [] };
  function bindAll() {
    $$('[data-v]').forEach((node) => {
      const out = formatV(resolve(node.dataset.v), node.dataset.fmt);
      if (out === null) { qa.unresolved.push(node.dataset.v); return; }
      const before = node.textContent.replace(/[\s\u00a0]+/g, ' ').trim();
      if (before !== out.replace(/\u00a0/g, ' ')) qa.mismatches.push({ key: node.dataset.v, before: before, after: out });
      node.textContent = out;
    });
  }

  /* ---------------- links, paper, contact ---------------- */
  function initLinks() {
    const L = CFG.links || {};
    const paper = (CFG.PAPER_URL || '').trim();
    $$('[data-link]').forEach((a) => {
      const k = a.dataset.link;
      if (k === 'paper') {
        if (!paper) return;
        a.href = paper;
        a.removeAttribute('aria-disabled');
        a.removeAttribute('title');
        $$('[data-paper-badge]', a).forEach((b) => b.remove());
        return;
      }
      if (!L[k]) return;
      a.href = L[k];
      if (a.classList.contains('rcard__link') && a.firstChild && a.firstChild.nodeType === 3) {
        try {
          const u = new URL(L[k]);
          const path = u.pathname.replace(/^\/+|\/+$/g, '');
          a.firstChild.textContent = path.replace(/^datasets\//, '') || u.hostname;
          const host = a.parentElement && a.parentElement.querySelector('.rcard__host');
          if (host) {
            host.textContent = u.hostname === 'github.com' ? 'GitHub'
              : u.hostname === 'huggingface.co' ? (path.indexOf('datasets/') === 0 ? 'Hugging Face datasets' : 'Hugging Face')
              : u.hostname;
          }
        } catch (e) { /* keep the static label */ }
      }
    });
    const contact = CFG.contact || D.meta.corresponding;
    if (contact) {
      $$('[data-contact-name]').forEach((n) => { n.textContent = contact.name; });
      $$('[data-contact-email]').forEach((a) => { a.textContent = contact.email; a.href = 'mailto:' + contact.email; });
    }
  }

  /* ---------------- navigation ---------------- */
  function initNav() {
    const nav = $('#site-nav');
    const hero = $('.hero');
    const bar = $('.site-nav__progress span');
    const toggle = $('.site-nav__toggle');
    const sheet = $('#nav-sheet');
    const links = $$('.site-nav__links a, .site-nav__sheet a');
    const setActive = (id) => links.forEach((a) => {
      if (id && a.getAttribute('href') === '#' + id) a.setAttribute('aria-current', 'true');
      else a.removeAttribute('aria-current');
    });
    let ticking = false;
    const stats = $('.stats');
    const update = () => {
      ticking = false;
      const y = window.scrollY || window.pageYOffset;
      const edge = stats ? stats.getBoundingClientRect().top + y : (hero ? hero.offsetHeight : 0);
      const state = y + nav.offsetHeight > edge - 4 ? 'page' : (y > 8 ? 'hero-solid' : 'hero');
      if (nav.dataset.state !== state) nav.dataset.state = state;
      if (state !== 'page') setActive(null);
      const max = document.documentElement.scrollHeight - window.innerHeight;
      if (bar) bar.style.setProperty('--p', max > 0 ? Math.min(1, y / max).toFixed(4) : '0');
    };
    window.addEventListener('scroll', () => {
      if (!ticking) { ticking = true; requestAnimationFrame(update); }
    }, { passive: true });
    window.addEventListener('resize', update);
    update();

    const close = () => { sheet.hidden = true; toggle.setAttribute('aria-expanded', 'false'); };
    toggle.addEventListener('click', () => {
      const open = sheet.hidden;
      sheet.hidden = !open;
      toggle.setAttribute('aria-expanded', String(open));
    });
    sheet.addEventListener('click', (e) => { if (e.target.closest('a')) close(); });
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && !sheet.hidden) { close(); toggle.focus(); }
    });
    document.addEventListener('click', (e) => {
      if (!sheet.hidden && !e.target.closest('#site-nav')) close();
    });

    if ('IntersectionObserver' in window) {
      const io = new IntersectionObserver((entries) => {
        entries.forEach((en) => { if (en.isIntersecting && nav.dataset.state === 'page') setActive(en.target.id); });
      }, { rootMargin: '-38% 0px -58% 0px' });
      ['overview', 'method', 'results', 'findings', 'efficiency', 'release', 'cite'].forEach((id) => {
        const s = document.getElementById(id);
        if (s) io.observe(s);
      });
    }
  }

  /* ---------------- progressive reveal ---------------- */
  function initGuideMotion() {
    if (!('IntersectionObserver' in window)) return;
    const observer = new IntersectionObserver(entries => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        const picture = entry.target;
        observer.unobserve(picture);
        const img = picture.querySelector('img');
        const source = document.createElement('source');
        source.type = 'image/webp';
        source.media = 'screen and (prefers-reduced-motion: no-preference)';
        source.srcset = picture.dataset.gesture;
        img.addEventListener('error', () => source.remove(), {once: true});
        img.before(source);
      }
    }, {threshold: 0.15});
    $$('picture[data-gesture]').forEach(picture => observer.observe(picture));
  }

  function initReveal() {
    const els = $$('.reveal');
    if (reduced || !('IntersectionObserver' in window)) {
      els.forEach((e) => e.classList.add('is-in'));
      return;
    }
    const io = new IntersectionObserver((entries) => {
      entries.forEach((en) => {
        if (en.isIntersecting) { en.target.classList.add('is-in'); io.unobserve(en.target); }
      });
    }, { rootMargin: '0px 0px -6% 0px', threshold: 0.06 });
    els.forEach((e) => {
      const sibs = Array.from(e.parentElement.children).filter((c) => c.classList.contains('reveal'));
      const k = sibs.indexOf(e);
      if (k > 0) e.style.transitionDelay = Math.min(k, 4) * 70 + 'ms';
      io.observe(e);
    });
  }

  /* ---------------- figure slots + video ---------------- */
  function initSlots() {
    const want = { teaser: (CFG.figures || {}).teaser, dataMix: (CFG.figures || {}).dataMix };
    $$('.slot[data-slot]').forEach((slot) => {
      const img = $('.slot__img', slot);
      const src = want[slot.dataset.slot];
      if (src && img.getAttribute('src') !== src) {
        slot.classList.remove('is-missing', 'is-loaded');
        img.src = src;
      } else if (img.complete && img.naturalWidth > 0) {
        slot.classList.add('is-loaded');
      }
    });
  }

  function initVideo() {
    const frame = $('#video-frame');
    if (!frame) return;
    const v = $('video', frame);
    const dl = $('.video-sec__dl');
    const cfg = CFG.video || {};
    let done = false;
    const ready = () => {
      if (done) return;
      done = true;
      frame.classList.remove('is-missing');
      frame.classList.add('is-ready');
      if (dl) { dl.hidden = false; dl.href = v.currentSrc || cfg.src || v.getAttribute('src'); }
      /* captions: browsers load text tracks only over http(s). The video carries
         burned-in captions, so this track starts off and serves the player's CC
         menu and assistive technology. */
      if (cfg.captions && !$('track', v) && /^https?:$/.test(location.protocol)) {
        const t = document.createElement('track');
        t.kind = 'captions';
        t.label = 'English';
        t.srclang = 'en';
        t.src = cfg.captions;
        t.default = false;
        v.appendChild(t);
      }
    };
    const missing = () => { if (!done) frame.classList.add('is-missing'); };
    v.addEventListener('loadedmetadata', ready);
    v.addEventListener('error', missing);
    if (cfg.poster && v.getAttribute('poster') !== cfg.poster) v.setAttribute('poster', cfg.poster);
    if (cfg.src && v.getAttribute('src') !== cfg.src) { v.setAttribute('src', cfg.src); v.load(); return; }
    if (v.readyState >= 1) ready();
    else if (v.error || v.networkState === 3) missing();
  }

  /* ---------------- hero: benchmark names orbiting the RSI mark ---------------- */
  function initOrbit() {
    const svg = $('.orbit');
    if (!svg) return;
    const rings = $('.orbit__rings', svg);
    const back = $('.orbit__back', svg);
    const front = $('.orbit__front', svg);
    const stroke = $('.orbit__stroke', svg);
    const cx = 320, cy = 280, tilt = -11 * Math.PI / 180;
    const orbits = [
      { names: D.benchmarks.targeted_families, rx: 206, ry: 132, speed: 0.026, cls: 't' },
      { names: D.benchmarks.held_out.map(nice), rx: 268, ry: 186, speed: -0.017, cls: 'h' }
    ];
    orbits.forEach((o) => {
      V.el('ellipse', {
        cx: cx, cy: cy, rx: o.rx, ry: o.ry,
        transform: 'rotate(' + (tilt * 180 / Math.PI).toFixed(2) + ' ' + cx + ' ' + cy + ')',
        'class': 'orbit__ring orbit__ring--' + o.cls
      }, rings);
    });
    const items = [];
    orbits.forEach((o) => o.names.forEach((name, i) => {
      const g = V.el('g', { 'class': 'orbit__item' }, front);
      if (o.cls === 't') V.el('circle', { r: 2.6, 'class': 'orbit__dot--t' }, g);
      else V.el('circle', { r: 3, 'class': 'orbit__dot--h' }, g);
      V.txt(g, 0, -9, name, 'orbit__label orbit__label--' + o.cls, { 'text-anchor': 'middle' });
      items.push({ o: o, phase: (i / o.names.length) * Math.PI * 2 + (o.cls === 'h' ? 0.35 : 0), g: g, layer: 'front' });
    }));
    const place = (t) => {
      items.forEach((it) => {
        const a = it.phase + t * it.o.speed;
        const ex = it.o.rx * Math.cos(a), ey = it.o.ry * Math.sin(a);
        const x = cx + ex * Math.cos(tilt) - ey * Math.sin(tilt);
        const y = cy + ex * Math.sin(tilt) + ey * Math.cos(tilt);
        const depth = Math.sin(a);
        const s = 0.84 + 0.18 * (depth + 1) / 2;
        it.g.setAttribute('transform', 'translate(' + x.toFixed(1) + ' ' + y.toFixed(1) + ') scale(' + s.toFixed(3) + ')');
        it.g.style.opacity = (0.3 + 0.62 * (depth + 1) / 2).toFixed(3);
        const layer = depth < 0 ? 'back' : 'front';
        if (layer !== it.layer) { (layer === 'back' ? back : front).appendChild(it.g); it.layer = layer; }
      });
    };
    place(0);
    if (stroke && stroke.getTotalLength) svg.style.setProperty('--len', Math.ceil(stroke.getTotalLength()));
    if (reduced) return;
    svg.classList.add('is-drawing');
    let raf = 0, running = false, last = performance.now(), t = 0;
    const frame = (now) => {
      t += Math.min(0.05, (now - last) / 1000);
      last = now;
      place(t);
      raf = requestAnimationFrame(frame);
    };
    const start = () => { if (!running) { running = true; last = performance.now(); raf = requestAnimationFrame(frame); } };
    const stop = () => { running = false; cancelAnimationFrame(raf); };
    if ('IntersectionObserver' in window) {
      new IntersectionObserver((en) => { en[0].isIntersecting && !document.hidden ? start() : stop(); }).observe(svg);
    } else start();
    document.addEventListener('visibilitychange', () => { document.hidden ? stop() : start(); });
  }

  /* ---------------- Environment–Task RSI stepper ---------------- */
  const STAGES = [
    { title: 'Evaluate', short: ['Evaluate'], tag: 'Student vs teacher, task by task',
      body: 'Score the current model on the targeted benchmark and compare student and teacher performance on individual tasks.' },
    { title: 'Analyze failures', short: ['Analyze', 'failures'], tag: 'Agents organize, humans prioritize',
      body: 'Analysis agents read task instructions, execution traces, tool outputs and evaluator feedback to find the unmet requirement. Environment and evaluator defects are separated from model errors, and humans choose which task families come first.' },
    { title: 'Decompose', short: ['Decompose'], tag: 'Atomic capabilities',
      body: 'Reference tasks break into atomic capabilities and dependent steps, each with explicit inputs, outputs and dependencies.' },
    { title: 'Build tasks + environments', short: ['Build tasks', '+ environments'], tag: 'Executable task packages',
      body: 'New tasks keep the capability requirements and change the substance: input assets, task structure or core solution logic. Each ships as a package with a user request, input assets, an executable environment and completion criteria.' },
    { title: 'Validate & decontaminate', short: ['Validate &', 'decontaminate'], tag: 'Both checks must pass',
      body: 'Task-quality validation confirms the task is completable and that its evaluator separates real solutions from shortcuts. Decontamination screens the task against benchmark instances. A task moves on once both pass.' },
    { title: 'Roll out', short: ['Roll out'], tag: 'Verified trajectories',
      body: 'Agents execute the tasks through teacher distillation, skill-assisted teacher distillation or skill-assisted self-distillation. Accepted trajectories become data; issues found in rollouts flow back into task composition.' },
    { title: 'Train expert', short: ['Train', 'expert'], tag: 'Retrain from the original checkpoint',
      body: 'Data accumulates across rounds. Each round retrains the benchmark-specific expert from the original Qwen3.8-27B checkpoint on the accumulated dataset.' },
    { title: 'Re-evaluate', short: ['Re-evaluate'], tag: 'Failures seed the next round',
      body: 'The expert is scored again, and its remaining failures decide what to build next. Rounds continue until benchmark performance saturates or the development budget is spent.' }
  ];

  function initLoop() {
    const host = $('[data-viz="loop"]');
    const panel = $('#loop-panel');
    if (!host || !panel) return;
    let active = 0, from = null, wantFocus = false;
    const select = (i, user, focus) => {
      if (i === active) return;
      from = active;
      active = i;
      wantFocus = !!focus;
      chart.redraw();
      renderPanel();
    };
    const renderPanel = () => {
      const s = STAGES[active];
      panel.textContent = '';
      panel.setAttribute('aria-labelledby', 'loop-tab-' + active);
      panel.appendChild(h('p', 'lp__step', 'Stage ' + (active + 1) + ' of ' + STAGES.length));
      panel.appendChild(h('h4', 'lp__title', s.title));
      panel.appendChild(h('p', 'lp__body', s.body));
      panel.appendChild(h('p', 'lp__tag', s.tag));
      const navRow = h('div', 'lp__nav');
      const mk = (label, dir, cls) => {
        const b = h('button', 'lp__btn ' + cls);
        b.type = 'button';
        const icon = '<svg class="i" aria-hidden="true"><use href="#i-right"/></svg>';
        b.innerHTML = dir < 0 ? icon + '<span></span>' : '<span></span>' + icon;
        b.querySelector('span').textContent = label;
        b.addEventListener('click', () => select((active + dir + STAGES.length) % STAGES.length, true));
        return b;
      };
      navRow.appendChild(mk('Previous', -1, 'lp__btn--prev'));
      navRow.appendChild(mk('Next stage', 1, 'lp__btn--next'));
      panel.appendChild(navRow);
    };
    const chart = V.register(host, (el, w) => {
      V.loop(el, w, {
        stages: STAGES, active: active, from: from, reduced: reduced, focus: wantFocus,
        chord: [5, 3], chordLabel: 'issues found in rollouts', onSelect: select
      });
      from = null;
      wantFocus = false;
    });
    renderPanel();
  }

  /* ---------------- in-distribution leaderboard ---------------- */
  function initBoard() {
    const table = $('#board-table');
    if (!table) return;
    const cols = ID.columns;
    const small = cols.filter((c) => !MODELS[c].reference && !MODELS[c].quantized);
    const groups = Array.from(new Set(ID.rows.map((r) => r.group)));
    const st = { group: 'all', sort: null, dir: 'desc', delta: false };
    const colCls = (c) => [MODELS[c].ours ? 'col-ours' : '', MODELS[c].reference ? 'col-ref' : '',
      c === cols.find((x) => MODELS[x].reference) ? 'col-ref-first' : ''].join(' ').trim();
    const splitName = (m) => {
      if (m.quantized) return ['ZGCM-1.5-MXFP4', 'W4A8'];
      if (m.name.endsWith('-' + m.params)) return [m.name.slice(0, -(m.params.length + 1)), ''];
      const parts = m.name.split('-');
      const last = parts[parts.length - 1];
      if (parts.length > 2 && /^[A-Za-z]+$/.test(last)) return [parts.slice(0, -1).join('-'), last];
      return [m.name, ''];
    };
    const meta = (m) => [splitName(m)[1], m.params, m.ours ? 'ours' : m.base ? 'base' : m.reference ? 'public' : '']
      .filter(Boolean).join(' · ');
    const rankFn = (row) => {
      const vals = Array.from(new Set(small.map((c) => row.scores[c]).filter((v) => v !== null))).sort((a, b) => b - a);
      return (c) => (row.scores[c] === null || small.indexOf(c) < 0) ? 0 : vals.indexOf(row.scores[c]) + 1;
    };

    /* group chips */
    const chips = $('#group-chips');
    [{ id: 'all', label: 'All settings', n: ID.rows.length }]
      .concat(groups.map((g) => ({ id: g, label: SHORT_GROUP[g] || g, n: ID.rows.filter((r) => r.group === g).length })))
      .forEach((cd) => {
        const b = h('button', 'chip', cd.label);
        b.type = 'button';
        b.dataset.group = cd.id;
        if (GKEY[cd.id]) b.dataset.g = GKEY[cd.id];
        b.setAttribute('aria-pressed', String(cd.id === 'all'));
        if (cd.id !== 'all') b.title = cd.id;
        b.appendChild(h('span', 'chip__count', String(cd.n)));
        chips.appendChild(b);
      });
    chips.addEventListener('click', (e) => {
      const b = e.target.closest('.chip');
      if (!b) return;
      st.group = b.dataset.group;
      $$('.chip', chips).forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
      render();
    });
    const sw = $('#delta-switch');
    sw.addEventListener('click', () => {
      st.delta = !st.delta;
      sw.setAttribute('aria-checked', String(st.delta));
      render();
    });

    /* header */
    const thead = h('thead');
    const gRow = h('tr', 'grp-row');
    const corner = h('th');
    corner.setAttribute('aria-hidden', 'true');
    gRow.appendChild(corner);
    const runs = [];
    cols.forEach((c) => {
      const g = MODELS[c].group;
      if (runs.length && runs[runs.length - 1].g === g) runs[runs.length - 1].n++;
      else runs.push({ g: g, n: 1, first: c });
    });
    runs.forEach((r) => {
      const th = h('th', MODELS[r.first].reference ? 'grp--ref col-ref-first' : '', r.g);
      th.colSpan = r.n;
      th.scope = 'colgroup';
      gRow.appendChild(th);
    });
    const mRow = h('tr');
    const sortBtn = (name, sub, key, full) => {
      const b = h('button', 'sort-btn');
      b.type = 'button';
      b.dataset.key = key;
      const mh = h('span', 'mh');
      mh.appendChild(h('span', 'mh__name', name));
      if (sub) mh.appendChild(h('span', 'mh__meta', sub));
      b.appendChild(mh);
      b.appendChild(h('span', 'sort-ind'));
      b.setAttribute('aria-label', 'Sort by ' + (full || name));
      if (full && full !== name) b.title = full;
      return b;
    };
    const thB = h('th');
    thB.scope = 'col';
    thB.dataset.col = 'benchmark';
    thB.setAttribute('aria-sort', 'none');
    thB.appendChild(sortBtn('Benchmark', null, 'benchmark'));
    mRow.appendChild(thB);
    cols.forEach((c) => {
      const m = MODELS[c];
      const th = h('th', colCls(c));
      th.scope = 'col';
      th.dataset.col = c;
      th.setAttribute('aria-sort', 'none');
      th.appendChild(sortBtn(splitName(m)[0], meta(m), c, m.name));
      mRow.appendChild(th);
    });
    thead.appendChild(gRow);
    thead.appendChild(mRow);
    table.appendChild(thead);
    const tbody = h('tbody');
    table.appendChild(tbody);
    thead.addEventListener('click', (e) => {
      const b = e.target.closest('.sort-btn');
      if (!b) return;
      const k = b.dataset.key;
      const first = k === 'benchmark' ? 'asc' : 'desc';
      if (st.sort !== k) { st.sort = k; st.dir = first; }
      else if (st.dir === first) st.dir = first === 'asc' ? 'desc' : 'asc';
      else st.sort = null;
      render();
    });

    const valueOf = (r, c) => {
      const v = r.scores[c];
      if (v === null) return null;
      if (!st.delta) return v;
      return c === 'qwen' ? null : v - r.scores.qwen;
    };
    const rowHead = (r, showGroup) => {
      const th = h('th');
      th.scope = 'row';
      const bm = h('div', 'bm');
      const name = h('span', 'bm__name', r.benchmark);
      if (r.unit === 'Elo') name.appendChild(h('span', 'unit-tag', 'Elo'));
      bm.appendChild(name);
      if (showGroup) bm.appendChild(h('span', 'bm__meta', SHORT_GROUP[r.group] || r.group));
      th.appendChild(bm);
      return th;
    };
    const dataRow = (r, showGroup) => {
      const tr = h('tr');
      if (GKEY[r.group]) tr.dataset.g = GKEY[r.group];
      tr.appendChild(rowHead(r, showGroup));
      const rank = rankFn(r);
      const elo = r.unit === 'Elo';
      cols.forEach((c) => {
        const td = h('td', colCls(c));
        const v = r.scores[c];
        if (v === null) {
          td.textContent = '\u2014';
          td.classList.add('dash');
          td.setAttribute('aria-label', 'unreported');
        } else if (!st.delta || c === 'qwen') {
          td.textContent = elo ? String(v) : fmt(v);
          if (!st.delta) {
            const k = rank(c);
            if (k === 1) td.classList.add('best');
            else if (k === 2) td.classList.add('second');
          } else {
            td.classList.add('d-base');
          }
        } else {
          const d = v - r.scores.qwen;
          td.textContent = fmtS(d, elo ? 0 : 2);
          const mag = Math.abs(d) / (elo ? 20 : 1);
          td.classList.add((d >= 0 ? 'd-pos-' : 'd-neg-') + (mag < 2.5 ? 1 : mag < 7.5 ? 2 : 3));
        }
        tr.appendChild(td);
      });
      return tr;
    };
    const bandRow = (label, cls) => {
      const tr = h('tr', cls);
      const th = h('th');
      th.colSpan = cols.length + 1;
      th.scope = 'rowgroup';
      th.appendChild(h('span', 'grp-label', label));
      tr.appendChild(th);
      return tr;
    };
    const legend = () => {
      const L = $('#board-legend');
      L.textContent = '';
      const item = (cls, label) => {
        const s = h('span', 'legend__item');
        s.appendChild(h('i', 'sw sw--cell ' + cls));
        s.appendChild(document.createTextNode(label));
        L.appendChild(s);
      };
      if (!st.delta) {
        item('sw--best', 'Best below 400B');
        item('sw--second', 'Second below 400B');
        item('sw--ourscol', 'ZGCM-1.5-27B column');
      } else {
        item('sw--dpos', 'Above Qwen3.8-27B');
        item('sw--dneg', 'Below Qwen3.8-27B');
        L.appendChild(h('span', 'legend__note', 'Cells show score minus the base score (Elo for GDPval-AA v2); the base column keeps its own score.'));
      }
    };
    function render() {
      $$('th[data-col]', thead).forEach((th) => {
        th.setAttribute('aria-sort', st.sort === th.dataset.col ? (st.dir === 'asc' ? 'ascending' : 'descending') : 'none');
      });
      table.classList.toggle('is-delta', st.delta);
      tbody.textContent = '';
      let rows = ID.rows.filter((r) => st.group === 'all' || r.group === st.group);
      if (!st.sort) {
        let lastG = null;
        rows.forEach((r) => {
          if (r.group !== lastG) {
            const band = bandRow(r.group, 'group-row');
            if (GKEY[r.group]) band.dataset.g = GKEY[r.group];
            tbody.appendChild(band); lastG = r.group;
          }
          tbody.appendChild(dataRow(r, false));
        });
      } else if (st.sort === 'benchmark') {
        rows = rows.slice().sort((a, b) => a.benchmark.localeCompare(b.benchmark) * (st.dir === 'asc' ? 1 : -1));
        rows.forEach((r) => tbody.appendChild(dataRow(r, true)));
      } else {
        const cmp = (a, b) => {
          const va = valueOf(a, st.sort), vb = valueOf(b, st.sort);
          if (va === null && vb === null) return 0;
          if (va === null) return 1;
          if (vb === null) return -1;
          return st.dir === 'asc' ? va - vb : vb - va;
        };
        const pct = rows.filter((r) => r.unit !== 'Elo').sort(cmp);
        const elo = rows.filter((r) => r.unit === 'Elo');
        pct.forEach((r) => tbody.appendChild(dataRow(r, true)));
        if (elo.length) {
          tbody.appendChild(bandRow('Elo scale', 'pinned-sep'));
          elo.forEach((r) => tbody.appendChild(dataRow(r, true)));
        }
      }
      legend();
    }
    render();

    const wrap = table.closest('.tbl-wrap');
    if (wrap) wrap.addEventListener('scroll', () => wrap.classList.toggle('is-scrolled', wrap.scrollLeft > 2), { passive: true });
  }

  /* ---------------- results charts ---------------- */
  function segControl(sel, attr, onChange) {
    const host = $(sel);
    if (!host) return;
    host.addEventListener('click', (e) => {
      const b = e.target.closest('button');
      if (!b || b.getAttribute('aria-pressed') === 'true') return;
      $$('button', host).forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
      onChange(b.dataset[attr]);
    });
  }

  function initGains() {
    const st = { sort: 'gain' };
    const c = V.register($('[data-viz="gains"]'), (el, w) => V.gains(el, w, st));
    V.register($('[data-viz="gains-elo"]'), (el, w) => V.gainsElo(el, w));
    segControl('#gains-sort', 'sort', (v) => { st.sort = v; if (c) c.redraw(); });
  }

  function initH2H() {
    const host = $('#h2h-grid');
    if (!host) return;
    const H = ID.derived.head_to_head;
    const opps = [
      { id: 'nex', desc: (x) => 'settings won, plus ' + x.ties + ' tie' },
      { id: 'ornith', desc: () => 'settings won' },
      { id: 'glm', desc: () => 'publicly reported scores exceeded' }
    ];
    opps.forEach((o) => {
      const m = MODELS[o.id];
      const x = H[o.id];
      const card = h('article', 'card hcard reveal');
      card.appendChild(h('p', 'hcard__vs', m.reference ? 'vs public flagship reference' : 'vs model below 400B'));
      const opp = h('p', 'hcard__opp', m.name);
      opp.appendChild(h('span', null, ' ' + m.params));
      card.appendChild(opp);
      const score = h('p', 'hcard__score', String(x.wins));
      score.appendChild(h('small', null, '/' + x.compared));
      card.appendChild(score);
      card.appendChild(h('p', 'hcard__desc', o.desc(x)));
      const strip = h('div', 'hstrip');
      strip.setAttribute('role', 'list');
      strip.setAttribute('aria-label', 'Per-setting result against ' + m.name);
      const cells = [];
      const tally = { w: 0, t: 0, l: 0 };
      ID.rows.forEach((r) => {
        const a = r.scores.zgcm, b = r.scores[o.id];
        let kind = 'na';
        if (b !== null) { kind = a > b ? 'win' : a === b ? 'tie' : 'loss'; tally[kind[0]]++; }
        const cell = h('span', 'hcell hcell--' + kind);
        cell.setAttribute('role', 'listitem');
        const elo = r.unit === 'Elo';
        const fv = (v) => v === null ? 'unreported' : (elo ? v + ' Elo' : fmt(v));
        const verdict = { win: 'ZGCM-1.5-27B higher', tie: 'Tie', loss: m.name + ' higher', na: m.name + ': unreported' }[kind];
        cell.setAttribute('aria-label', r.benchmark + ': ZGCM-1.5-27B ' + fv(a) + ', ' + m.name + ' ' + fv(b) + '. ' + verdict);
        V.bindTip(cell, () => ({
          title: r.benchmark,
          rows: [{ key: 'ZGCM-1.5-27B', color: C.blue, val: fv(a) }, { key: m.name, color: C.other, val: fv(b) }],
          note: verdict
        }));
        strip.appendChild(cell);
        cells.push(cell);
      });
      if (tally.w !== x.wins || tally.t !== x.ties) console.warn('head-to-head tally differs from data.json for', o.id);
      cells.forEach((c, i) => c.setAttribute('tabindex', i === 0 ? '0' : '-1'));
      strip.addEventListener('keydown', (e) => {
        const i = cells.indexOf(document.activeElement);
        if (i < 0) return;
        let n = null;
        if (e.key === 'ArrowRight' || e.key === 'ArrowDown') n = Math.min(cells.length - 1, i + 1);
        if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') n = Math.max(0, i - 1);
        if (e.key === 'Home') n = 0;
        if (e.key === 'End') n = cells.length - 1;
        if (n !== null) { e.preventDefault(); cells[i].setAttribute('tabindex', '-1'); cells[n].setAttribute('tabindex', '0'); cells[n].focus(); }
      });
      card.appendChild(strip);
      const key = h('p', 'hkey');
      [['win', 'ZGCM-1.5-27B higher'], ['tie', 'Tie'], ['loss', m.name.split(' ')[0] + ' higher'], ['na', 'Unreported']].forEach(([k, label]) => {
        if (k === 'tie' && !x.ties) return;
        if (k === 'na' && x.compared === ID.rows.length) return;
        const s = h('span');
        s.appendChild(h('i', 'hcell--' + k));
        s.appendChild(document.createTextNode(label));
        key.appendChild(s);
      });
      card.appendChild(key);
      host.appendChild(card);
    });
  }

  function initHeldout() {
    const O = D.out_of_distribution;
    V.register($('[data-viz="heldout"]'), (el, w) => V.diverging(el, w, {
      groups: [{
        rows: O.rows.map((r) => ({
          label: nice(r.benchmark).replace(' (216-task subset)', '').replace(' (110-task subset)', ''),
          value: r.delta_vs_base,
          tip: () => ({
            title: nice(r.benchmark),
            rows: [
              { key: 'Qwen3.8-27B', color: C.base, val: fmt(r.qwen) },
              { key: 'ZGCM-1.5-27B', color: C.blue, val: fmt(r.zgcm) },
              { key: 'Change', val: fmtS(r.delta_vs_base) + ' pp' }
            ]
          })
        }))
      }],
      domain: [-12, 12], ticks: [-10, -5, 0, 5, 10], unit: 'pp', axisTitle: 'pp vs base'
    }));

    const table = $('#ood-table');
    if (!table) return;
    const cols = [
      { k: 'qwen', name: 'Qwen3.8-27B', sub: '27B · base' },
      { k: 'arex', name: 'AREX-2-27B', sub: '27B' },
      { k: 'zgcm', name: 'ZGCM-1.5-27B', sub: '27B · ours', cls: 'col-ours' },
      { k: 'zgcm_mxfp4', name: 'ZGCM-1.5-27B-MXFP4', sub: 'W4A8 · 27B · ours', cls: 'col-ours' },
      { k: 'glm_public', name: 'GLM-5.2', sub: '744B · public reference', cls: 'col-ref' }
    ];
    const thead = h('thead');
    const g = h('tr', 'grp-row');
    g.appendChild(h('th'));
    const g1 = h('th', null, 'Controlled evaluation');
    g1.colSpan = 4;
    g1.scope = 'colgroup';
    const g2 = h('th', 'grp--ref col-ref', 'Public reference');
    g2.scope = 'col';
    g.appendChild(g1);
    g.appendChild(g2);
    const mr = h('tr');
    const b0 = h('th', null, 'Benchmark');
    b0.scope = 'col';
    mr.appendChild(b0);
    cols.forEach((c) => {
      const th = h('th', c.cls || '');
      th.scope = 'col';
      const mh = h('span', 'mh');
      mh.appendChild(h('span', 'mh__name', c.name));
      mh.appendChild(h('span', 'mh__meta', c.sub));
      th.appendChild(mh);
      mr.appendChild(th);
    });
    thead.appendChild(g);
    thead.appendChild(mr);
    table.appendChild(thead);
    const tb = h('tbody');
    O.rows.forEach((r) => {
      const tr = h('tr');
      const th = h('th', null, nice(r.benchmark));
      th.scope = 'row';
      tr.appendChild(th);
      const ctrl = ['qwen', 'arex', 'zgcm'].map((k) => r[k]);
      const top = Math.max.apply(null, ctrl);
      cols.forEach((c) => {
        const td = h('td', c.cls || '');
        const v = r[c.k];
        if (v === null) { td.textContent = '\u2014'; td.classList.add('dash'); td.setAttribute('aria-label', 'unreported'); }
        else {
          td.textContent = fmt(v);
          if (c.k !== 'glm_public' && v === top) td.classList.add('top');
          if (c.k === 'zgcm' || c.k === 'zgcm_mxfp4') {
            const dv = c.k === 'zgcm' ? r.delta_vs_base : +(v - r.qwen).toFixed(2);
            const d = h('span', 'dchip ' + (dv >= 0 ? 'dchip--pos' : 'dchip--neg'), fmtS(dv));
            d.setAttribute('aria-label', 'change versus base ' + fmtS(dv));
            td.appendChild(d);
          }
        }
        tr.appendChild(td);
      });
      tb.appendChild(tr);
    });
    table.appendChild(tb);
  }

  /* ---------------- findings charts ---------------- */
  function initFindings() {
    /* F2: FrontierFinance, R_all or R_must-have, all evaluated skill-free */
    const ff = { metric: 'r_all' };
    const ffChart = V.register($('[data-viz="ff"]'), (el, w) => {
      const m = ff.metric;
      const mk = (k) => ffRow(k)[m];
      const teacher = mk('teacher');
      const tip = (label, k) => () => ({
        title: label,
        rows: [
          { key: m === 'r_all' ? 'R_all' : 'R_must-have', val: fmt(mk(k)) },
          { key: 'Base, skill at evaluation', val: fmt(ffRow('baseSkill')[m]) },
          { key: 'Teacher, skill at evaluation', val: fmt(ffRow('teacherSkill')[m]) }
        ],
        note: 'All student scores are evaluated skill-free.'
      });
      V.bars(el, w, {
        rows: [
          { label: 'Qwen3.8-27B (base)', value: mk('base'), color: C.base, tip: tip('Qwen3.8-27B (base)', 'base') },
          { label: 'Direct teacher distillation', value: mk('direct'), color: C.blue300, tip: tip('Direct teacher distillation', 'direct') },
          { label: 'Skill-assisted distillation', value: mk('skill'), color: C.lav500, strong: true, tip: tip('Skill-assisted distillation', 'skill') },
          { label: 'Teacher: Qwen3.8-Flash', value: teacher, outline: C.ink2, tip: tip('Teacher: Qwen3.8-Flash', 'teacher') }
        ],
        domain: [0, 80], ticks: [0, 20, 40, 60, 80],
        rightPad: 56
      });
    });
    segControl('#ff-metric', 'metric', (v) => { ff.metric = v; if (ffChart) ffChart.redraw(); });

    V.register($('[data-viz="toolcalls"]'), (el, w) => V.bars(el, w, {
      rows: [
        { label: 'Before distillation', value: FF.tool_calls_per_task_before, color: C.base },
        { label: 'After skill-assisted distillation', value: FF.tool_calls_per_task_after, color: C.amber500, strong: true }
      ],
      domain: [0, 150], ticks: [0, 50, 100, 150], rowH: 32, barH: 16, rightPad: 60
    }));

    /* F3: Toolathlon self-distillation and the Workspace-Bench-Lite pilot */
    const tv = (k) => tlRow(k).score;
    V.register($('[data-viz="toolathlon"]'), (el, w) => V.dots(el, w, {
      rows: [
        { label: 'Base, skill-free', value: tv('base'), color: C.base },
        { label: 'Base + best skill', value: tv('skill'), color: C.lav500, hollow: true },
        { label: 'SFT, initial pool', value: tv('initial'), color: '#6E66A8', labelLeft: true },
        { label: 'SFT, expanded pool', value: tv('expanded'), color: C.lav500, strong: true }
      ].map((r) => Object.assign(r, {
        tip: () => ({ title: r.label, rows: [{ key: 'Toolathlon score', val: fmt(r.value, 1) }], note: r.hollow ? 'Skill provided at evaluation.' : 'Evaluated skill-free.' })
      })),
      domain: [60, 75], ticks: [60, 65, 70, 75], dp: 1,
      guide: { value: tv('skill'), label: 'best-skill level' }
    }));
    V.register($('[data-viz="wsci"]'), (el, w) => V.ci(el, w, {
      value: WS.rubric_gain_pp, lo: WS.rubric_gain_95ci[0], hi: WS.rubric_gain_95ci[1],
      domain: [-1, 10], ticks: [0, 2, 4, 6, 8, 10],
      aria: 'Rubric gain ' + fmtS(WS.rubric_gain_pp) + ' points, 95% interval ' + fmt(WS.rubric_gain_95ci[0]) + ' to ' + fmt(WS.rubric_gain_95ci[1]),
      tip: () => ({
        title: 'Workspace-Bench-Lite rubric, skill-free',
        rows: [
          { key: 'Base', color: C.base, val: fmt(wsRow('base').rubric) },
          { key: 'After SFT', color: C.lav500, val: fmt(wsRow('sft').rubric) },
          { key: 'Gain, 95% interval', val: fmtS(WS.rubric_gain_pp) + ' [' + fmt(WS.rubric_gain_95ci[0]) + ', ' + fmt(WS.rubric_gain_95ci[1]) + ']' }
        ],
        note: 'Reference: base with a skill at evaluation scores ' + fmt(wsRow('baseSkill').rubric) + '.'
      })
    }));

    /* F4: held-out change grouped by capability alignment */
    const O = D.out_of_distribution.rows;
    const ood = (name) => O.find((r) => r.benchmark === name);
    const row = (name, label) => {
      const r = ood(name);
      return {
        label: label, value: r.delta_vs_base,
        tip: () => ({ title: nice(r.benchmark), rows: [{ key: 'Qwen3.8-27B', color: C.base, val: fmt(r.qwen) }, { key: 'ZGCM-1.5-27B', color: C.blue, val: fmt(r.zgcm) }, { key: 'Change', val: fmtS(r.delta_vs_base) + ' pp' }] })
      };
    };
    V.register($('[data-viz="transfer"]'), (el, w) => V.diverging(el, w, {
      groups: [
        { title: 'Capabilities align', rows: [
          row('OfficeQA-Pro V2', 'OfficeQA-Pro V2'),
          row('SWE-bench Pro (110-task subset)', 'SWE-bench Pro'),
          row('HLE w/ Tools (216-task subset)', 'HLE w/ tools'),
          row('ALE (Pass Rate)', 'ALE pass rate')
        ] },
        { title: 'Capabilities diverge', rows: [
          row('TerminalWorld', 'TerminalWorld'),
          row('BankerToolBench (Pass@1)', 'BankerToolBench')
        ] }
      ],
      domain: [-8, 12], ticks: [-5, 0, 5, 10], unit: 'pp', axisTitle: 'pp vs base', frac: 0.4
    }));

    /* F7: APEX-Agents version transfer */
    const ap = { metric: 0 };
    const apChart = V.register($('[data-viz="apex"]'), (el, w) => {
      const i = ap.metric;
      const s = (k) => [apexRow(k).v10_delta[i], apexRow(k).v11_delta[i]];
      V.slope(el, w, {
        series: [
          { name: 'Domain Expert', color: C.amber500, values: s('expert'), note: 'Trained exclusively on synthetic tasks constructed from APEX-Agents 1.0 references and scored following the 1.0 specification.' },
          { name: 'DomainMix', color: C.lav500, values: s('mix') },
          { name: 'ZGCM-1.5', color: C.blue, values: s('zgcm'), strong: true }
        ],
        domain: [-15, 15], ticks: [-15, -10, -5, 0, 5, 10, 15],
        xLabels: w < 400 ? ['v1.0', 'v1.1'] : ['APEX-Agents 1.0', 'APEX-Agents 1.1']
      });
    });
    segControl('#apex-metric', 'metric', (v) => { ap.metric = +v; if (apChart) apChart.redraw(); });

    initAblation();
  }

  function initAblation() {
    const table = $('#abl-table');
    if (!table) return;
    const legendHost = $('#abl-legend');
    const NAMES = {
      zgcm: ['ZGCM-1.5', 'All benchmark data plus general data, one joint SFT'],
      expert: ['Domain Expert', 'One model per benchmark, trained on that benchmark\u2019s data'],
      domainmix: ['DomainMix', 'The union of all benchmark-derived data'],
      qwen: ['Qwen3.8-27B', 'The base model']
    };
    Object.keys(NAMES).forEach((k) => {
      const d = h('div');
      d.appendChild(h('dt', null, NAMES[k][0]));
      d.appendChild(h('dd', null, NAMES[k][1]));
      legendHost.appendChild(d);
    });
    const shortName = (b) => nice(b).replace(' (216-task subset)', '').replace(' (110-task subset)', '');
    const render = (split) => {
      table.textContent = '';
      const src = split === 'id' ? D.ablation_in_distribution : D.ablation_ood;
      const cols = split === 'id' ? ['zgcm', 'expert', 'domainmix', 'qwen'] : ['zgcm', 'domainmix', 'qwen'];
      const thead = h('thead');
      const tr = h('tr');
      const t0 = h('th', null, 'Benchmark');
      t0.scope = 'col';
      tr.appendChild(t0);
      cols.forEach((c) => {
        const th = h('th', c === 'zgcm' ? 'col-ours' : '');
        th.scope = 'col';
        const name = NAMES[c][0];
        th.appendChild(h('span', name.indexOf(' ') > 0 ? 'two' : '', name));
        tr.appendChild(th);
      });
      thead.appendChild(tr);
      table.appendChild(thead);
      const tb = h('tbody');
      src.rows.forEach((r) => {
        const row = h('tr');
        if (r.group && GKEY[r.group]) row.dataset.g = GKEY[r.group];
        const th = h('th', null, shortName(r.benchmark));
        th.scope = 'row';
        if (r.unit === 'Elo') th.appendChild(h('span', 'unit-tag', 'Elo'));
        row.appendChild(th);
        const vals = Array.from(new Set(cols.map((c) => r[c]))).sort((a, b) => b - a);
        cols.forEach((c) => {
          const v = r[c];
          const td = h('td', c === 'zgcm' ? 'col-ours' : '', r.unit === 'Elo' ? String(v) : fmt(v));
          const k = vals.indexOf(v);
          if (k === 0) td.classList.add('best');
          else if (k === 1) td.classList.add('second');
          row.appendChild(td);
        });
        tb.appendChild(row);
      });
      table.appendChild(tb);
      $('#abl-note').textContent = split === 'id'
        ? 'Scores are percentages except GDPval-AA v2 (Elo). Shading ranks the four configurations in each row.'
        : 'Held-out benchmarks compare ZGCM-1.5, DomainMix and the base; each Domain Expert belongs to one targeted benchmark. HLE w/ tools and SWE-bench Pro use fixed subsets of 216 and 110 tasks.';
    };
    render('id');
    segControl('#abl-split', 'split', render);
  }

  /* ---------------- efficiency + AI4AI ---------------- */
  const STAGE_NOTES = {
    B0: 'Decodes images and runs the frozen vision stack during training.',
    B1: 'Vision embeddings are computed once, ahead of training.',
    B2: 'Long trajectories are spread across data-parallel groups by estimated compute cost: the largest single time saving.',
    B3: 'A higher per-GPU token budget, with samples swapped between groups to balance tokens.',
    B4: 'Full-attention layers move from FlashAttention-2 to FlashAttention-3.',
    B5: 'TF32 for FP32 matrix multiplications speeds up the backward pass of the fused LM-head loss.',
    B6: 'Activation checkpointing keeps selected FlashAttention-3 forward outputs.',
    B7: 'A higher per-GPU execution budget while keeping the sampler target at 49,152.',
    B8: 'Tensorwise FP8 for selected linear projections.',
    B9: 'The next document is prefetched on the host.',
    B10: 'Device-to-host activation transfers overlap with computation at checkpoint boundaries.',
    B11: 'Short microbatches keep their activations, and recomputation skips a terminal MLP projection whose output goes unused.'
  };

  function initEfficiency() {
    const S = D.sft_speedup;
    const stages = S.stages.map((s) => {
      const out = Object.assign({}, s);
      const ms = s.id === 'B0' ? S.baseline_time : S.milestones[s.id];
      if (ms) {
        if (/^saves/.test(ms)) { out.timeKey = 'Time saved'; out.time = V.fmtTime(ms.replace(/^saves\s*/, '')); }
        else { out.timeKey = s.projected ? 'Three-epoch time (\u2248)' : 'Three-epoch time'; out.time = V.fmtTime(ms); }
      }
      out.note = STAGE_NOTES[s.id] + (s.projected ? ' \u2248 marks the paper\u2019s illustrative projection.' : '');
      return out;
    });
    V.register($('[data-viz="waterfall"]'), (el, w) => V.waterfall(el, w, {
      stages: stages, measuredId: null, projectedId: S.projected_final.stage
    }));
    const M = D.mxfp4;
    V.register($('[data-viz="mxgrid"]'), (el, w) => V.mxgrid(el, w, {
      total: M.screened_decoder_matrices, mx: M.mxfp4_matrices, w8: M.w8a16_matrices
    }));
    const A = D.ai4ai_autonomy;
    V.register($('[data-viz="ai4ai"]'), (el, w) => V.ai4ai(el, w, {
      dims: A.dimensions, levels: A.levels, participants: A.participants
    }));
    const lv = $('#levels');
    if (lv) {
      Object.keys(A.levels).forEach((k) => {
        const li = h('li');
        li.appendChild(h('b', null, k));
        li.appendChild(h('span', null, A.levels[k]));
        lv.appendChild(li);
      });
    }
  }

  /* ---------------- lists, team, BibTeX ---------------- */
  function initLists() {
    const fill = (sel, arr) => {
      const ul = $(sel);
      if (!ul) return;
      arr.forEach((s) => {
        const li = h('li', null, nice(s));
        if (FAMILY_G[s]) li.dataset.g = FAMILY_G[s];
        ul.appendChild(li);
      });
    };
    fill('[data-list="targeted"]', D.benchmarks.targeted_families);
    fill('[data-list="heldout"]', D.benchmarks.held_out);
    const T = D.meta.contributors;
    $$('[data-team]').forEach((ul) => {
      const names = T[ul.dataset.team];
      if (!names) return;
      ul.textContent = '';
      names.forEach((n) => ul.appendChild(h('li', null, n)));
    });
  }

  function bibtex() {
    const paper = (CFG.PAPER_URL || '').trim();
    const m = paper.match(/arxiv\.org\/(?:abs|pdf)\/(\d{4}\.\d{4,5})/i);
    const title = D.meta.title.replace(/^ZGCM-1\.5-27B:/, '{ZGCM-1.5-27B}:');
    const T = D.meta.contributors;
    const all = [].concat(T.project_lead, T.core, T.contributors);
    const lines = [];
    for (let i = 0; i < all.length; i += 6) lines.push(all.slice(i, i + 6).join(' and '));
    const padKey = m ? 13 : 6;
    const indent = ' '.repeat(2 + padKey + 4);
    const authors = lines.join(' and\n' + indent);
    const f = [
      ['title', '{' + title + '}'],
      ['author', '{' + authors + '}'],
      ['year', '{2026}']
    ];
    if (m) {
      f.push(['eprint', '{' + m[1] + '}'], ['archivePrefix', '{arXiv}'], ['primaryClass', '{cs.AI}'], ['url', '{https://arxiv.org/abs/' + m[1] + '}']);
    } else {
      f.push(['note', '{' + D.meta.affiliations.join(' and ') + '}'], ['url', '{' + (paper || (CFG.links || {}).code || D.meta.links.code) + '}']);
    }
    const pad = Math.max.apply(null, f.map((x) => x[0].length));
    return '@misc{zgcm2026zgcm15,\n' + f.map((x, i) => '  ' + x[0].padEnd(pad) + ' = ' + x[1] + (i < f.length - 1 ? ',' : '')).join('\n') + '\n}';
  }

  function initCite() {
    const pre = $('#bibtex');
    if (!pre) return;
    const text = bibtex();
    const code = h('code');
    text.split('\n').forEach((line, i) => {
      if (i) code.appendChild(document.createTextNode('\n'));
      const mm = line.match(/^(\s+)(\w+)(\s*=\s*)(.*)$/);
      if (line.indexOf('@misc') === 0) {
        code.appendChild(h('span', 'k', '@misc'));
        code.appendChild(document.createTextNode(line.slice(5)));
      } else if (mm) {
        code.appendChild(document.createTextNode(mm[1]));
        code.appendChild(h('span', 'f', mm[2]));
        code.appendChild(document.createTextNode(mm[3] + mm[4]));
      } else code.appendChild(document.createTextNode(line));
    });
    pre.textContent = '';
    pre.appendChild(code);

    const btn = $('#bib-copy');
    const status = $('#bib-status');
    const label = $('span', btn);
    const use = $('use', btn);
    let timer = 0;
    const flash = (ok) => {
      btn.classList.toggle('is-done', ok);
      label.textContent = ok ? 'Copied' : 'Press Ctrl+C';
      use.setAttribute('href', ok ? '#i-check' : '#i-copy');
      status.textContent = ok ? 'BibTeX copied to the clipboard.' : 'Text selected; press Ctrl+C or Cmd+C to copy.';
      clearTimeout(timer);
      timer = setTimeout(() => {
        btn.classList.remove('is-done');
        label.textContent = 'Copy';
        use.setAttribute('href', '#i-copy');
        status.textContent = '';
      }, 2200);
    };
    const fallback = () => {
      const range = document.createRange();
      range.selectNodeContents(pre);
      const sel = window.getSelection();
      sel.removeAllRanges();
      sel.addRange(range);
      let ok = false;
      try { ok = document.execCommand('copy'); } catch (e) { ok = false; }
      flash(ok);
    };
    btn.addEventListener('click', () => {
      if (navigator.clipboard && window.isSecureContext) {
        navigator.clipboard.writeText(text).then(() => flash(true), fallback);
      } else fallback();
    });
  }

  /* ---------------- Finding 6 schematic: in-bar labels show only where they fit ---------------- */
  function initContextBars() {
    const box = $('.ctx');
    if (!box) return;
    const check = () => {
      let tight = false;
      $$('.ctx__bar > span', box).forEach((sp) => {
        if (!sp.textContent.trim()) return;
        sp.classList.remove('is-tight');
        if (sp.scrollWidth > sp.clientWidth + 0.5) { sp.classList.add('is-tight'); tight = true; }
      });
      box.classList.toggle('has-tight', tight);
    };
    check();
    if ('ResizeObserver' in window) new ResizeObserver(check).observe(box);
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(check);
  }

  /* ---------------- lightbox ---------------- */
  function initLightbox() {
    const dlg = $('#lightbox');
    if (!dlg || typeof dlg.showModal !== 'function') {
      $$('.fig-zoom').forEach((b) => { b.hidden = true; });
      return;
    }
    const img = $('#lightbox-img');
    const title = $('#lightbox-title');
    let opener = null;
    $$('.fig-zoom').forEach((b) => b.addEventListener('click', () => {
      opener = b;
      img.src = b.dataset.zoom;
      img.alt = b.dataset.zoomAlt || '';
      title.textContent = b.dataset.zoomAlt || '';
      dlg.showModal();
    }));
    dlg.addEventListener('click', (e) => { if (e.target === dlg) dlg.close(); });
    dlg.addEventListener('close', () => { if (opener) opener.focus(); });
  }

  /* ---------------- boot ---------------- */
  function boot() {
    bindAll();
    initLinks();
    initLists();
    initNav();
    initSlots();
    initVideo();
    initOrbit();
    initLoop();
    initBoard();
    initGains();
    initH2H();
    initHeldout();
    initFindings();
    initEfficiency();
    initCite();
    initContextBars();
    initLightbox();
    initReveal();
    initGuideMotion();
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => V.redrawAll());
    window.__ZGCM_QA = qa;
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
  else boot();
})();
