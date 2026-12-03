# ZGCM-1.5-27B project page

Static site (vanilla HTML/CSS/JS, no build step) for *ZGCM-1.5-27B: A Fully Open Study of the Gains and Limits of Benchmaxxing in Post-Training*.
Relative paths throughout: it runs from `file://` and from any static host.

```
website/
├── index.html                 page (all sections, semantic markup)
├── .nojekyll                  serve assets as-is on GitHub Pages
├── assets/
│   ├── css/tokens.css         shared palette + font stacks (from ../shared/tokens.css)
│   ├── css/site.css           page styles
│   ├── js/site.config.js      ← links, paper URL, contact, media paths (edit here)
│   ├── js/data.js             every number, generated from ../shared/data.json
│   ├── js/viz.js              hand-drawn SVG charts
│   ├── js/main.js             nav, tables, stepper, charts wiring, copy, lightbox
│   ├── js/bg.js               living background: section-tinted glows + drifting trajectory canvas
│   ├── fonts/                 self-hosted Newsreader, Inter, JetBrains Mono (woff2)
│   ├── img/                   figures, seals, mark, QR codes, favicons, social card
│   └── video/                 intro video, captions, poster frame
└── tools/
    ├── build_data.py          regenerate assets/js/data.js from shared/data.json
    ├── make_icons.py          regenerate favicons + 1200×630 social card
    ├── make_kangaroo_guides.py  rebuild the 11 animated section illustrations
    ├── sync_video.py          copy the intro video, captions and poster from ../video/out
    ├── qa.py                  Playwright QA (screenshots, interactions, number checks)
    ├── qa_interact.py / qa_numbers.py
```

## Preview

Open `index.html` in a browser, or serve the folder:

```bash
cd promo/website
python3 -m http.server 8000      # then visit http://localhost:8000
```

Serve over http to see the video's CC track (browsers load text tracks only over http/https). Python's
`http.server` answers whole-file requests only, so seeking in the video restarts it there; GitHub Pages and
other static hosts serve byte ranges, and seeking works normally.

## Deploy (GitHub Pages)

The page is live at **https://zgcagi.github.io/ZGCM-1.5/**. The workflow `.github/workflows/pages.yml` (repository root)
publishes `index.html`, `.nojekyll` and `assets/` from this folder on every push to `main` that touches
`promo/website/`, and can also be started by hand from the Actions tab (Deploy project page → Run workflow).
Pages is set to build from GitHub Actions (Settings → Pages → Source).

The Open Graph / Twitter tags in `index.html` point to `https://zgcagi.github.io/ZGCM-1.5/`. For a custom domain,
update `og:url` and the two `og:image` / `twitter:image` lines in the `<head>`.

## Edit links and the paper URL

All in `assets/js/site.config.js`:

- `PAPER_URL`: paste the arXiv abstract URL when it is live. The hero **Paper** button, the footer link and the BibTeX entry update from this value; while it is empty the button shows a "soon" badge.
- `links.code`, `links.model`, `links.data`, `links.environments`
- `contact` (corresponding author)

## Drop in the teaser, the data-composition figure and the video

| Slot | File | Default aspect |
|---|---|---|
| Teaser (after the hero) | `assets/img/teaser.png` | 1.855 : 1 |
| Training data composition (Method → Data mix) | `assets/img/data_mix.png` | 2.52 : 1 |
| Intro video | `assets/video/zgcm15_intro.mp4` | 16 : 9 |
| Captions | `assets/video/zgcm15_intro.vtt` | |
| Poster frame | `assets/video/zgcm15_intro_poster.jpg` | 16 : 9 |

Each slot shows a designed placeholder until its file exists, then shows the real media automatically
(`object-fit: contain`, so other aspect ratios also fit). Export raster figures at 2× (teaser ≥ 2400 px wide,
data mix ≥ 1400 px wide). To use another file name or format (`.svg`, `.webp`), change the path under
`figures` / `video` in `site.config.js`.

The intro video source lives in `../video/`. After each video render, copy its web encode (720p), captions
and title-card poster into `assets/video/` with one command:

```bash
cd promo/website
python3 tools/sync_video.py
```

The video has burned-in captions, so the page's CC track starts off; viewers can switch it on from the
player controls. The 1080p master (`../video/out/ZGCM-1.5_intro.mp4`) is the file for talks and uploads.

## Update numbers

Every table, chart and in-text number reads from `window.ZGCM_DATA`. After editing `../shared/data.json`:

```bash
cd promo/website
python3 tools/build_data.py
python3 tools/make_icons.py   # social card numbers (needs Playwright)
```

## QA

```bash
cd promo/website
python3 tools/qa.py            # screenshots at 1440/1024/390, interactions, numbers
python3 ../shared/audit_numbers.py website   # trace every visible number to the paper
```

Expected console messages while the figure slots are empty: two "file not found" requests (teaser, data mix).

## Features

- Sticky navigation with scroll progress and active-section highlight; mobile sheet menu.
- Interactive Environment–Task RSI loop (click a stage or use the arrow keys).
- In-distribution results table: group filter chips, sortable columns (click or keyboard), "Δ vs base" toggle, best / second-best shading among models below 400B, sticky first column on small screens.
- Charts drawn in SVG from the data: gains over the base (with a separate Elo scale for GDPval-AA v2), head-to-head squares, held-out Δ bars, FrontierFinance and Toolathlon distillation, Workspace-Bench-Lite interval, ablation table (targeted / held-out), APEX-Agents v1.0 → v1.1 slopes (Mean / Pass@1), tool calls, B0–B11 speedup waterfall (B8–B11 marked as projection), MXFP4 matrix grid, AI4AI autonomy ratings. Every chart has hover/focus tooltips and keyboard access.
- Figure lightbox, BibTeX copy button, reduced-motion support, AA contrast, no horizontal scroll at 390 px.
- Dark theme: each section and each benchmark group has its own hue (tokens in `assets/css/tokens.css`); the page background shifts colour with the section in view.
