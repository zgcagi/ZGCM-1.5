# ZGCM-1.5-27B · NeurIPS 2026 poster

Main-conference poster, **140 cm × 90 cm landscape** (one page, vector, fonts embedded).

## Rebuild

```bash
cd promo/poster
python3 render.py        # needs ../requirements.txt (Playwright + Chromium, PyMuPDF, fonttools)
```

One command, about 10 s. It

1. fills the two figure slots from `figures/` (or shows the placeholders),
2. regenerates every chart, the results table, the tiles, QR codes and links from `../shared/data.json` and `config.json` (charts are drawn at the width each slot measures in the browser),
3. prints `out/ZGCM-1.5_NeurIPS2026_poster.pdf` with Playwright Chromium (`page.pdf(width='140cm', height='90cm', print_background=True, prefer_css_page_size=True)`),
4. rasterizes `out/poster_preview.png` (5600 px wide) and `out/poster_thumb.png` (1400 px wide) with PyMuPDF,
5. prints checks: page count and size, embedded fonts, raster image count, free height per column, and any number that does not trace to `data.json`.

Outputs: `out/ZGCM-1.5_NeurIPS2026_poster.pdf` · `out/poster_preview.png` · `out/poster_thumb.png`

## Figure slots (teaser + training data composition)

Drop a file into `figures/` with one of these names and rebuild:

| Slot | File name | Slot size | Aspect |
|---|---|---|---|
| Teaser (column 01, under the central question) | `figures/teaser.pdf` / `.svg` / `.png` / `.jpg` | **29.0 × 13.2 cm** | **2.2 : 1** |
| Training data composition (column 02, beside the "Data mix" note) | `figures/data_mix.pdf` / `.svg` / `.png` / `.jpg` | **18.6 × 14.0 cm** | **4 : 3** |

- If several formats exist the first match wins in the order pdf, svg, png, jpg, jpeg.
- **PDF is preferred.** It is converted to SVG with PyMuPDF (text as outlines) and stays vector in the poster PDF. SVG also stays vector; text inside an SVG uses whatever fonts Chromium finds, so outline its text or use PDF for exact typography.
- Raster images: export at 300 dpi or more, i.e. at least **3430 px** wide for the teaser and **2200 px** wide for the data-composition chart.
- Any aspect ratio works: the figure is shown with `object-fit: contain`, centred in the slot. Tested with 2:1, 16:9, 1:1, 3:1 (teaser) and 16:9, 1:1, 4:3, 3:4 (data mix) in all four formats; the layout is unchanged.
- To match the slot to a figure exactly, change the ratio in `poster.css`:
  `.slot[data-slot="teaser"] { aspect-ratio: 2.2 / 1; }` and `.slot[data-slot="data_mix"] { aspect-ratio: 4 / 3; }`
  (and the label in `SLOTS` in `render.py`). Column 01 has about 2.1 cm of spare height and column 02 about 2.4 cm, so the teaser slot can grow as tall as about 1.9 : 1 and the data-composition slot about 1.15 : 1 at the current widths; `render.py` reports the free height per column after each build and flags overflow.

## Editing

- **Text**: edit `poster.html` directly. Everything outside the `GEN:` comment markers is hand-written copy.
- **Generated blocks** (overwritten on every build):

  | Block in `poster.html` | Source |
  |---|---|
  | `GEN:qr`, `GEN:links` | `config.json` |
  | `GEN:tiles`, `GEN:table`, `GEN:leaders` | `charts.py` (`gains_tiles`, `id_table`, `leaders_html`) |
  | `GEN:chart-*` (method, ff, toolathlon, h2h, ood, apex, toolcalls, waterfall) | `charts.py` |
  | `GEN:slot-teaser`, `GEN:slot-data_mix` | `figures/` |

- **Links / QR codes**: edit `config.json`. The QR codes come from `../shared/qr/` while a URL matches `data.json`; a changed URL gets a fresh QR code (segno). Setting `"paper"` to the arXiv URL adds a fourth QR code ("Paper") to the header and a line to the release panel.
- **Venue tag**: `<span class="venue">NeurIPS 2026</span>` in the header of `poster.html`.
- **Table columns**: `TABLE_COLS` in `charts.py` (column widths: `.idt col.c-*` in `poster.css`). Best and second-best shading is computed among the seven models below 400B, as in the paper.
- **Layout**: column widths are CSS variables at the top of `poster.css` (`--col-why`, `--col-how`, `--col-gains`, `--col-limits`).
- **Fonts**: the browser view uses `../shared/fonts/fonts.css`. For print, `fontkit.py` instances the same variable fonts at the weights in use (`build/fonts/`), so Chromium embeds them as TrueType subsets rather than Type 3 glyphs. To use a new weight, add it to `NEEDED` in `fontkit.py`.
- **Page size**: Chromium rounds the page box to 3969.12 × 2550.96 pt; `render.py` places that page, unchanged, on an exact 140 × 90 cm MediaBox (3968.50 × 2551.18 pt, scale 0.99984 × 1.00009).

## Files

| File | Purpose |
|---|---|
| `poster.html` | the poster page (copy + GEN blocks) |
| `poster.css` | layout and type (`@page { size: 140cm 90cm; margin: 0 }`) |
| `charts.py` | SVG charts, table, tiles, ablation leaders, all from `data.json` |
| `fontkit.py` | static font instances for print + text measurement for chart layout |
| `render.py` | build, print, rasterize, check |
| `config.json` | links and contact line |
| `figures/` | drop-in teaser and data-composition figures |
| `build/` | intermediate files (print page, raw Chromium PDF, font instances, converted figures) |
| `out/` | deliverables |

## Type scale (as printed)

Title 128 pt (Newsreader) · section heads 54–56 pt · finding claims 37–39 pt · hero numbers 70–92 pt · body 25–30 pt (Inter) · chart labels and captions 21–25 pt. Smallest text on the poster: 21 pt.
