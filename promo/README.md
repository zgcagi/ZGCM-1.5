# ZGCM-1.5-27B promo kit

Project page, narrated intro video and NeurIPS 2026 poster for
*ZGCM-1.5-27B: A Fully Open Study of the Gains and Limits of Benchmaxxing in Post-Training*.
All three read their numbers from `shared/data.json`, transcribed from the paper's tables.

| | Files | Details |
|---|---|---|
| **Project page** (live at https://zgcagi.github.io/ZGCM-1.5/) | `website/` | `website/README.md` |
| **Intro video** (2:30, narrated, burned-in captions) | `video/out/ZGCM-1.5_intro.mp4` (1080p), `video/out/ZGCM-1.5_intro_720p.mp4` (web), `.srt` / `.vtt` captions | `video/README.md` |
| **Poster** (140 × 90 cm, NeurIPS 2026 main conference) | `poster/out/ZGCM-1.5_NeurIPS2026_poster.pdf`, `poster/out/poster_preview.png` | `poster/README.md` |

## Teaser and training-data-composition figures

| | Teaser | Data composition | Then |
|---|---|---|---|
| Poster | `poster/figures/teaser.pdf` (or .svg/.png/.jpg), slot 29.0 × 15.3 cm, 1.9 : 1 | `poster/figures/data_mix.pdf` (or .svg/.png/.jpg), slot 32.3 × 12.8 cm, 2.52 : 1 | `cd poster && python3 render.py` |
| Page | `website/assets/img/teaser.png` (≥ 2400 px wide) | `website/assets/img/data_mix.png` (≥ 1400 px wide) | push to `main`; the page redeploys |

## Paper link

Once the arXiv listing is live: `PAPER_URL` in `website/assets/js/site.config.js` (Paper button, footer, BibTeX) and
`"paper"` in `poster/config.json` (adds a fourth QR code; re-render the poster).

## Rebuilding

`pip install -r requirements.txt && python -m playwright install chromium`, then follow each folder's README.
After a video re-render, `cd website && python3 tools/sync_video.py` copies the web encode, captions and poster frame
into the page. `python3 shared/audit_numbers.py website video poster` traces every visible number back to `data.json`.

`shared/` holds the common kit: `data.json`, `tokens.css` (poster and video palette; the page uses its own dark
edition in `website/assets/css/tokens.css`), fonts (Newsreader, Inter, JetBrains Mono; SIL Open Font License),
the mark, the two institutional seals and QR codes.
