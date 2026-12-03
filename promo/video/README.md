# ZGCM-1.5 intro video

Narrated 2:39 intro for *ZGCM-1.5-27B: A Fully Open Study of the Gains and Limits of Benchmaxxing in Post-Training*.
Every frame is rendered from HTML/SVG by a deterministic engine, so the whole video rebuilds from source with one command.

## Outputs (`out/`)

| File | What |
|---|---|
| `ZGCM-1.5_intro.mp4` | 1920×1080, 30 fps, H.264 High (CRF 18, yuv420p, BT.709, faststart), AAC 48 kHz stereo 192 kb/s |
| `ZGCM-1.5_intro_720p.mp4` | 1280×720 web version (CRF 24, preset veryslow, AAC 128 kb/s) for the project page |
| `ZGCM-1.5_intro.srt` / `.vtt` | captions, one cue per caption chunk, timed from the narration |
| `poster.jpg` | 1920×1080 title card without captions, for `<video poster>` |
| `storyboard.png` | contact sheet of the final MP4, one frame every 3 s |

Web embed: `<video src="ZGCM-1.5_intro_720p.mp4" poster="poster.jpg" controls playsinline preload="metadata"><track kind="captions" src="ZGCM-1.5_intro.vtt" srclang="en" label="English" default></video>`

## Rebuild

```bash
cd video
./build.sh            # narration (cached) -> timeline + captions -> music -> mix/master -> render -> poster + storyboard
./build.sh preview    # same audio steps, then a 4 fps preview at build/preview.mp4 (about 15 s)
./build.sh audio      # audio only (narration, music, mix)
```

Requirements: Python 3.10+ with `../requirements.txt` installed (edge-tts, numpy, scipy, Pillow, Playwright with Chromium; set `PY=/path/to/python` if it is not `python3`) and
ffmpeg 7 with libx264 (path set in `tools/common.py`; override with `FFMPEG=/path/to/ffmpeg`). TTS needs network
access. The full render takes about 7 minutes on this machine: 4 parallel Chromium workers
(`WORKERS` in `tools/render.py`) write lossless segments, which are concatenated and encoded once. Progress logs go to
`build/render_final_*.log`.

## Pipeline

| Step | Tool | Output |
|---|---|---|
| 1. Script | `script.json` (edit by hand) | scenes → lines (caption text, spoken text, highlights, beat marks) |
| 2. Narration | `tools/tts.py` | `audio/lines/<id>.wav/.json`: one edge-tts call per line, silence-trimmed, word timings. Re-synthesizes only lines whose spoken text / voice / rate changed |
| 3. Timeline | `tools/timeline.py` | `build/timeline.json`, `web/timeline.js`, `audio/narration.wav`, `out/*.srt/.vtt` |
| 4. Data | `tools/gen_web_assets.py` | `web/data.js` (straight copy of `shared/data.json`), `web/brand.js` (mark paths) |
| 5. Music | `tools/music.py` | `audio/music.wav` (synthesized, seeded, chords follow the scene windows) |
| 6. Mix | `tools/mix.py` | `audio/mix_premaster.wav`, `audio/mix_master.wav` (−16 LUFS, ≤ −1.5 dBTP) |
| 7. Render | `tools/render.py final` | `build/master_rgb.mkv` (lossless RGB) → both MP4s (one RGB→BT.709 conversion) |
| 8. Stills | `tools/capture.py poster`, `tools/storyboard.py` | `out/poster.jpg`, `out/storyboard.png` |

Audio stems stay in `audio/` so the mix can be redone without touching the video: change `MUSIC_REL` (music level
relative to the voice, default −18 dB), `DUCK_DB` (extra dip under speech, −5 dB) or `SWELL_DB` (lift in long pauses,
+4 dB) in `tools/mix.py`, run `./build.sh audio`, then `python tools/render.py encode` to re-mux without re-rendering frames.

## Editing the script, voice and timing

`script.json` drives everything. Per line:

- `caption`: burned-in caption and SRT text (proper names, numerals: "48.37", "2.6×").
- `tts`: what the voice says, spelled for pronunciation ("Z-G-C-M one point five", "Deep S-W-E", "bench-maxing", "Kwen" for Qwen).
- `|` splits a long line into two caption chunks; use the same number of `|` in `caption` and `tts`.
- `highlight`: caption phrases drawn in the accent blue; prefix `!` for amber (limits, costs, declines).
- `marks`: `{name: substring of tts}`. The start time of that word becomes the beat `lineid.name`; scenes key every reveal to these beats (`E.M("s1.skill")`), so animations stay in sync when wording or voice changes.
- `pause_before` / `pause_after`: extra silence around a line (s). `nocap: true` hides the burned-in caption (the SRT keeps it) for lines whose text is already the visual (the central question, the end card).

Global timing keys: `lead_in` (silence before the first word), `gap_line` (between lines of a scene), `gap_scene`
(between scenes), `tail` (hold after the last word). Each scene starts 0.55 s before its first word and ends where the
next one starts; transitions are 0.7 s.

Voice: `voice` (`en-US-AndrewMultilingualNeural`), `rate` (−2%), `pitch`. After any change run `./build.sh`; only changed
lines are re-synthesized (`python tools/tts.py --force` redoes all). Check durations in the `tools/timeline.py` printout;
the target length is 2:00–2:30.

## Visuals

`web/index.html` loads `shared/fonts/fonts.css` and the dark palette in `website/assets/css/tokens.css`, then:

- `web/engine.js`: easing, tween helpers, DOM/SVG helpers, number count-ups, palette, seeded PRNG.
- `web/kit.js`: brand mark draw-on, wordmark, seals, the agent-trace card.
- `web/stage.js`: seeded star field, galactic dust and twinkling stars, scene containers and transitions, kicker/title/rule chrome, captions,
  `window.seek(t)` and `window.READY` (fonts and images decoded before any capture).
- `web/scenes/*.js`: one module per scene (`build()` once, `update(t)` per frame). Scene order comes from `script.json`.

The closing scene follows the team from pretraining ZGCM-1 to post-training ZGCM-1.5. The two mascots appear in that order before the three RSI loops lead toward GPT Astra. The first portrait is cropped from the [official ZGCM-1 artwork](https://github.com/zgcagi/ZGCM-1/blob/9733fc2f8b401ff4a7241e875eaf064b0ae6f25f/assets/zgcm1-logo.png).
The white Blossom comes from the [OpenAI brand assets](https://cdn.openai.com/brand/openai-logos.zip).
The nine Chinese glyphs are embedded in `shared/fonts/noto-serif-sc-poem.woff2` with the Noto Serif SC OFL license alongside.

Every property is a pure function of `t`: no CSS transitions, no timers, no `Date.now()`. To scrub in a browser, open
`web/index.html?dev` (served as a file URL) and use the slider or the space bar.

Every number on screen is read from `shared/data.json` at render time (`web/data.js` is regenerated on each build).
If the data changes, rebuild; no scene hard-codes a result. Links on the release and end cards come from
`data.json → meta.links`.

## QA helpers

- `python tools/qa_sheets.py build/qa 1.0` writes 640×360 contact sheets of every second for review.
- `python tools/capture.py stills build/st 12.5 40.2` writes full-resolution PNGs at given times.
- `python tools/audio_check.py audio/music.wav` reports peak, DC, band energy, envelope jumps and click candidates.
