#!/usr/bin/env bash
# ZGCM-1.5 intro video: one-command rebuild.
#   ./build.sh            full pipeline (cached TTS) -> out/
#   ./build.sh preview    quick 4 fps preview -> build/preview.mp4
#   ./build.sh audio      narration + music + mix only (no video render)
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-python3}"   # a Python with ../requirements.txt installed
MODE="${1:-all}"

echo "== narration (edge-tts, cached per line)"
"$PY" tools/tts.py --prune
echo "== web data + timeline + captions"
"$PY" tools/gen_web_assets.py
"$PY" tools/timeline.py
echo "== music bed + mix/master"
"$PY" tools/music.py
"$PY" tools/mix.py
[ "$MODE" = "audio" ] && exit 0

if [ "$MODE" = "preview" ]; then
  "$PY" tools/render.py preview 4
  exit 0
fi

echo "== render 1080p30 + 720p (4 parallel Chromium workers; logs in build/render_final_*.log)"
"$PY" tools/render.py final
echo "== poster + storyboard"
"$PY" tools/capture.py poster out/poster.jpg
"$PY" tools/storyboard.py
echo "done: out/"
