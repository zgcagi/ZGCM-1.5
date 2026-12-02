#!/usr/bin/env python3
"""Copy the intro video's web outputs from ../video/out into assets/video.

    cd website
    python3 tools/sync_video.py

Source (built by ../video)            ->  destination (read by the page)
  out/ZGCM-1.5_intro_720p.mp4         ->  assets/video/zgcm15_intro.mp4
  out/ZGCM-1.5_intro.vtt              ->  assets/video/zgcm15_intro.vtt
  out/poster.jpg (title card)         ->  assets/video/zgcm15_intro_poster.jpg (1920 px, progressive JPEG)

Run it again whenever the video is re-rendered. The 1080p master stays in ../video/out.
"""
import shutil
import sys
from pathlib import Path

from PIL import Image

SITE = Path(__file__).resolve().parent.parent
SRC = SITE.parent / "video" / "out"
DST = SITE / "assets" / "video"

PAIRS = [
    ("ZGCM-1.5_intro_720p.mp4", "zgcm15_intro.mp4"),
    ("ZGCM-1.5_intro.vtt", "zgcm15_intro.vtt"),
]


def main() -> int:
    missing = [s for s, _ in PAIRS if not (SRC / s).exists()] + ([] if (SRC / "poster.jpg").exists() else ["poster.jpg"])
    if missing:
        print("missing in", SRC, ":", ", ".join(missing))
        return 1
    DST.mkdir(parents=True, exist_ok=True)
    for s, d in PAIRS:
        shutil.copy2(SRC / s, DST / d)
        print(f"{s:28s} -> assets/video/{d}  ({(DST / d).stat().st_size / 1e6:.1f} MB)")
    im = Image.open(SRC / "poster.jpg").convert("RGB")
    if im.width > 1920:
        im = im.resize((1920, round(im.height * 1920 / im.width)), Image.LANCZOS)
    out = DST / "zgcm15_intro_poster.jpg"
    im.save(out, "JPEG", quality=86, optimize=True, progressive=True)
    print(f"{'poster.jpg':28s} -> assets/video/{out.name}  ({out.stat().st_size / 1e3:.0f} KB, {im.width}x{im.height})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
