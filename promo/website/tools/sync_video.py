#!/usr/bin/env python3
"""Copy the intro video's web outputs from ../video/out into assets/video.

    cd website
    python3 tools/sync_video.py

Source (built by ../video)            ->  destination (read by the page)
  out/ZGCM-1.5_intro_720p.mp4         ->  assets/video/zgcm15_intro.mp4
  out/ZGCM-1.5_intro.vtt              ->  assets/video/zgcm15_intro.vtt
  out/poster.jpg (title card)         ->  assets/video/zgcm15_intro_poster.jpg (1920 px, progressive JPEG)

Run it again whenever the video is re-rendered. The HTML and player config receive a new
cache key whenever a published media file changes. The 1080p master stays in ../video/out.
"""
import hashlib
import re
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


def versioned_path(asset: Path) -> tuple[str, str]:
    path = asset.relative_to(SITE).as_posix()
    digest = hashlib.sha256(asset.read_bytes()).hexdigest()[:12]
    return path, f"{path}?v={digest}"


def refresh_references(target: Path, paths: dict[str, str]) -> None:
    old = target.read_text(encoding="utf-8")
    new = old
    for path, versioned in paths.items():
        # Match the default path or one of our earlier hashes, preserving custom URLs.
        pattern = r"""(["'])""" + re.escape(path) + r"""(?:\?v=[0-9a-f]+)?\1"""
        new = re.sub(pattern, lambda m: m[1] + versioned + m[1], new)
    if new != old:
        target.write_text(new, encoding="utf-8")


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
    assets = [DST / dst for _, dst in PAIRS] + [out]
    references = dict(versioned_path(asset) for asset in assets)
    config = SITE / "assets/js/site.config.js"
    refresh_references(config, references)
    name, url = versioned_path(config)
    references[name] = url
    refresh_references(SITE / "index.html", references)
    return 0


if __name__ == "__main__":
    sys.exit(main())
