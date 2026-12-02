#!/usr/bin/env python3
"""Contact sheet of the final video: one frame every STEP seconds (default 3), decoded from the MP4.
usage: python tools/storyboard.py [VIDEO] [OUT] [STEP]"""
import json, subprocess, sys, tempfile
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, FF  # noqa: E402


def main():
    video = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "out" / "ZGCM-1.5_intro.mp4"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "out" / "storyboard.png"
    step = float(sys.argv[3]) if len(sys.argv) > 3 else 3.0
    with tempfile.TemporaryDirectory() as td:
        dur = float(json.loads((ROOT / "build" / "timeline.json").read_text())["duration"])
        times, t = [], step / 2
        while t < dur:
            times.append(t); t += step
        for i, t in enumerate(times):  # frames at step/2, 3step/2, ... (exact seek per frame)
            subprocess.run([FF, "-v", "error", "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1",
                            "-vf", "scale=480:270:flags=lanczos", "-q:v", "2", str(Path(td) / f"f_{i:03d}.jpg")], check=True)
        frames = sorted(Path(td).glob("f_*.jpg"))
        cols, tw, th, pad, lab = 5, 480, 270, 10, 26
        rows = (len(frames) + cols - 1) // cols
        head = 70
        S = Image.new("RGB", (cols * (tw + pad) + pad, head + rows * (th + lab + pad) + pad), (246, 248, 251))
        d = ImageDraw.Draw(S)
        try:
            fb = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 28)
            fs = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 18)
        except Exception:
            fb = fs = None
        d.text((pad + 4, 18), f"ZGCM-1.5 intro · storyboard · one frame every {step:g} s", fill=(30, 42, 60), font=fb)
        for i, f in enumerate(frames):
            t = step / 2 + i * step
            x = pad + (i % cols) * (tw + pad)
            y = head + (i // cols) * (th + lab + pad)
            d.text((x + 2, y + 3), f"{int(t // 60)}:{t % 60:04.1f}", fill=(106, 116, 137), font=fs)
            S.paste(Image.open(f).convert("RGB"), (x, y + lab))
        S.save(out, optimize=True)
    print(f"storyboard -> {out} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
