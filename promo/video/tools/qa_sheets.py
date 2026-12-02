#!/usr/bin/env python3
"""QA sheets: capture full-res frames at the given step and tile them 3 x 4 (640x360 tiles) per sheet.
usage: python tools/qa_sheets.py OUTDIR STEP [T_FROM T_TO]"""
import asyncio, io, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from capture import open_page, shot  # noqa: E402


async def run(outdir, step, a, b):
    from playwright.async_api import async_playwright
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    async with async_playwright() as pw:
        br, pg, info, err = await open_page(pw)
        b = min(b, info["duration"])
        times, t = [], a
        while t <= b + 1e-6:
            times.append(round(t, 2)); t += step
        frames = []
        for t in times:
            frames.append((t, Image.open(io.BytesIO(await shot(pg, t, "jpeg"))).convert("RGB")))
        await br.close()
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 20)
    except Exception:
        font = None
    tw, th, per = 640, 360, 12
    for s in range(0, len(frames), per):
        chunk = frames[s:s + per]
        S = Image.new("RGB", (3 * tw + 4 * 6, 4 * th + 5 * 6), "white")
        d = ImageDraw.Draw(S)
        for i, (t, im) in enumerate(chunk):
            x, y = 6 + (i % 3) * (tw + 6), 6 + (i // 3) * (th + 6)
            S.paste(im.resize((tw, th), Image.LANCZOS), (x, y))
            d.rectangle([x, y, x + 86, y + 26], fill=(255, 255, 255))
            d.text((x + 6, y + 3), f"{t:.2f}", fill=(200, 0, 0), font=font)
        S.save(out / f"qa_{s // per:02d}.png")
    print(f"{len(frames)} frames -> {out}")


if __name__ == "__main__":
    a = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    b = float(sys.argv[4]) if len(sys.argv) > 4 else 1e9
    asyncio.run(run(sys.argv[1], float(sys.argv[2]), a, b))
