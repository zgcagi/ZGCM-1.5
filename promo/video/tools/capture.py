#!/usr/bin/env python3
"""Capture frames of web/index.html with Playwright.

Modes
  stills : python tools/capture.py stills OUTDIR t1 t2 ...      -> OUTDIR/f_<t>.png (full res PNG)
  sheet  : python tools/capture.py sheet OUT.png STEP [W]        -> contact sheet, one frame every STEP s
  video  : python tools/capture.py video OUT.mkv FPS [--from A --to B] [--jpeg]
           pipes frames into ffmpeg (lossless RGB x264 intermediate; --jpeg pipes JPEG frames for quick previews)
"""
import asyncio, json, subprocess, sys, time, io
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, FF, W, H  # noqa: E402

PAGE = (ROOT / "web" / "index.html").resolve().as_uri()


async def open_page(pw):
    b = await pw.chromium.launch(args=["--force-color-profile=srgb", "--disable-lcd-text", "--font-render-hinting=none"])
    pg = await b.new_page(viewport={"width": W, "height": H}, device_scale_factor=1)
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.on("console", lambda m: errors.append("console: " + m.text) if m.type == "error" else None)
    await pg.goto(PAGE)
    info = await pg.evaluate("window.READY")
    if errors:
        print("PAGE ERRORS:", *errors, sep="\n  ")
    return b, pg, info, errors


async def shot(pg, t, fmt="png"):
    await pg.evaluate(f"window.seek({t:.6f})")
    if fmt == "png":
        return await pg.screenshot(type="png", clip={"x": 0, "y": 0, "width": W, "height": H})
    return await pg.screenshot(type="jpeg", quality=95, clip={"x": 0, "y": 0, "width": W, "height": H})


async def stills(outdir, times):
    from playwright.async_api import async_playwright
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    async with async_playwright() as pw:
        b, pg, info, err = await open_page(pw)
        for t in times:
            (out / f"f_{t:07.2f}.png").write_bytes(await shot(pg, t))
        await b.close()
    print("stills ->", out, info)


async def sheet(outpng, step, width=640):
    from playwright.async_api import async_playwright
    from PIL import Image, ImageDraw, ImageFont
    async with async_playwright() as pw:
        b, pg, info, err = await open_page(pw)
        dur = info["duration"]
        times = [round(step / 2 + i * step, 2) for i in range(int(dur / step))]
        tiles = []
        for t in times:
            im = Image.open(io.BytesIO(await shot(pg, t, "jpeg"))).convert("RGB")
            tiles.append((t, im.resize((width, width * 9 // 16), Image.LANCZOS)))
        await b.close()
    cols = 4
    tw, th = width, width * 9 // 16
    pad, lab = 8, 22
    rows = (len(tiles) + cols - 1) // cols
    S = Image.new("RGB", (cols * (tw + pad) + pad, rows * (th + lab + pad) + pad), "white")
    d = ImageDraw.Draw(S)
    try:
        f = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 16)
    except Exception:
        f = None
    for i, (t, im) in enumerate(tiles):
        x = pad + (i % cols) * (tw + pad); y = pad + (i // cols) * (th + lab + pad)
        d.text((x, y + 2), f"t={t:.1f}s", fill=(60, 60, 60), font=f)
        S.paste(im, (x, y + lab))
    S.save(outpng)
    print("sheet ->", outpng, len(tiles), "frames")


async def video(outfile, fps, t_from=0.0, t_to=None, jpeg=False, log=None):
    from playwright.async_api import async_playwright
    async with async_playwright() as pw:
        b, pg, info, err = await open_page(pw)
        dur = info["duration"]
        t_to = dur if t_to is None else min(t_to, dur)
        n0, n1 = int(round(t_from * fps)), int(round(t_to * fps))
        # lossless RGB master: the only RGB->YUV conversion happens once, in the final encode (BT.709, limited range)
        codec = ["-c:v", "libx264rgb", "-preset", "ultrafast", "-qp", "0", "-pix_fmt", "rgb24"]
        cmd = [FF, "-v", "error", "-y", "-f", "image2pipe", "-framerate", str(fps),
               "-c:v", "mjpeg" if jpeg else "png", "-i", "-", *codec, str(outfile)]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        t0 = time.time()
        for n in range(n0, n1):
            p.stdin.write(await shot(pg, n / fps, "jpeg" if jpeg else "png"))
            if log and (n - n0) % 30 == 0:
                el = time.time() - t0
                done = n - n0 + 1
                Path(log).write_text(f"{outfile}: frame {done}/{n1 - n0} ({el:.0f}s, {el / done:.3f}s/frame)\n")
        p.stdin.close(); p.wait()
        await b.close()
    if log:
        Path(log).write_text(f"{outfile}: DONE {n1 - n0} frames in {time.time() - t0:.0f}s\n")
    print(f"video -> {outfile} frames {n0}..{n1}")


async def poster(outjpg):
    """Title card still without captions (for the web <video poster>)."""
    from playwright.async_api import async_playwright
    from PIL import Image
    tl = json.loads((ROOT / "build" / "timeline.json").read_text())
    sc = next(s for s in tl["scenes"] if s["id"] == "title")
    t = sc["t1"] - 0.5
    async with async_playwright() as pw:
        b, pg, info, err = await open_page(pw)
        await pg.evaluate("window.HIDE_CAPS = true")
        png = await shot(pg, t)
        await b.close()
    Image.open(io.BytesIO(png)).convert("RGB").save(outjpg, quality=92, optimize=True, progressive=True)
    print(f"poster -> {outjpg} (t={t:.2f}s)")


def main():
    mode = sys.argv[1]
    if mode == "poster":
        asyncio.run(poster(sys.argv[2]))
        return
    if mode == "stills":
        asyncio.run(stills(sys.argv[2], [float(x) for x in sys.argv[3:]]))
    elif mode == "sheet":
        asyncio.run(sheet(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 640))
    elif mode == "video":
        a = sys.argv[4:]
        g = lambda k, d: float(a[a.index(k) + 1]) if k in a else d
        log = a[a.index("--log") + 1] if "--log" in a else None
        asyncio.run(video(sys.argv[2], float(sys.argv[3]), g("--from", 0.0), g("--to", None), "--jpeg" in a, log))


if __name__ == "__main__":
    main()
