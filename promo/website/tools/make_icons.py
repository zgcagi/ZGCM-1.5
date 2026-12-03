#!/usr/bin/env python3
"""Render the favicon set and the 1200x630 social card for the project page.

    cd website
    python3 tools/make_icons.py

Writes assets/img/favicon.svg, favicon-32.png, apple-touch-icon.png and
social-card.png. Every number on the social card comes from assets/js/data.js
(window.ZGCM_DATA), so it follows shared/data.json.
"""
import json
import re
from pathlib import Path

from playwright.sync_api import sync_playwright

SITE = Path(__file__).resolve().parent.parent
IMG = SITE / "assets" / "img"


def load_data():
    js = (SITE / "assets" / "js" / "data.js").read_text(encoding="utf-8")
    payload = js[js.index("{"): js.rindex("}") + 1]
    return json.loads(payload)


def mark_inner(svg_text):
    """Return the drawable children of mark.svg (everything inside <svg>)."""
    return re.search(r"<svg[^>]*>(.*)</svg>", svg_text, flags=re.S).group(1)


def favicon_svg():
    inner = mark_inner((IMG / "mark.svg").read_text(encoding="utf-8"))
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
        '<defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0" stop-color="#1B2945"/><stop offset="1" stop-color="#131D33"/>'
        "</linearGradient></defs>"
        '<rect width="100" height="100" rx="22" fill="url(#bg)"/>'
        f'<g transform="translate(9 11) scale(.8)">{inner}</g>'
        "</svg>"
    )


def social_html(d):
    rows = {r["benchmark"]: r for r in d["in_distribution"]["rows"]}
    deep = rows["DeepSWE v1.1"]["scores"]
    gdp = rows["GDPval-AA v2"]["scores"]
    der = d["in_distribution"]["derived"]
    speed = d["sft_speedup"]["projected_final"]["speedup"]
    fonts = (SITE / "assets" / "fonts" / "fonts.css").resolve().as_uri()
    tokens = (SITE / "assets" / "css" / "tokens.css").resolve().as_uri()
    mark = (IMG / "mark.svg").resolve().as_uri()
    seal_a = (IMG / "zgca-seal-disc.png").resolve().as_uri()
    seal_b = (IMG / "zgcai-seal-disc.png").resolve().as_uri()
    stats = [
        (f'{der["improves_over_base_on"]}<small>/{der["settings"]}</small>', "targeted settings improved"),
        (f'{deep["zgcm"]:.2f}', f'DeepSWE, from {deep["qwen"]:.2f}'),
        (f'{gdp["zgcm"]}<small> Elo</small>', f'GDPval-AA v2, from {gdp["qwen"]}'),
        (f"{speed:.2f}<small>×</small>", "faster joint SFT"),
        (f'{d["mxfp4"]["inference_speedup"]:.2f}<small>×</small>', "faster inference, MXFP4"),
    ]
    stat_html = "".join(f'<div class="s"><b>{v}</b><span>{k}</span></div>' for v, k in stats)
    return f"""<!doctype html><html><head><meta charset="utf-8">
<link rel="stylesheet" href="{fonts}"><link rel="stylesheet" href="{tokens}">
<style>
html,body{{margin:0;width:1200px;height:630px;overflow:hidden}}
body{{background:radial-gradient(900px 520px at 88% 8%,#2C3B66 0%,rgba(44,59,102,0) 60%),
      linear-gradient(135deg,#1B2945 0%,#131D33 70%);color:#fff;font-family:var(--zg-sans);
      position:relative}}
.grid{{position:absolute;inset:0;background-image:linear-gradient(rgba(255,255,255,.035) 1px,transparent 1px),
      linear-gradient(90deg,rgba(255,255,255,.035) 1px,transparent 1px);background-size:48px 48px}}
.wrap{{position:absolute;inset:64px 72px 56px 72px;display:flex;flex-direction:column}}
.top{{display:flex;align-items:center;gap:14px;font-size:22px;font-weight:700;letter-spacing:-.02em}}
.top img{{width:40px;height:40px}} .top span{{font-weight:400;color:#B6D4E6}}
.kick{{margin-left:auto;font-size:15px;font-weight:500;color:#C9D3E3;border:1px solid rgba(255,255,255,.22);
      border-radius:999px;padding:7px 14px;letter-spacing:.01em}}
h1{{font-family:var(--zg-serif);font-weight:500;font-size:86px;line-height:1;letter-spacing:-.025em;margin:46px 0 14px}}
h2{{font-family:var(--zg-serif);font-weight:400;font-size:38px;line-height:1.18;letter-spacing:-.01em;margin:0;color:#E8EDF5;max-width:900px}}
h2 em{{color:#B6D4E6}}
.stats{{display:flex;gap:0;margin-top:auto;border-top:1px solid rgba(255,255,255,.16);padding-top:22px}}
.s{{flex:1;padding-right:18px}} .s+.s{{padding-left:20px;border-left:1px solid rgba(255,255,255,.12)}}
.s b{{display:block;font-family:var(--zg-serif);font-weight:500;font-size:40px;letter-spacing:-.02em;line-height:1}}
.s b small{{font-size:22px;color:#B6D4E6;font-weight:400;margin-left:2px}}
.s span{{display:block;margin-top:8px;font-size:15px;color:#C9D3E3;line-height:1.3}}
.foot{{display:flex;align-items:center;gap:12px;margin-top:22px;font-size:16px;color:#C9D3E3}}
.foot img{{width:30px;height:30px}} .foot b{{color:#fff;font-weight:600}}
</style></head><body><div class="grid"></div><div class="wrap">
<div class="top"><img src="{mark}" alt=""><div>ZGCM<span>-1.5</span></div>
<div class="kick">Fully open · post-trained from {d["meta"]["base_model"]}</div></div>
<h1>ZGCM-1.5-27B</h1>
<h2>A fully open study of the <em>gains and limits</em> of benchmaxxing in post-training</h2>
<div class="stats">{stat_html}</div>
<div class="foot"><img src="{seal_a}" alt=""><img src="{seal_b}" alt="">
<div><b>ZGCM Team</b> · Zhongguancun Academy · Zhongguancun Institute of Artificial Intelligence</div></div>
</div></body></html>"""


def main():
    d = load_data()
    fav = favicon_svg()
    (IMG / "favicon.svg").write_text(fav, encoding="utf-8")
    tmp = SITE / "tools" / "_social.html"
    tmp.write_text(social_html(d), encoding="utf-8")
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 1200, "height": 630})
        pg.goto(tmp.resolve().as_uri(), wait_until="load")
        pg.evaluate("document.fonts.ready")
        pg.wait_for_timeout(500)
        pg.screenshot(path=str(IMG / "social-card.png"))
        for size, name in ((32, "favicon-32.png"), (180, "apple-touch-icon.png")):
            ip = b.new_page(viewport={"width": size, "height": size})
            ip.set_content(f'<html><body style="margin:0;background:transparent">{fav.replace("<svg ", f"<svg width={size} height={size} ", 1)}</body></html>')
            ip.screenshot(path=str(IMG / name), omit_background=True)
            ip.close()
        b.close()
    tmp.unlink()
    for n in ("favicon.svg", "favicon-32.png", "apple-touch-icon.png", "social-card.png"):
        print("wrote", IMG / n)


if __name__ == "__main__":
    main()
