#!/usr/bin/env python3
"""Build the ZGCM-1.5-27B NeurIPS 2026 poster.

    python render.py            # fill figure slots, draw charts, print PDF, rasterize previews

Steps
  1. Figure slots: figures/teaser.(pdf|svg|png|jpg) and figures/data_mix.(pdf|svg|png|jpg)
     are detected (PDF is converted to SVG with PyMuPDF); otherwise a placeholder is shown.
  2. Charts, table, tiles, QR codes and links are generated from ../shared/data.json and
     config.json and written into the GEN blocks of poster.html (charts are drawn at the
     exact width each slot measures in the browser).
  3. Chromium (Playwright) prints out/ZGCM-1.5_NeurIPS2026_poster.pdf: one 140 x 90 cm page,
     vector text, fonts embedded (static instances of the shared fonts, see fontkit.py).
  4. PyMuPDF rasterizes out/poster_preview.png (~5600 px) and out/poster_thumb.png (~1400 px).
  5. Checks: page size/count, embedded fonts, column overflow, numbers traceable to data.json.
"""
import hashlib
import json
import re
import sys
from decimal import Decimal
from pathlib import Path

import pymupdf
from playwright.sync_api import sync_playwright

import charts
import fontkit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SHARED = ROOT / "shared"
FIG = HERE / "figures"
BUILD = HERE / "build"
OUT = HERE / "out"
HTML = HERE / "poster.html"
PDF = OUT / "ZGCM-1.5_NeurIPS2026_poster.pdf"
PX_PER_CM = 96 / 2.54
PT_PER_PX = 0.75

DATA = json.loads((SHARED / "data.json").read_text())
CONFIG = json.loads((HERE / "config.json").read_text())
SLOTS = {"teaser": ("Teaser figure", "1.86 : 1"), "data_mix": ("Training data composition", "2.52 : 1")}
EXTS = ["pdf", "svg", "png", "jpg", "jpeg"]
SLOT_SIZES = {}


# ------------------------------------------------------------------ GEN blocks
def set_block(html, name, content):
    pat = re.compile(r"(<!-- GEN:%s -->)(.*?)(<!-- /GEN:%s -->)" % (re.escape(name), re.escape(name)), re.S)
    if not pat.search(html):
        raise SystemExit(f"GEN block '{name}' missing in poster.html")
    return pat.sub(lambda m: m.group(1) + content + m.group(3), html)


# ------------------------------------------------------------------ figure slots
def find_figure(stem):
    for ext in EXTS:
        p = FIG / f"{stem}.{ext}"
        if p.exists():
            return p
    return None


_MASK_RE = re.compile(
    r'<mask id="(?P<id>[^"]+)">\s*<g transform="(?P<tf>[^"]+)">\s*'
    r'<image id="[^"]*" width="(?P<w>\d+)" height="(?P<h>\d+)" xlink:href="data:image/png;base64,(?P<b64>[^"]+)"/>\s*'
    r'</g>\s*</mask>')
_USE_RE = re.compile(
    r'<g mask="url\(#(?P<id>[^)]+)\)">(?P<pre>\s*<g transform="(?P<tf>[^"]+)">\s*'
    r'<image id="[^"]*" width="(?P<w>\d+)" height="(?P<h>\d+)" xlink:href=")'
    r'data:image/(?P<fmt>jpeg|png);base64,(?P<b64>[^"]+)"')


def merge_masked_images(svg):
    """PyMuPDF writes a PDF image with a soft mask as an SVG <mask> (grayscale image) applied to a
    JPEG/PNG. Chromium shows that on screen, but its printed PDF loses the transparency (white box in
    PyMuPDF, black box in macOS Quartz). Bake each such mask into one RGBA PNG and drop the <mask>."""
    import base64, io
    from PIL import Image

    def decode(b64):
        return Image.open(io.BytesIO(base64.b64decode(re.sub(r"\s+", "", b64))))

    masks = {m["id"]: m for m in _MASK_RE.finditer(svg)}

    def repl(u):
        m = masks.get(u["id"])
        if m is None or m["tf"] != u["tf"]:
            return u.group(0)
        rgb = decode(u["b64"]).convert("RGB")
        alpha = decode(m["b64"]).convert("L")
        if alpha.size != rgb.size:
            alpha = alpha.resize(rgb.size, Image.LANCZOS)
        rgb.putalpha(alpha)
        buf = io.BytesIO()
        rgb.save(buf, "PNG", optimize=True)
        return "<g>" + u["pre"] + "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode() + '"'

    out = _USE_RE.sub(repl, svg)
    used = set(re.findall(r'mask="url\(#([^)]+)\)"', out))
    return _MASK_RE.sub(lambda m: m.group(0) if m["id"] in used else "", out)


def prepare_figure(stem):
    """returns (src relative to poster/, aspect) or (None, None)"""
    p = find_figure(stem)
    stale = BUILD / f"{stem}.svg"
    if (p is None or p.suffix.lower() != ".pdf") and stale.exists():
        stale.unlink()
    if p is None:
        return None, None
    if p.suffix.lower() == ".pdf":
        doc = pymupdf.open(p)
        page = doc[0]
        svg = merge_masked_images(page.get_svg_image(text_as_path=True))
        BUILD.mkdir(exist_ok=True)
        out = BUILD / f"{stem}.svg"
        out.write_text(svg)
        return out.relative_to(HERE).as_posix(), page.rect.width / page.rect.height
    if p.suffix.lower() == ".svg":
        txt = p.read_text(errors="ignore")
        m = re.search(r'viewBox="\s*[-\d.]+[ ,]+[-\d.]+[ ,]+([\d.]+)[ ,]+([\d.]+)', txt)
        asp = float(m.group(1)) / float(m.group(2)) if m else None
        return p.relative_to(HERE).as_posix(), asp
    from PIL import Image
    with Image.open(p) as im:
        return p.relative_to(HERE).as_posix(), im.width / im.height


PH_ICON = ('<svg viewBox="0 0 48 48" aria-hidden="true"><rect x="4" y="8" width="40" height="32" rx="4" fill="none" '
           'stroke="#244E78" stroke-width="2.6"/><circle cx="16" cy="19" r="4" fill="#8F86BE"/>'
           '<path d="M8 36 L19 26 L26 32 L32 25 L40 34 V36 Z" fill="#B6D4E6" stroke="#244E78" stroke-width="2" '
           'stroke-linejoin="round"/></svg>')


def slot_html(stem, size_cm, fig):
    label, aspect = SLOTS[stem]
    src, _ = fig
    if src:
        return f'<img src="{src}" alt="{label}">'
    w, h = size_cm
    return (f'<div class="ph">{PH_ICON}<div class="ph-title">{label}</div>'
            f'<div class="ph-size">{w:.1f} × {h:.1f} cm · {aspect}</div>'
            f'<div class="ph-file">figures/{stem}.(pdf|svg|png|jpg)</div></div>')


# ------------------------------------------------------------------ QR codes and links
QR_META = {"code": ("Code", "GitHub"), "model": ("Model", "Hugging Face"), "data": ("Data", "Hugging Face"),
           "paper": ("Report", "PDF")}


def qr_src(key, url):
    import segno
    if key == "paper":
        return segno.make(url, error="m", micro=False).svg_data_uri(border=0, dark="#17233f")
    shared = SHARED / "qr" / f"qr-{key}.svg"
    if shared.exists() and DATA["meta"]["links"].get(key) == url:
        return "../shared/qr/" + shared.name
    BUILD.mkdir(exist_ok=True)
    out = BUILD / f"qr-{key}.svg"
    segno.make(url, error="q").save(out, kind="svg", border=0, scale=10, dark="#17233f")
    return out.relative_to(HERE).as_posix()


def qr_html():
    parts = []
    for key in ("code", "model", "data", "paper"):
        url = CONFIG["links"].get(key)
        if not url:
            continue
        lab, sub = QR_META[key]
        parts.append(f'<a class="qr" href="{charts.esc(url)}"><div class="tile-qr"><img src="{qr_src(key, url)}" alt=""></div>'
                     f'<div class="ql">{lab}</div><div class="qs">{sub}</div></a>')
    return "".join(parts)


def links_html():
    rows = []
    for key in ("code", "model", "data", "paper"):
        url = CONFIG["links"].get(key)
        if url:
            label = "Read the technical report (PDF)" if key == "paper" else re.sub(r"^https?://", "", url)
            rows.append(f'<dt>{QR_META[key][0]}</dt><dd><a href="{charts.esc(url)}">{charts.esc(label)}</a></dd>')
    contact = CONFIG.get("contact")
    c = f'<p class="rel-contact">Contact: {charts.esc(contact)}</p>' if contact else ""
    return f'<dl class="rel-links">{"".join(rows)}</dl>{c}'


# ------------------------------------------------------------------ browser helpers
CHARTS = {
    "method": charts.method_diagram,
    "ff": charts.ff_chart,
    "toolathlon": charts.toolathlon_chart,
    "h2h": charts.h2h_chart,
    "ood": charts.ood_chart,
    "apex": charts.apex_chart,
    "toolcalls": charts.toolcalls_chart,
    "waterfall": charts.waterfall_chart,
}


def print_html(html, static_css):
    """the page Chromium prints: base href to poster/, static font instances in place of fonts.css"""
    base = f'<base href="{HERE.as_uri()}/">'
    html = html.replace("<head>", "<head>\n" + base, 1)
    html = html.replace('href="../shared/fonts/fonts.css"', f'href="{static_css.as_uri()}"', 1)
    return html


def open_page(browser, path):
    page = browser.new_page(viewport={"width": round(140 * PX_PER_CM), "height": round(90 * PX_PER_CM)})
    page.emulate_media(media="print")
    page.goto(path.as_uri(), wait_until="load")
    page.evaluate("document.fonts.ready")
    page.wait_for_timeout(400)
    return page


MEASURE_JS = """() => {
  const out = {charts: {}, slots: {}};
  document.querySelectorAll('.chart-mount').forEach(e => { out.charts[e.dataset.chart] = e.getBoundingClientRect().width; });
  document.querySelectorAll('.slot').forEach(e => { const r = e.getBoundingClientRect(); out.slots[e.dataset.slot] = [r.width, r.height]; });
  return out;
}"""

CHECK_JS = """() => {
  const cm = 96 / 2.54, res = {cols: [], wide: [], fonts: []};
  document.querySelectorAll('.body > .col').forEach(col => {
    const cb = col.getBoundingClientRect();
    let bottom = cb.top;
    for (const ch of col.children) bottom = Math.max(bottom, ch.getBoundingClientRect().bottom);
    let used = 0; const kids = [...col.children]; kids.forEach(ch => used += ch.getBoundingClientRect().height);
    const gap = parseFloat(getComputedStyle(col).rowGap);
    res.cols.push({col: col.classList[1], slack_cm: +((cb.height - used - gap * (kids.length - 1)) / cm).toFixed(2),
                   width_cm: +(cb.width / cm).toFixed(2), blocks: kids.map(ch => (ch.classList[0] || ch.tagName) + ' ' + (ch.getBoundingClientRect().height / cm).toFixed(1)).join(' | ')});
  });
  // anything sticking out of its column horizontally
  document.querySelectorAll('.body > .col *').forEach(el => {
    const col = el.closest('.col').getBoundingClientRect(), r = el.getBoundingClientRect();
    if (r.width && (r.right > col.right + 1.5 || r.left < col.left - 1.5)) {
      res.wide.push((el.className && el.className.baseVal !== undefined ? el.className.baseVal : el.className) + ' <' + el.tagName + '> ' + ((r.right - col.right) / cm).toFixed(2) + ' cm');
    }
  });
  const mm = document.querySelector('.mast-main').getBoundingClientRect(), ms = document.querySelector('.mast-side').getBoundingClientRect();
  const mast = document.querySelector('.mast').getBoundingClientRect();
  res.mast = {gap_cm: +((ms.left - mm.right) / cm).toFixed(2), main_h_cm: +(mm.height / cm).toFixed(2), band_h_cm: +(mast.height / cm).toFixed(2)};
  const t = document.querySelector('h1.title');
  res.title_lines = Math.round(t.getBoundingClientRect().height / parseFloat(getComputedStyle(t).lineHeight));
  for (const f of ['400 30pt Inter', '600 30pt Inter', '700 30pt Inter', '500 30pt Newsreader', 'italic 400 30pt Newsreader'])
    res.fonts.push(f + ': ' + document.fonts.check(f));
  return res;
}"""


# ------------------------------------------------------------------ number audit
NUM = re.compile(r"(?<![\w.])[−\-+]?\d[\d,]*(?:\.\d+)?")


def walk_numbers(o):
    if isinstance(o, dict):
        for v in o.values():
            yield from walk_numbers(v)
    elif isinstance(o, list):
        for v in o:
            yield from walk_numbers(v)
    elif isinstance(o, bool):
        return
    elif isinstance(o, (int, float)):
        yield Decimal(str(o))
    elif isinstance(o, str):
        for m in NUM.finditer(o):
            t = m.group(0).replace("−", "-").replace(",", "").lstrip("+")
            try:
                yield Decimal(t)
            except Exception:
                pass


def audit_numbers(text, extra=()):
    allowed = set()
    for e in extra:
        for d in walk_numbers(e):
            allowed |= {d, -d}
    for d in walk_numbers(DATA):
        allowed |= {d, -d, abs(d)}
    structural = {Decimal(i) for i in range(0, 21)} | {Decimal(2026)}
    tokens = []
    for line in text.splitlines():
        for m in NUM.finditer(line):
            tok = m.group(0)
            t = tok.replace("−", "-").replace(",", "").lstrip("+")
            try:
                d = Decimal(t)
            except Exception:
                continue
            exp = d.as_tuple().exponent
            q = Decimal(1).scaleb(exp if exp < 0 else 0)
            ok = d in structural or any(abs(a.quantize(q) - d) == 0 for a in allowed if True)
            if not ok:
                tokens.append((tok, line.strip()[:110]))
    return tokens


# ------------------------------------------------------------------ PDF
def exact_size_pdf(raw, dst_path):
    """Chromium quantizes the page box (3969.12 x 2550.96 pt for 140 x 90 cm). Place its page,
    content unchanged, on an exact 140 x 90 cm MediaBox (scale 0.99984 x 1.00009)."""
    src = pymupdf.open(raw)
    if src.page_count != 1:
        print(f"WARNING: Chromium produced {src.page_count} pages (content overflows the page)")
    W, H = 140 / 2.54 * 72, 90 / 2.54 * 72
    dst = pymupdf.open()
    pg = dst.new_page(width=W, height=H)
    pg.show_pdf_page(pg.rect, src, 0, keep_proportion=False)
    # show_pdf_page scales the artwork but omits the clickable resource links.
    scale = src[0].rect.torect(pg.rect)
    for link in src[0].get_links():
        if link["kind"] == pymupdf.LINK_URI:
            pg.insert_link({"kind": pymupdf.LINK_URI, "from": link["from"] * scale, "uri": link["uri"]})
    dst.set_metadata({
        "title": DATA["meta"]["title"],
        "author": DATA["meta"]["team"] + " · " + " · ".join(DATA["meta"]["affiliations"]),
        "subject": "NeurIPS 2026 poster, 140 x 90 cm",
        "creator": "poster/render.py (Chromium + PyMuPDF)",
    })
    dst.save(dst_path, garbage=4, deflate=True)


# ------------------------------------------------------------------ main
def main():
    OUT.mkdir(exist_ok=True)
    BUILD.mkdir(exist_ok=True)
    static_css = fontkit.build_static_fonts()
    figs = {stem: prepare_figure(stem) for stem in SLOTS}

    html = HTML.read_text()
    css_version = hashlib.sha256((HERE / "poster.css").read_bytes()).hexdigest()[:12]
    html = re.sub(r'href="poster\.css(?:\?v=[0-9a-f]+)?"', f'href="poster.css?v={css_version}"', html)
    html = set_block(html, "qr", qr_html())
    html = set_block(html, "links", links_html())
    html = set_block(html, "tiles", charts.gains_tiles())
    html = set_block(html, "table", charts.id_table())
    html = set_block(html, "leaders", charts.leaders_html())
    serving = DATA["mxfp4"]["serving"]
    two, one = serving["two_gpus"], serving["single_gpu"]
    html = set_block(html, "inference-speedup", f'{two["throughput_ratio"]:.2f}×')
    html = set_block(html, "serving-throughput",
                     f'{two["bf16_tok_s"]:,} → {two["w4a8_tok_s"]:,} tok/s<br>BF16 → W4A8<br>2 GPUs · {two["concurrent_requests"]} requests')
    html = set_block(html, "serving-memory",
                     f'On one {one["gpu_mem_gb"]} GB GPU, W4A8 reduces weight memory by {one["footprint_reduction_pct"]:.1f}% '
                     f'({one["bf16_footprint_gib"]:.2f} → {one["w4a8_footprint_gib"]:.2f} GiB).')
    for stem, fig in figs.items():  # slot state classes before measuring
        html = re.sub(r'(<div class="slot)( empty| filled)?(" data-slot="%s")' % stem,
                      lambda m: m.group(1) + (" filled" if fig[0] else " empty") + m.group(3), html)

    tmp = BUILD / "print.html"
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        # pass 1: measure chart widths and slot sizes
        tmp.write_text(print_html(html, static_css))
        page = open_page(browser, tmp)
        meas = page.evaluate(MEASURE_JS)
        page.close()
        for name, fn in CHARTS.items():
            w_pt = meas["charts"][name] * PT_PER_PX
            html = set_block(html, f"chart-{name}", fn(w_pt))
        for stem, fig in figs.items():
            w, h = (v / PX_PER_CM for v in meas["slots"][stem])
            SLOT_SIZES[stem] = (w, h)
            html = set_block(html, f"slot-{stem}", slot_html(stem, (w, h), fig))
        HTML.write_text(html)
        # pass 2: print
        tmp.write_text(print_html(html, static_css))
        page = open_page(browser, tmp)
        checks = page.evaluate(CHECK_JS)
        raw = BUILD / "chromium.pdf"
        page.pdf(path=str(raw), width="140cm", height="90cm", print_background=True, prefer_css_page_size=True)
        page.close()
        browser.close()
    exact_size_pdf(raw, PDF)

    # ---- PDF checks
    doc = pymupdf.open(PDF)
    p0 = doc[0]
    print(f"PDF  {PDF.relative_to(HERE)}  pages={doc.page_count}  size={p0.rect.width:.1f} x {p0.rect.height:.1f} pt "
          f"({p0.rect.width / 72 * 2.54:.2f} x {p0.rect.height / 72 * 2.54:.2f} cm)")
    fonts = sorted({(f[3], f[2]) for f in p0.get_fonts(full=True)})
    bad_fonts = [f for f in p0.get_fonts(full=True) if f[1] == "n/a" or f[2] == "Type3"]
    print("fonts:", ", ".join(f"{n.split('+')[-1]} ({t})" for n, t in fonts))
    if bad_fonts:
        print("WARNING: Type 3 / unembedded fonts:", bad_fonts)
    fallback = [n for n, t in fonts if not re.search(r"Inter|Newsreader|JetBrains|NotoSerifSC", n)]
    if fallback:
        print("WARNING: fallback system fonts in use:", fallback)
    imgs = p0.get_images(full=True)
    print(f"raster images: {len(imgs)}")

    # ---- layout checks
    for c in checks["cols"]:
        flag = "  <-- OVERFLOW" if c["slack_cm"] < 0 else ""
        print(f"column {c['col']:<12} width {c['width_cm']:5.2f} cm   spare height {c['slack_cm']:6.2f} cm{flag}\n        {c['blocks']}")
    print("masthead:", checks["mast"], " title lines:", checks["title_lines"])
    if checks["wide"]:
        print("WARNING elements wider than their column:", *checks["wide"][:12], sep="\n  ")
    print("fonts loaded:", "; ".join(checks["fonts"]))

    # ---- previews
    for name, px in (("poster_preview.png", 5600), ("poster_thumb.png", 1400)):
        z = px / p0.rect.width
        pix = p0.get_pixmap(matrix=pymupdf.Matrix(z, z), alpha=False)
        pix.save(OUT / name)
        print(f"PNG  out/{name}  {pix.width} x {pix.height}")

    # ---- numbers
    slot_labels = [f"{w:.1f} {h:.1f}" for w, h in SLOT_SIZES.values()]
    bad = audit_numbers(p0.get_text(), list(charts.STRUCT) + slot_labels)
    if bad:
        print(f"numbers not found in data.json ({len(bad)}):")
        for tok, ctx in bad:
            print(f"  {tok:>10} | {ctx}")
    else:
        print("numbers: every numeric token traces to data.json")
    for stem, (src, asp) in figs.items():
        print(f"slot {stem}: " + (f"{src} (aspect {asp:.3f})" if src else "placeholder"))


if __name__ == "__main__":
    sys.exit(main())
