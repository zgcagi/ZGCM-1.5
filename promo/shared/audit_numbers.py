"""Independent number audit for the ZGCM-1.5 promo kit.

Extracts every numeric token that a viewer can see in the deliverables
(rendered webpage text, video captions, poster text) and checks that each one
can be traced to shared/data.json or to a number in the paper's LaTeX source,
allowing for display rounding. Prints the untraceable ones with context.

Usage: python3 shared/audit_numbers.py [website|video|poster ...]   (run from promo/)
"""
import json, re, sys, glob
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NUM = re.compile(r"(?<![\w.])[−\-+]?\d[\d,]*(?:\.\d+)?")


def walk(o):
    if isinstance(o, dict):
        for v in o.values():
            yield from walk(v)
    elif isinstance(o, list):
        for v in o:
            yield from walk(v)
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        yield Decimal(str(o))
    elif isinstance(o, str):
        for m in NUM.finditer(o):
            d = to_dec(m.group(0))
            if d is not None:
                yield d


def to_dec(tok):
    t = tok.replace("−", "-").replace(",", "").lstrip("+")
    try:
        return Decimal(t)
    except Exception:
        return None


def allowed_set():
    vals = set()
    data = json.load(open(ROOT / "shared/data.json"))
    vals.update(walk(data))
    tex = glob.glob(str(ROOT / "paper/sec/*.tex")) + [str(p) for p in [ROOT / "paper/arXiv.tex"] if p.exists()]
    for f in tex:  # paper sources are optional (a local clone at promo/paper)
        txt = open(f, encoding="utf-8", errors="ignore").read()
        for m in NUM.finditer(txt):
            d = to_dec(m.group(0))
            if d is not None:
                vals.add(d)
    # derived values that deliverables legitimately compute
    extra = set()
    for v in list(vals):
        extra.add(abs(v))
        extra.add(-v)
    vals |= extra
    # ratio tool calls 129.69/49.36, speedup ratios etc.
    vals.add(Decimal("129.69") / Decimal("49.36"))
    # common structural integers (1..20, small counts, years, ranks, levels)
    vals |= {Decimal(i) for i in range(0, 21)}
    vals |= {Decimal(y) for y in (2025, 2026, 2027)}
    return vals


def traceable(tok, allowed):
    d = to_dec(tok)
    if d is None:
        return True
    places = -d.as_tuple().exponent if d.as_tuple().exponent < 0 else 0
    q = Decimal(1).scaleb(-places)
    for a in allowed:
        try:
            if a.quantize(q, rounding=ROUND_HALF_UP) == d:
                return True
        except Exception:
            continue
    return False


def rendered_text(html_path, width=1440):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": width, "height": 1000})
        pg.goto(Path(html_path).resolve().as_uri(), wait_until="load")
        pg.wait_for_timeout(1500)
        # include SVG text, aria labels and title tooltips
        txt = pg.evaluate("""() => {
          const parts = [document.body.innerText];
          // SVG labels one element at a time (textContent of <text>/<tspan> only), so adjacent
          // labels never fuse into one token; attribute text from aria-label / title / tooltips.
          document.querySelectorAll('svg text').forEach(e => parts.push(e.textContent || ''));
          document.querySelectorAll('[aria-label], [title], [data-tip], [data-tooltip]').forEach(e => {
            parts.push(e.getAttribute('aria-label')||''); parts.push(e.getAttribute('title')||'');
            parts.push(e.getAttribute('data-tip')||''); parts.push(e.getAttribute('data-tooltip')||'');
          });
          return parts.join('\\n');
        }""")
        b.close()
    return txt


def audit(name, text, allowed):
    bad = []
    for line in text.splitlines():
        for m in NUM.finditer(line):
            tok = m.group(0)
            if not traceable(tok, allowed):
                bad.append((tok, line.strip()[:160]))
    seen = set()
    print(f"\n=== {name}: {len(bad)} untraceable numeric tokens ===")
    for tok, ctx in bad:
        key = (tok, ctx)
        if key in seen:
            continue
        seen.add(key)
        print(f"  {tok:>10}  | {ctx}")


if __name__ == "__main__":
    targets = sys.argv[1:] or ["website", "video", "poster"]
    allowed = allowed_set()
    if "website" in targets and (ROOT / "website/index.html").exists():
        audit("website (rendered text)", rendered_text(ROOT / "website/index.html"), allowed)
    if "video" in targets:
        for srt in glob.glob(str(ROOT / "video/out/*.srt")):
            txt = "\n".join(l for l in open(srt).read().splitlines() if "-->" not in l and not l.strip().isdigit())
            audit(f"video captions {Path(srt).name}", txt, allowed)
        sj = ROOT / "video/script.json"
        if sj.exists():
            audit("video script.json (all strings)", json.dumps(json.load(open(sj)), ensure_ascii=False).replace("\\n", "\n").replace('", "', '"\n"'), allowed)
    if "poster" in targets and (ROOT / "poster/poster.html").exists():
        audit("poster (rendered text)", rendered_text(ROOT / "poster/poster.html", width=5291), allowed)
