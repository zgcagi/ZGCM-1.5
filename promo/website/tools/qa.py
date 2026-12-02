#!/usr/bin/env python3
"""Playwright QA for the ZGCM-1.5 project page.

    python tools/qa.py shots            # full-page + viewport slices at 1440 / 1024 / 390
    python tools/qa.py interact         # scripted interactions + state screenshots
    python tools/qa.py numbers          # every displayed table/binding value vs data.json
    python tools/qa.py all

Screenshots land in qa/screenshots/. Console errors and page errors are
collected for every run; expected 404s for not-yet-delivered media (teaser,
data_mix, intro video, poster) are reported separately.
"""
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

SITE = Path(__file__).resolve().parent.parent
OUT = SITE / "qa" / "screenshots"
URL = (SITE / "index.html").resolve().as_uri()
DATA = json.loads((SITE.parent / "shared" / "data.json").read_text(encoding="utf-8"))
EXPECTED_MISSING = ("teaser.png", "data_mix.png", "zgcm15_intro.mp4", "zgcm15_intro_poster.jpg", "zgcm15_intro.vtt")
SIZES = [(1440, 900), (1024, 768), (390, 844)]


def new_page(browser, w, h, reduced=False, dpr=1):
    ctx = browser.new_context(viewport={"width": w, "height": h}, device_scale_factor=dpr,
                              reduced_motion="reduce" if reduced else "no-preference")
    page = ctx.new_page()
    log = {"console": [], "pageerrors": [], "failed": []}
    page.on("console", lambda m: log["console"].append({"type": m.type, "text": m.text}))
    page.on("pageerror", lambda e: log["pageerrors"].append(str(e)))
    page.on("requestfailed", lambda r: log["failed"].append(r.url))
    return ctx, page, log


def settle(page):
    page.goto(URL, wait_until="load")
    page.evaluate("document.fonts.ready")
    page.wait_for_timeout(600)
    # reveal everything (IntersectionObserver reveals on scroll in real use)
    page.evaluate("document.querySelectorAll('.reveal').forEach(e => e.classList.add('is-in'))")
    page.wait_for_timeout(1400)


def classify(log):
    errs = [c for c in log["console"] if c["type"] == "error"]
    expected = [c for c in errs if any(x in c["text"] for x in EXPECTED_MISSING) or "ERR_FILE_NOT_FOUND" in c["text"]]
    unexpected = [c for c in errs if c not in expected]
    failed_expected = [u for u in log["failed"] if any(u.endswith(x) for x in EXPECTED_MISSING)]
    failed_other = [u for u in log["failed"] if u not in failed_expected]
    return {
        "unexpected_console_errors": unexpected,
        "expected_missing_media_errors": len(expected),
        "warnings": [c for c in log["console"] if c["type"] == "warning"],
        "page_errors": log["pageerrors"],
        "failed_requests_other": failed_other,
        "failed_requests_expected": sorted(set(Path(u).name for u in failed_expected)),
    }


def shots(browser, report, only=None):
    OUT.mkdir(parents=True, exist_ok=True)
    for w, h in SIZES:
        if only and w not in only:
            continue
        ctx, page, log = new_page(browser, w, h)
        settle(page)
        overflow = page.evaluate("""() => {
            const W = document.documentElement.clientWidth;
            const bad = [];
            document.querySelectorAll('body *').forEach(el => {
              const r = el.getBoundingClientRect();
              if (r.width && (r.right > W + 1 || r.left < -1)) {
                let p = el.parentElement, clipped = false;
                while (p) { const cs = getComputedStyle(p); if (['auto','scroll','hidden','clip'].includes(cs.overflowX)) { clipped = true; break; } p = p.parentElement; }
                if (!clipped) bad.push((el.className && el.className.baseVal !== undefined ? el.className.baseVal : el.className) + ' <' + el.tagName + '> ' + Math.round(r.left) + '..' + Math.round(r.right));
              }
            });
            return { scrollW: document.documentElement.scrollWidth, clientW: W, offenders: bad.slice(0, 25) };
        }""")
        full = OUT / f"full_{w}.png"
        page.screenshot(path=str(full), full_page=True)
        height = page.evaluate("document.documentElement.scrollHeight")
        n = 0
        y = 0
        while y < height:
            page.evaluate(f"window.scrollTo(0, {y})")
            page.wait_for_timeout(350)
            page.screenshot(path=str(OUT / f"slice_{w}_{n:02d}.png"))
            n += 1
            y += h - 60
        report[f"shots_{w}"] = {"full": str(full.relative_to(SITE)), "slices": n, "height": height,
                                 "overflow": overflow, **classify(log)}
        ctx.close()


def main():
    args = sys.argv[1:]
    only = [int(a[2:]) for a in args if a.startswith("w=")]
    modes = [a for a in args if not a.startswith("w=")] or ["shots"]
    if "all" in modes:
        modes = ["shots", "interact", "numbers"]
    report = {}
    with sync_playwright() as p:
        browser = p.chromium.launch()
        if "shots" in modes:
            shots(browser, report, only)
        if "interact" in modes:
            import qa_interact
            qa_interact.run(browser, report, new_page, settle, classify, OUT)
        if "numbers" in modes:
            import qa_numbers
            qa_numbers.run(browser, report, new_page, settle, DATA)
        browser.close()
    (SITE / "qa" / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False)[:12000])


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
