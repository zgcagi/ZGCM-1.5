"""Scripted interactions for tools/qa.py: every control is exercised and screenshotted."""
from pathlib import Path


def run(browser, report, new_page, settle, classify, out: Path):
    res = {}
    shots = []

    def snap(page, name, locator=None):
        path = out / f"ix_{name}.png"
        if locator is not None:
            locator.scroll_into_view_if_needed()
            page.wait_for_timeout(250)
            locator.screenshot(path=str(path))
        else:
            page.screenshot(path=str(path))
        shots.append(path.name)

    ctx, page, log = new_page(browser, 1440, 900)
    settle(page)

    # ---------- leaderboard chips ----------
    board = page.locator("#leaderboard")
    chips = page.locator("#group-chips .chip")
    counts = {}
    for i in range(chips.count()):
        chip = chips.nth(i)
        chip.click()
        page.wait_for_timeout(120)
        label = chip.inner_text().split("\n")[0].strip()
        n_rows = page.locator("#board-table tbody tr:not(.group-row):not(.pinned-sep)").count()
        expected = int(chip.locator(".chip__count").inner_text())
        pressed = chip.get_attribute("aria-pressed")
        counts[label] = {"rows": n_rows, "chip_count": expected, "pressed": pressed}
        if i == 1:
            snap(page, "board_chip_swe", board)
    chips.nth(0).click()
    res["chips"] = counts

    # ---------- delta toggle ----------
    sw = page.locator("#delta-switch")
    sw.click()
    page.wait_for_timeout(150)
    delta_cells = page.locator("#board-table td[class*='d-pos'], #board-table td[class*='d-neg']").count()
    res["delta_on"] = {"aria_checked": sw.get_attribute("aria-checked"), "shaded_cells": delta_cells,
                       "deepswe_zgcm": page.locator("#board-table tbody tr", has_text="DeepSWE v1.1").locator("td").nth(0).inner_text()}
    snap(page, "board_delta", board)
    sw.click()
    page.wait_for_timeout(120)
    res["delta_off_checked"] = sw.get_attribute("aria-checked")

    # ---------- sort headers ----------
    sorts = {}
    for key in ["zgcm", "benchmark", "nex"]:
        btn = page.locator(f"#board-table th[data-col='{key}'] .sort-btn")
        btn.click()
        page.wait_for_timeout(120)
        first = page.locator("#board-table tbody tr:not(.group-row):not(.pinned-sep) th").first.inner_text().split("\n")[0]
        state1 = page.locator(f"#board-table th[data-col='{key}']").get_attribute("aria-sort")
        btn.click()
        page.wait_for_timeout(120)
        first2 = page.locator("#board-table tbody tr:not(.group-row):not(.pinned-sep) th").first.inner_text().split("\n")[0]
        state2 = page.locator(f"#board-table th[data-col='{key}']").get_attribute("aria-sort")
        btn.click()
        page.wait_for_timeout(120)
        state3 = page.locator(f"#board-table th[data-col='{key}']").get_attribute("aria-sort")
        sorts[key] = {"first_click": [state1, first], "second_click": [state2, first2], "third_click": state3}
        if key == "zgcm":
            btn.click()
            page.wait_for_timeout(120)
            snap(page, "board_sorted_zgcm", board)
            btn.click(); btn.click()
            page.wait_for_timeout(120)
    res["sort"] = sorts

    # ---------- keyboard sort ----------
    page.locator("#board-table th[data-col='qwen'] .sort-btn").focus()
    page.keyboard.press("Enter")
    page.wait_for_timeout(120)
    res["keyboard_sort_qwen"] = page.locator("#board-table th[data-col='qwen']").get_attribute("aria-sort")
    page.keyboard.press("Enter"); page.keyboard.press("Enter")

    # ---------- gains order ----------
    page.locator("#gains-sort button[data-sort='paper']").click()
    page.wait_for_timeout(150)
    first_label = page.locator("[data-viz='gains'] .row-label").first.text_content()
    res["gains_paper_order_first"] = first_label
    snap(page, "gains_paper_order", page.locator("#gains"))
    page.locator("#gains-sort button[data-sort='gain']").click()

    # ---------- RSI stepper: click every node, then arrow keys ----------
    loop = page.locator("#rsi-loop")
    titles = []
    for i in range(8):
        page.locator(f"#loop-tab-{i}").click()
        page.wait_for_timeout(950)
        titles.append(page.locator("#loop-panel .lp__title").inner_text())
        if i == 4:
            snap(page, "loop_stage5", loop)
    page.locator("#loop-tab-7").focus()
    page.keyboard.press("ArrowRight")
    page.wait_for_timeout(950)
    after_wrap = page.locator("#loop-panel .lp__title").inner_text()
    focused = page.evaluate("document.activeElement && document.activeElement.id")
    page.locator("#loop-panel .lp__btn--next").click()
    page.wait_for_timeout(950)
    after_next = page.locator("#loop-panel .lp__title").inner_text()
    res["stepper"] = {"titles": titles, "arrow_from_8": after_wrap, "focus_after_arrow": focused, "next_button": after_next}

    # ---------- finding controls ----------
    page.locator("#ff-metric button[data-metric='r_musthave']").click()
    page.wait_for_timeout(150)
    res["ff_musthave_values"] = page.locator("[data-viz='ff'] .val").all_text_contents()
    snap(page, "ff_musthave", page.locator("[data-viz='ff']").locator("xpath=ancestor::article"))
    page.locator("#ff-metric button[data-metric='r_all']").click()

    page.locator("#abl-split button[data-split='ood']").click()
    page.wait_for_timeout(150)
    res["ablation_ood_rows"] = page.locator("#abl-table tbody tr").count()
    res["ablation_ood_cols"] = page.locator("#abl-table thead th").count()
    snap(page, "ablation_heldout", page.locator("#abl-table").locator("xpath=ancestor::article"))
    page.locator("#abl-split button[data-split='id']").click()

    page.locator("#apex-metric button[data-metric='1']").click()
    page.wait_for_timeout(150)
    res["apex_pass1_values"] = page.locator("[data-viz='apex'] .val").all_text_contents()
    snap(page, "apex_pass1", page.locator("[data-viz='apex']").locator("xpath=ancestor::article"))
    page.locator("#apex-metric button[data-metric='0']").click()

    # ---------- tooltips: hover + keyboard focus ----------
    tips = {}
    def tip_text():
        page.wait_for_timeout(180)
        t = page.locator("#tooltip")
        return t.inner_text().replace("\n", " | ") if t.is_visible() else None

    page.locator("[data-viz='waterfall'] .hit-row").nth(2).hover()
    tips["waterfall_B2"] = tip_text()
    snap(page, "tooltip_waterfall", page.locator("#waterfall"))
    page.locator("[data-viz='waterfall'] .hit-row").nth(11).hover()
    tips["waterfall_B11"] = tip_text()
    page.locator("#h2h-grid .hcell").nth(0).hover()
    tips["h2h_first"] = tip_text()
    page.locator("[data-viz='ai4ai'] .hit-row").nth(6).hover()
    tips["ai4ai_dedup"] = tip_text()
    snap(page, "tooltip_ai4ai", page.locator("#ai4ai"))
    page.mouse.move(5, 5)
    page.locator("[data-viz='heldout'] .hit-row").first.focus()
    tips["heldout_focus"] = tip_text()
    page.keyboard.press("ArrowDown")
    tips["heldout_arrow"] = tip_text()
    page.keyboard.press("Escape")
    res["tooltips"] = tips

    # ---------- lightbox ----------
    page.locator(".fig-zoom").first.click()
    page.wait_for_timeout(300)
    res["lightbox_open"] = page.evaluate("document.getElementById('lightbox').open")
    snap(page, "lightbox")
    page.keyboard.press("Escape")
    page.wait_for_timeout(200)
    res["lightbox_closed"] = not page.evaluate("document.getElementById('lightbox').open")

    # ---------- copy BibTeX ----------
    ctx.grant_permissions(["clipboard-read", "clipboard-write"])
    page.locator("#bib-copy").click()
    page.wait_for_timeout(250)
    res["copy_label"] = page.locator("#bib-copy span").inner_text()
    res["copy_status"] = page.locator("#bib-status").inner_text()
    snap(page, "bib_copied", page.locator(".bib"))

    # ---------- placeholders ----------
    res["video_state"] = page.evaluate("document.getElementById('video-frame').className")
    res["teaser_state"] = page.evaluate("document.querySelector('[data-slot=teaser]').className")
    res["datamix_state"] = page.evaluate("document.querySelector('[data-slot=dataMix]').className")

    # ---------- links ----------
    res["links"] = page.evaluate("""() => Array.from(document.querySelectorAll('a[href^="http"], a[data-link]'))
        .map(a => [a.dataset.link || '', a.getAttribute('href'), a.getAttribute('aria-disabled')])""")
    res["qa_bindings"] = page.evaluate("window.__ZGCM_QA")
    res["errors"] = classify(log)
    ctx.close()

    # ---------- mobile menu at 390 ----------
    ctx, page, log = new_page(browser, 390, 844)
    settle(page)
    page.locator(".site-nav__toggle").click()
    page.wait_for_timeout(200)
    res["mobile_menu_open"] = page.locator("#nav-sheet").is_visible()
    snap(page, "mobile_menu")
    page.locator("#nav-sheet a[href='#results']").click()
    page.wait_for_timeout(900)
    res["mobile_menu_closed_after_click"] = not page.locator("#nav-sheet").is_visible()
    snap(page, "mobile_results")
    page.locator("#group-chips .chip").nth(4).click()
    page.wait_for_timeout(150)
    snap(page, "mobile_board_workspace", page.locator("#leaderboard"))
    page.locator("#board-table").locator("xpath=ancestor::div[contains(@class,'tbl-wrap')]").evaluate("e => e.scrollLeft = 400")
    page.wait_for_timeout(200)
    snap(page, "mobile_board_scrolled", page.locator("#leaderboard"))
    res["mobile_errors"] = classify(log)
    ctx.close()

    # ---------- reduced motion ----------
    ctx, page, log = new_page(browser, 1440, 900, reduced=True)
    page.goto(page.url if False else out.parent.parent.joinpath("index.html").resolve().as_uri(), wait_until="load")
    page.wait_for_timeout(800)
    res["reduced_motion"] = {
        "orbit_animating": page.evaluate("document.querySelector('.orbit').classList.contains('is-drawing')"),
        "reveal_visible": page.evaluate("getComputedStyle(document.querySelector('#overview .sec-head')).opacity"),
    }
    # A strip of six poses used to squeeze into one square when visitors had a cached stylesheet.
    guide_sizes = page.locator("picture.kangaroo-guide").evaluate_all("""async pictures => {
        const sources = pictures.flatMap(p => [p.querySelector('img').src, p.dataset.gesture]);
        return Promise.all(sources.map(async src => {
            const image = new Image();
            image.src = src;
            await image.decode();
            return [image.naturalWidth, image.naturalHeight];
        }));
    }""")
    assert guide_sizes and all(w > 0 and w == h for w, h in guide_sizes), guide_sizes
    res["square_guide_assets"] = len(guide_sizes)
    res["reduced_errors"] = classify(log)
    ctx.close()

    res["screenshots"] = shots
    report["interact"] = res
