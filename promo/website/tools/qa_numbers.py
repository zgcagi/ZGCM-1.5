"""Number audit for tools/qa.py.

1. Rendered table cells are compared cell by cell with data.json
   (leaderboard, held-out table, both ablation splits).
2. Every [data-v] binding must resolve (window.__ZGCM_QA.unresolved is empty).
3. Every numeric token in the rendered text (body text, SVG text, aria-labels,
   tooltips) must trace to data.json, to the paper LaTeX, or to a short list of
   derived values computed on the page.
"""
import glob
import re
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
NUM = re.compile(r"(?<![\w.])[−\-+]?\d[\d,]*(?:\.\d+)?")


def fmt(v, dp=2):
    if v is None:
        return "—"
    r = float(Decimal(str(v)).quantize(Decimal(1).scaleb(-dp), rounding=ROUND_HALF_UP))
    s = f"{abs(r):.{dp}f}"
    return ("−" if r < 0 else "") + s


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


def allowed(data):
    vals = set(walk(data))
    for f in glob.glob(str(ROOT / "paper/sec/*.tex")) + [str(ROOT / "paper/arXiv.tex")]:
        for m in NUM.finditer(open(f, encoding="utf-8", errors="ignore").read()):
            d = to_dec(m.group(0))
            if d is not None:
                vals.add(d)
    ID = data["in_distribution"]["rows"]
    # page-derived values: deltas vs base for every model in the Δ view, the
    # tool-call ratio, and the summed L4+L5 count shown in the AI4AI text
    for r in ID:
        b = r["scores"]["qwen"]
        for v in r["scores"].values():
            if v is not None:
                vals.add(Decimal(str(round(v - b, 2))))
    ff = data["frontierfinance_skill_distillation"]
    vals.add(Decimal(str(ff["tool_calls_per_task_after"])) / Decimal(str(ff["tool_calls_per_task_before"])))
    vals |= {-v for v in list(vals)} | {abs(v) for v in list(vals)}
    vals |= {Decimal(i) for i in range(0, 21)} | {Decimal(2026)}
    return vals


def traceable(tok, vals):
    d = to_dec(tok)
    if d is None:
        return True
    places = -d.as_tuple().exponent if d.as_tuple().exponent < 0 else 0
    q = Decimal(1).scaleb(-places)
    for a in vals:
        try:
            if a.quantize(q, rounding=ROUND_HALF_UP) == d:
                return True
        except Exception:
            continue
    return False


def run(browser, report, new_page, settle, data):
    res = {"table_mismatches": [], "checked_cells": 0}
    ctx, page, log = new_page(browser, 1440, 900)
    settle(page)

    # ---- leaderboard (default view, paper order) ----
    cols = data["in_distribution"]["columns"]
    rows = page.evaluate("""() => Array.from(document.querySelectorAll('#board-table tbody tr'))
        .filter(tr => !tr.classList.contains('group-row') && !tr.classList.contains('pinned-sep'))
        .map(tr => [tr.querySelector('th .bm__name').firstChild.textContent.trim(),
                    Array.from(tr.querySelectorAll('td')).map(td => td.textContent.trim())])""")
    for (name, cells), r in zip(rows, data["in_distribution"]["rows"]):
        if name != r["benchmark"]:
            res["table_mismatches"].append(("board row order", name, r["benchmark"]))
        for c, cell in zip(cols, cells):
            v = r["scores"][c]
            want = "—" if v is None else (str(v) if r["unit"] == "Elo" else fmt(v))
            res["checked_cells"] += 1
            if cell != want:
                res["table_mismatches"].append(("board", r["benchmark"], c, cell, want))

    # ---- best / second shading among < 400B ----
    small = [m["id"] for m in data["models"] if not m.get("reference")]
    shading = page.evaluate("""() => Array.from(document.querySelectorAll('#board-table tbody tr'))
        .filter(tr => !tr.classList.contains('group-row') && !tr.classList.contains('pinned-sep'))
        .map(tr => Array.from(tr.querySelectorAll('td')).map(td => td.classList.contains('best') ? 1 : td.classList.contains('second') ? 2 : 0))""")
    for sh, r in zip(shading, data["in_distribution"]["rows"]):
        z = sh[cols.index("zgcm")]
        if z != (r["rank_below_400B"] if r["rank_below_400B"] <= 2 else 0):
            res["table_mismatches"].append(("rank shading", r["benchmark"], z, r["rank_below_400B"]))
        for c, k in zip(cols, sh):
            if c not in small and k:
                res["table_mismatches"].append(("reference column shaded", r["benchmark"], c))

    # ---- delta view ----
    page.locator("#delta-switch").click()
    page.wait_for_timeout(150)
    drows = page.evaluate("""() => Array.from(document.querySelectorAll('#board-table tbody tr'))
        .filter(tr => !tr.classList.contains('group-row') && !tr.classList.contains('pinned-sep'))
        .map(tr => Array.from(tr.querySelectorAll('td')).map(td => td.textContent.trim()))""")
    for cells, r in zip(drows, data["in_distribution"]["rows"]):
        z = cells[cols.index("zgcm")]
        dp = 0 if r["unit"] == "Elo" else 2
        d = r["delta_vs_base"]
        want = ("+" if d > 0 else "−" if d < 0 else "") + f"{abs(d):.{dp}f}"
        res["checked_cells"] += 1
        if z != want:
            res["table_mismatches"].append(("delta", r["benchmark"], z, want))
    page.locator("#delta-switch").click()

    # ---- held-out table ----
    ood = page.evaluate("""() => Array.from(document.querySelectorAll('#ood-table tbody tr')).map(tr =>
        [tr.querySelector('th').textContent.trim(), Array.from(tr.querySelectorAll('td')).map(td => td.firstChild ? td.firstChild.textContent.trim() : '')])""")
    for (name, cells), r in zip(ood, data["out_of_distribution"]["rows"]):
        for c, cell in zip(["qwen", "arex", "zgcm", "glm_public"], cells):
            res["checked_cells"] += 1
            if cell != fmt(r[c]):
                res["table_mismatches"].append(("ood", r["benchmark"], c, cell, fmt(r[c])))

    # ---- ablation tables ----
    for split, key, acols in [("id", "ablation_in_distribution", ["zgcm", "expert", "domainmix", "qwen"]),
                              ("ood", "ablation_ood", ["zgcm", "domainmix", "qwen"])]:
        page.locator(f"#abl-split button[data-split='{split}']").click()
        page.wait_for_timeout(120)
        cells_all = page.evaluate("""() => Array.from(document.querySelectorAll('#abl-table tbody tr')).map(tr =>
            Array.from(tr.querySelectorAll('td')).map(td => td.textContent.trim()))""")
        for cells, r in zip(cells_all, data[key]["rows"]):
            for c, cell in zip(acols, cells):
                v = r[c]
                want = str(v) if r.get("unit") == "Elo" else fmt(v)
                res["checked_cells"] += 1
                if cell != want:
                    res["table_mismatches"].append(("ablation " + split, r["benchmark"], c, cell, want))
    page.locator("#abl-split button[data-split='id']").click()

    # ---- bindings ----
    qa = page.evaluate("window.__ZGCM_QA")
    res["unresolved_bindings"] = qa["unresolved"]
    res["fallback_text_differs"] = qa["mismatches"]

    # ---- every numeric token on the page ----
    # each SVG <text> on its own line (axis ticks are scale labels, audited separately);
    # aria-labels and titles as written; innerText for everything else
    text = page.evaluate("""() => {
        const clone = document.body.cloneNode(true);
        clone.querySelectorAll('svg').forEach(s => s.remove());
        document.body.appendChild(clone); clone.style.cssText = 'position:absolute;left:-99999px;top:0;width:1200px';
        const parts = [clone.innerText];
        clone.remove();
        document.querySelectorAll('svg text:not(.ax-tick)').forEach(e => parts.push(e.textContent || ''));
        document.querySelectorAll('[aria-label]').forEach(e => parts.push(e.getAttribute('aria-label')));
        document.querySelectorAll('[title]').forEach(e => parts.push(e.getAttribute('title')));
        return parts.join('\\n');
    }""")
    res["axis_ticks"] = sorted(set(page.evaluate("() => Array.from(document.querySelectorAll('svg text.ax-tick')).map(e => e.textContent)")))
    # tooltips: hover every chart mark once
    tips = page.evaluate("""async () => {
        const out = [];
        const marks = document.querySelectorAll('.viz .hit-row, .hcell');
        for (const m of marks) {
          m.dispatchEvent(new PointerEvent('pointerenter', { bubbles: false }));
          out.push(document.getElementById('tooltip').innerText);
          m.dispatchEvent(new PointerEvent('pointerleave', { bubbles: false }));
        }
        return out.join('\\n');
    }""")
    vals = allowed(data)
    bad = []
    for line in (text + "\n" + tips).splitlines():
        for m in NUM.finditer(line):
            tok = m.group(0)
            if not traceable(tok, vals):
                bad.append((tok, line.strip()[:140]))
    seen = set()
    res["untraceable_tokens"] = [b for b in bad if not (b in seen or seen.add(b))]
    res["errors"] = log["pageerrors"]
    ctx.close()
    report["numbers"] = res
