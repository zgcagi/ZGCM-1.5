"""Charts, tables and data-driven blocks for the ZGCM-1.5 poster.

Every number shown in these blocks is read from shared/data.json.
Each SVG chart is drawn in pt: viewBox width == rendered width in pt, so a
font-size of 24 in the SVG prints at exactly 24 pt.
"""
import html
import json
import math
from pathlib import Path

from fontkit import text_width, wrap

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE.parent / "shared" / "data.json").read_text())

C = dict(
    ink="#1E2A3C", ink2="#3D4A63", muted="#6A7489", line="#DCE3EC", line2="#C3CEDC",
    blue="#2B5C9E", blue_mid="#7FA6D0", blue300="#B6D4E6", blue200="#D8E4EA", blue100="#EAF1F6",
    navy="#244E78", navy2="#3C547E",
    lav="#6F6A9E", lav500="#8F86BE", lav300="#CDC7DA", lav100="#EEEBF4",
    amber="#A65B24", amber500="#C9803F", amber300="#E9C39F", amber100="#F7EADF",
    base="#9AA6B8", other="#C4CCD8", night="#131D33", white="#FFFFFF", paper="#F6F8FB",
    expert="#3D4A63",
)
MINUS = "−"
LBL, SM = 24, 22          # label size, smallest chart text size (pt)
STRUCT = set()            # axis-tick strings (scale labels, not data); the number audit skips them


# ---------------------------------------------------------------- helpers
def esc(s):
    return html.escape(str(s), quote=True)


def num(v, nd=2):
    s = f"{abs(v):.{nd}f}"
    return (MINUS + s) if v < 0 else s


def signed(v, nd=2):
    return ("+" if v > 0 else MINUS if v < 0 else "±") + f"{abs(v):.{nd}f}"


def tw(s, size, wght=400, family="Inter", style="normal"):
    return text_width(s, size, family, wght, style)


def T(x, y, s, size=LBL, w=400, fill=None, anchor="start", serif=False, italic=False, tnum=False, raw=False):
    cls = "r" if serif else "s"
    if tnum:
        cls += " tn"
    st = ' font-style="italic"' if italic else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{w}" '
            f'fill="{fill or C["ink"]}" text-anchor="{anchor}" class="{cls}"{st}>{s if raw else esc(s)}</text>')


def tick(x, y, s, anchor="middle"):
    STRUCT.add(s)
    return T(x, y, s, SM, 400, C["muted"], anchor, tnum=True)


def cap(size):
    """offset from a vertical centre to the baseline for Inter caps and figures"""
    return 0.36 * size


def rect(x, y, w, h, fill, r=0, stroke=None, sw=0, extra=""):
    s = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 0):.1f}" height="{h:.1f}" rx="{r}" fill="{fill}"{s}{extra}/>'


def bar_path(x0, y, x1, h, fill, r=5):
    """horizontal bar: square at the baseline x0, rounded at the data end x1"""
    if x1 < x0:
        r = min(r, (x0 - x1) / 2, h / 2)
        return (f'<path d="M{x0:.1f},{y:.1f} H{x1 + r:.1f} Q{x1:.1f},{y:.1f} {x1:.1f},{y + r:.1f} '
                f'V{y + h - r:.1f} Q{x1:.1f},{y + h:.1f} {x1 + r:.1f},{y + h:.1f} H{x0:.1f} Z" fill="{fill}"/>')
    r = min(r, (x1 - x0) / 2, h / 2)
    return (f'<path d="M{x0:.1f},{y:.1f} H{x1 - r:.1f} Q{x1:.1f},{y:.1f} {x1:.1f},{y + r:.1f} '
            f'V{y + h - r:.1f} Q{x1:.1f},{y + h:.1f} {x1 - r:.1f},{y + h:.1f} H{x0:.1f} Z" fill="{fill}"/>')


def line(x1, y1, x2, y2, stroke, sw=1.5, extra=""):
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{sw}"{extra}/>'


def arrowhead(x, y, ang, size, fill):
    """filled triangle with its tip at (x, y), pointing along `ang` degrees"""
    a = math.radians(ang)
    bx, by = x - size * math.cos(a), y - size * math.sin(a)
    px, py = -math.sin(a) * size * 0.55, math.cos(a) * size * 0.55
    return f'<path d="M{x:.1f},{y:.1f} L{bx + px:.1f},{by + py:.1f} L{bx - px:.1f},{by - py:.1f} Z" fill="{fill}"/>'


def svg(W, H, body, label):
    return (f'<svg class="chart" viewBox="0 0 {W:.1f} {H:.1f}" style="width:{W:.1f}pt;height:{H:.1f}pt" '
            f'role="img" aria-label="{esc(label)}" xmlns="http://www.w3.org/2000/svg">{body}</svg>')


# ---------------------------------------------------------------- data access
ID = DATA["in_distribution"]
ID_ROWS = {r["benchmark"]: r for r in ID["rows"]}
OOD_ROWS = {r["benchmark"]: r for r in DATA["out_of_distribution"]["rows"]}


# ================================================================ method diagram
def method_diagram(W):
    """Environment-Task RSI: the per-benchmark loop, the 8 construction steps and the three rollout routes."""
    out = []
    navy, ink, lav = C["navy"], C["ink"], C["lav"]
    gap = 46
    ny, nh = 62, 128
    nodes = [
        ("Benchmark failures", "12 families", C["blue100"], 1.0),
        ("New tasks + environments", "8 steps", C["blue200"], 1.2),
        ("Verified rollouts", "3 routes", C["blue200"], 0.95),
        ("Train Domain Expert", "from Qwen3.8-27B", C["blue300"], 1.4),
    ]
    unit = (W - 3 * gap) / sum(n[3] for n in nodes)
    ws = [n[3] * unit for n in nodes]
    xs = [sum(ws[:i]) + i * gap for i in range(4)]
    for i, (t, s, fill, _) in enumerate(nodes):
        x, nw = xs[i], ws[i]
        out.append(rect(x + 1.5, ny, nw - 3, nh, fill, 16, navy, 2.4))
        tl = wrap(t, 25, nw - 30, wght=600)
        sl = wrap(s, SM, nw - 30)
        block = len(tl) * 30 + len(sl) * 27 + 2
        y0 = ny + (nh - block) / 2 + 22
        for k, ln in enumerate(tl):
            out.append(T(x + nw / 2, y0 + k * 30, ln, 25, 600, ink, "middle"))
        for k, ln in enumerate(sl):
            out.append(T(x + nw / 2, y0 + len(tl) * 30 + 2 + k * 27, ln, SM, 400, C["ink2"], "middle"))
        if i < 3:
            ax0, ax1 = x + nw + 7, x + nw + gap - 7
            yc = ny + nh / 2
            out.append(line(ax0, yc, ax1 - 12, yc, navy, 3.2))
            out.append(arrowhead(ax1, yc, 0, 17, navy))
    # return arc: node 4 back to node 1, above the row
    x4, x1 = xs[3] + ws[3] / 2, xs[0] + ws[0] / 2
    yb, ytop = ny - 3, 18
    out.append(f'<path d="M{x4:.1f},{yb:.1f} V{ytop + 16:.1f} Q{x4:.1f},{ytop:.1f} {x4 - 16:.1f},{ytop:.1f} '
               f'H{x1 + 16:.1f} Q{x1:.1f},{ytop:.1f} {x1:.1f},{ytop + 16:.1f} V{yb - 15:.1f}" fill="none" '
               f'stroke="{lav}" stroke-width="3.2"/>')
    out.append(arrowhead(x1, yb, 90, 17, lav))
    lab = "re-evaluate · remaining failures set the next round"
    lw = tw(lab, SM, 600)
    out.append(rect(W / 2 - lw / 2 - 16, ytop - 17, lw + 32, 34, C["paper"]))
    out.append(T(W / 2, ytop + cap(SM), lab, SM, 600, lav, "middle"))

    # ---- zoom panels
    py = ny + nh + 44
    pw = (W - 28) / 2
    pL, pR = 0, pw + 28
    for (nx, nw, px) in ((xs[1], ws[1], pL), (xs[2], ws[2], pR)):
        out.append(f'<path d="M{nx + 12:.1f},{ny + nh + 1:.1f} L{nx + nw - 12:.1f},{ny + nh + 1:.1f} '
                   f'L{px + pw:.1f},{py:.1f} L{px:.1f},{py:.1f} Z" fill="{C["blue200"]}" opacity="0.55"/>')
    steps = [
        ("Reference-task analysis", "c"), ("Atomic capability decomposition", "c"),
        ("Component variant generation", "c"), ("Task composition", "c"),
        ("Task-quality validation", "v"), ("Decontamination", "v"),
        ("Real agent rollouts", "r"), ("Data delivery", "r"),
    ]
    rowh, head_h = 41, 54
    ph = head_h + len(steps) * rowh + 50
    out.append(rect(pL, py, pw, ph, C["white"], 16, C["line2"], 1.6))
    out.append(T(pL + 22, py + 37, "Task construction · 8 steps", LBL, 700, navy))
    cx = pL + 64
    ys = []
    for i, (s, g) in enumerate(steps):
        yc = py + head_h + 10 + i * rowh + rowh / 2
        ys.append(yc)
        fillc = {"c": C["ink"], "v": C["navy"], "r": C["blue"]}[g]
        out.append(f'<circle cx="{cx:.1f}" cy="{yc:.1f}" r="16.5" fill="{fillc}"/>')
        out.append(T(cx, yc + cap(21), str(i + 1), 21, 700, C["white"], "middle"))
        out.append(T(cx + 29, yc + cap(23), s, 23, 400, ink))
    tx = cx + 29 + max(tw(steps[4][0], 23), tw(steps[5][0], 23)) + 14
    out.append(f'<path d="M{tx:.1f},{ys[4] - 12:.1f} H{tx + 10:.1f} V{ys[5] + 12:.1f} H{tx:.1f}" fill="none" '
               f'stroke="{navy}" stroke-width="2.2"/>')
    out.append(T(tx + 20, (ys[4] + ys[5]) / 2 - 3, "both", SM, 600, navy))
    out.append(T(tx + 20, (ys[4] + ys[5]) / 2 + 21, "pass", SM, 600, navy))
    fx = pL + 26
    out.append(f'<path d="M{cx - 17:.1f},{ys[6]:.1f} H{fx + 10:.1f} Q{fx:.1f},{ys[6]:.1f} {fx:.1f},{ys[6] - 10:.1f} '
               f'V{ys[3] + 10:.1f} Q{fx:.1f},{ys[3]:.1f} {fx + 10:.1f},{ys[3]:.1f} H{cx - 29:.1f}" fill="none" '
               f'stroke="{lav}" stroke-width="2.8"/>')
    out.append(arrowhead(cx - 16.5, ys[3], 0, 13, lav))
    out.append(T(pL + 22, py + ph - 19, "↺ rollout issues return to step 4", SM, 600, lav))

    out.append(rect(pR, py, pw, ph, C["white"], 16, C["line2"], 1.6))
    out.append(T(pR + 22, py + 37, "Three rollout routes", LBL, 700, navy))
    routes = [
        ("Teacher distillation", [("DeepSeek-V4.1-Flash · Qwen3.8-Max", C["ink2"])], C["blue300"]),
        ("Skill-assisted teacher distillation", [("Qwen3.8-Flash ", C["ink2"]), ("+ SkillOpt-Lite skill", C["lav"])], C["lav500"]),
        ("Skill-assisted self-distillation", [("Qwen3.8-27B ", C["ink2"]), ("+ multiple skills", C["lav"])], C["lav500"]),
    ]
    note_lines = wrap("Skills guide rollouts; the student trains and runs skill-free.", SM, pw - 44, wght=600)
    cg = 12
    note_h = len(note_lines) * 28
    card_h = (ph - head_h - 8 - note_h - 30 - 2 * cg) / 3
    cy0 = py + head_h + 6
    for i, (t, sub, bar) in enumerate(routes):
        y = cy0 + i * (card_h + cg)
        out.append(rect(pR + 18, y, pw - 36, card_h, C["paper"], 10))
        out.append(f'<path d="M{pR + 28:.1f},{y:.1f} H{pR + 18 + 9:.1f} V{y + card_h:.1f} H{pR + 28:.1f} '
                   f'Q{pR + 18:.1f},{y + card_h:.1f} {pR + 18:.1f},{y + card_h - 10:.1f} V{y + 10:.1f} '
                   f'Q{pR + 18:.1f},{y:.1f} {pR + 28:.1f},{y:.1f} Z" fill="{bar}"/>')
        out.append(T(pR + 42, y + card_h / 2 - 5, t, 23, 600, ink))
        tsp = "".join(f'<tspan fill="{c}">{esc(s)}</tspan>' for s, c in sub)
        out.append(T(pR + 42, y + card_h / 2 + 25, tsp, SM, 400, C["ink2"], raw=True))
    ny0 = cy0 + 3 * card_h + 2 * cg + 32
    for k, ln in enumerate(note_lines):
        out.append(T(pR + 22, ny0 + k * 28, ln, SM, 600, lav))
    H = py + ph + 2
    return svg(W, H, "\n".join(out), "Environment-Task RSI method diagram")


# ================================================================ horizontal bars (F2, F3, F6)
def hbars(W, rows, vmax, ticks, nd=2, label="bars", row_h=40, gap=13, tick_fmt=None):
    """rows: (label, value, fill, label_fill, outlined). Labels sit inside the bars."""
    out = []
    pad_r = max(tw(num(v, nd), LBL, 700) for _, v, *_ in rows) + 16
    x0, x1 = 2, W - pad_r
    xo = lambda v: x0 + (x1 - x0) * v / vmax
    plot_b = len(rows) * (row_h + gap) - gap
    H = plot_b + 4
    for i, (lab, v, fill, tfill, outline) in enumerate(rows):
        y = i * (row_h + gap)
        if outline:
            xe = xo(v)
            out.append(f'<path d="M{x0:.1f},{y + 1.6:.1f} H{xe - 7:.1f} Q{xe - 1.6:.1f},{y + 1.6:.1f} {xe - 1.6:.1f},{y + 7:.1f} '
                       f'V{y + row_h - 7:.1f} Q{xe - 1.6:.1f},{y + row_h - 1.6:.1f} {xe - 7:.1f},{y + row_h - 1.6:.1f} H{x0:.1f}" '
                       f'fill="{C["white"]}" stroke="{fill}" stroke-width="3.2"/>')
        else:
            out.append(bar_path(x0, y, xo(v), row_h, fill, 6))
        out.append(T(x0 + 14, y + row_h / 2 + cap(SM), lab, SM, 600, tfill))
        out.append(T(xo(v) + 10, y + row_h / 2 + cap(LBL), num(v, nd), LBL, 700, C["ink"], tnum=True))
    out.append(line(x0, -3, x0, plot_b + 3, C["ink2"], 2))
    return svg(W, H, "\n".join(out), label)


def ff_chart(W):
    rows = DATA["frontierfinance_skill_distillation"]["rows"]
    get = lambda name: next(r for r in rows if r["model"].startswith(name) and not r["skill_at_eval"])["r_all"]
    data = [
        ("Qwen3.8-27B (base)", get("Qwen3.8-27B"), C["base"], C["ink"], False),
        ("Direct teacher distillation", get("Direct"), C["blue300"], C["ink"], False),
        ("Skill-assisted distillation", get("Skill-assisted"), C["blue"], C["white"], False),
        ("Teacher: Qwen3.8-Flash", get("Qwen3.8-Flash"), C["navy2"], C["ink"], True),
    ]
    return hbars(W, data, 70, [0, 20, 40, 60], 2, "FrontierFinance R_all")


def toolathlon_chart(W):
    rows = DATA["toolathlon_self_distillation"]["rows"]
    base = next(r for r in rows if r["model"] == "Qwen3.8-27B (base)")["score"]
    skill = next(r for r in rows if "best single skill" in r["model"])["score"]
    sft = next(r for r in rows if "expanded pool" in r["model"])["score"]
    data = [
        ("Qwen3.8-27B (base)", base, C["base"], C["ink"], False),
        ("Base + best skill at eval", skill, C["lav300"], C["ink"], False),
        ("Self-distilled, skill-free", sft, C["blue"], C["white"], False),
    ]
    return hbars(W, data, 80, [0, 20, 40, 60, 80], 1, "Toolathlon self-distillation")


def toolcalls_chart(W):
    ff = DATA["frontierfinance_skill_distillation"]
    rows = [
        ("Before SFT", ff["tool_calls_per_task_before"], C["base"], C["ink"], False),
        ("After skill-assisted SFT", ff["tool_calls_per_task_after"], C["amber500"], C["ink"], False),
    ]
    return hbars(W, rows, 150, [0, 50, 100, 150], 2, "Tool calls per task", row_h=38, gap=12)


# ================================================================ tiles
def gains_tiles():
    d = ID["derived"]
    t = [f'<div class="tile tile-hero"><div class="tv">{d["improves_over_base_on"]}<span class="of">/{d["settings"]}</span></div>'
         f'<div class="tl">targeted settings improve over <span class="nw">Qwen3.8-27B</span></div></div>']
    for name, unit, nd in (("DeepSWE v1.1", "", 2), ("Terminal-Bench 2.1", "", 2), ("GDPval-AA v2", "Elo", 0)):
        row = ID_ROWS[name]
        z, q = row["scores"]["zgcm"], row["scores"]["qwen"]
        u = f'<span class="unit">{unit}</span>' if unit else ""
        t.append(f'<div class="tile"><div class="tk">{esc(name)}</div><div class="tv">{num(z, nd)}{u}</div>'
                 f'<div class="tf">from {num(q, nd)} <b>{signed(row["delta_vs_base"], nd)}</b></div></div>')
    return '<div class="tiles">' + "".join(t) + "</div>"


# ================================================================ in-distribution table
TABLE_COLS = ["zgcm", "qwen", "nanbeige", "ornith", "naive", "nex", "glm"]
RANKED = ["zgcm", "qwen", "arex", "nanbeige", "ornith", "naive", "nex"]   # the seven models below 400B
GROUP_SHORT = {
    "Software engineering and terminal tasks": "Software engineering & terminal",
    "Professional workflows and financial research": "Professional workflows & finance",
    "Tool use and procedural skills": "Tool use & procedural skills",
    "Document and workspace workflows": "Document & workspace workflows",
    "Biological data analysis": "Biological data analysis",
}
HEAD = {
    "zgcm": ("ZGCM-1.5", "27B"), "qwen": ("Qwen3.8", "27B base"), "nanbeige": ("Nanbeige4.3", "33B"),
    "ornith": ("Ornith-1.5", "122B"), "naive": ("Naive-N0.5", "Flash 309B"), "nex": ("Nex-N2.5", "Pro 397B"),
    "glm": ("GLM-5.2†", "744B"),
}


def id_table():
    rows_html, cur = [], None
    for row in ID["rows"]:
        if row["group"] != cur:
            cur = row["group"]
            rows_html.append(f'<tr class="grp"><td colspan="{len(TABLE_COLS) + 1}">{esc(GROUP_SHORT[cur])}</td></tr>')
        sc = row["scores"]
        vals = sorted({sc[m] for m in RANKED if sc[m] is not None}, reverse=True)
        best, second = vals[0], vals[1]
        nd = 0 if row["unit"] == "Elo" else 2
        name = row["benchmark"] + (" (Elo)" if row["unit"] == "Elo" else "")
        cells = [f'<td class="bm">{esc(name)}</td>']
        for m in TABLE_COLS:
            v = sc[m]
            if v is None:
                cells.append(f'<td class="{m} na">–</td>')
                continue
            cls = [m] + (["best"] if m in RANKED and v == best else ["second"] if m in RANKED and v == second else [])
            cells.append(f'<td class="{" ".join(cls)}">{num(v, nd)}</td>')
        rows_html.append("<tr>" + "".join(cells) + "</tr>")
    th = ['<th class="bm">Benchmark</th>'] + [
        f'<th class="{m}"><span class="mn">{esc(HEAD[m][0])}</span><span class="ms">{esc(HEAD[m][1])}</span></th>'
        for m in TABLE_COLS]
    cols = '<colgroup><col class="c-bm">' + "".join(f'<col class="c-{m}">' for m in TABLE_COLS) + "</colgroup>"
    return (f'<table class="idt">{cols}<thead><tr class="hm">{"".join(th)}</tr></thead>'
            f'<tbody>{"".join(rows_html)}</tbody></table>')


# ================================================================ head-to-head unit chart
def h2h_chart(W):
    h = ID["derived"]["head_to_head"]
    rows = [("nex", "Nex-N2.5-Pro", "397B"), ("ornith", "Ornith-1.5", "122B"), ("glm", "GLM-5.2", "744B, public scores")]
    res = []
    for k, _, _ in rows:
        d = h[k]
        ties = f' · {d["ties"]} tie' if d["ties"] else ""
        res.append(f'{d["wins"]} wins{ties} of {d["compared"]}')
    name_w = max(max(tw("vs " + n, LBL, 600), tw(s, SM)) for _, n, s in rows) + 28
    res_w = max(tw(t, LBL, 600) for t in res) + 10
    n_max = max(h[k]["compared"] for k, _, _ in rows)
    cell = min(36, (W - name_w - res_w - 20) / n_max)
    sq = cell - 6
    row_h = 56
    out = []
    for i, (k, n, s) in enumerate(rows):
        d = h[k]
        y = i * row_h
        out.append(T(0, y + 24, "vs " + n, LBL, 600, C["ink"]))
        out.append(T(0, y + 49, s, SM, 400, C["muted"]))
        cells = ["w"] * d["wins"] + ["t"] * d["ties"] + ["l"] * d["losses"]
        for j, c in enumerate(cells):
            fill = {"w": C["blue"], "t": C["base"], "l": C["line"]}[c]
            out.append(rect(name_w + j * cell, y + 8 + (36 - sq) / 2, sq, sq, fill, 5))
        out.append(T(name_w + d["compared"] * cell + 14, y + 26 + cap(LBL), res[i], LBL, 600, C["ink"]))
    return svg(W, len(rows) * row_h - 4, "\n".join(out), "Head-to-head wins")


# ================================================================ held-out diverging bars
def ood_chart(W):
    picks = [
        ("OfficeQA-Pro V2", "OfficeQA-Pro V2", ""),
        ("SWE-bench Pro (110-task subset)", "SWE-bench Pro", "110 tasks"),
        ("HLE w/ Tools (216-task subset)", "HLE w/ tools", "216 tasks"),
        ("ALE (Pass Rate)", "ALE", "pass rate"),
        ("BankerToolBench (Pass@1)", "BankerToolBench", "Pass@1"),
        ("TerminalWorld", "TerminalWorld", ""),
    ]
    rows = []
    for key, name, note in picks:
        r = OOD_ROWS[key]
        rows.append((name, note, r["qwen"], r["zgcm"], r["delta_vs_base"]))
    rows.sort(key=lambda r: -r[4])
    out = []
    name_w = max(tw(n, LBL, 600) + (tw(" " + nt, SM) if nt else 0) for n, nt, *_ in rows) + 26
    pair_w = max(tw(f"{num(a)} → {num(b)}", SM) for _, _, a, b, _ in rows) + 34
    vmin, vmax = -7, 12
    lab_w = tw("+10.00", LBL, 700) + 14
    x0, x1 = name_w + pair_w, W - lab_w
    xo = lambda v: x0 + (x1 - x0) * (v - vmin) / (vmax - vmin)
    row_h, bh, top = 48, 30, 40
    plot_b = top + len(rows) * row_h
    out.append(T(name_w, 22, "Qwen3.8-27B → ZGCM-1.5", SM, 600, C["muted"]))
    out.append(T(xo(0) - 12, 22, "below base", SM, 600, C["amber"], "end"))
    out.append(T(xo(0) + 12, 22, "above base (points)", SM, 600, C["blue"]))
    for v in (-5, 5, 10):
        out.append(line(xo(v), top - 4, xo(v), plot_b, C["line"], 1.2))
        out.append(tick(xo(v), plot_b + 30, signed(v, 0)))
    for i, (name, note, a, b, d) in enumerate(rows):
        y = top + i * row_h + (row_h - bh) / 2
        yc = y + bh / 2
        nt = f'<tspan font-size="{SM}" font-weight="400" fill="{C["muted"]}"> {esc(note)}</tspan>' if note else ""
        out.append(T(0, yc + cap(LBL), esc(name) + nt, LBL, 600, C["ink"], raw=True))
        out.append(T(name_w, yc + cap(SM), f"{num(a)} → {num(b)}", SM, 400, C["ink2"], tnum=True))
        out.append(bar_path(xo(0), y, xo(d), bh, C["blue"] if d >= 0 else C["amber500"], 6))
        if d >= 0:
            out.append(T(xo(d) + 10, yc + cap(LBL), signed(d), LBL, 700, C["blue"], tnum=True))
        else:
            out.append(T(xo(0) + 10, yc + cap(LBL), signed(d), LBL, 700, C["amber"], tnum=True))
    out.append(line(xo(0), top - 4, xo(0), plot_b, C["ink2"], 2.4))
    return svg(W, plot_b + 38, "\n".join(out), "Held-out change vs base")


# ================================================================ Finding 5: who leads the ablation
def leaders_html():
    rows = DATA["ablation_in_distribution"]["rows"]

    def family(b):
        if b.startswith("Workspace"):
            return "Workspace-Bench-Lite" if "Lite" in b else "Workspace-Bench"
        if b.startswith("APEX-Agents"):
            return "APEX-Agents"
        return b.split(" (")[0].replace(" v1.1", "")

    lead = {"zgcm": [], "expert": [], "domainmix": []}
    for r in rows:
        w = max(("zgcm", "expert", "domainmix"), key=lambda m: r[m])
        f = family(r["benchmark"])
        if lead[w] and lead[w][-1][0] == f:
            lead[w][-1][1] += 1
        else:
            lead[w].append([f, 1])
    names = {"zgcm": "ZGCM-1.5 (joint)", "expert": "Domain Expert", "domainmix": "DomainMix"}
    out = ['<div class="leaders">']
    for m in ("zgcm", "expert", "domainmix"):
        n = sum(c for _, c in lead[m])
        items = "".join(f"<li>{esc(f)}" + (f"<i>×{c}</i>" if c > 1 else "") + "</li>" for f, c in lead[m])
        out.append(f'<div class="lead lead-{m}"><div class="lead-h"><b>{esc(names[m])}</b>'
                   f'<span>leads <em>{n}</em> of 16</span></div><ul>{items}</ul></div>')
    out.append("</div>")
    return "\n".join(out)


# ================================================================ Finding 7: APEX version transfer
def apex_chart(W):
    rows = DATA["apex_version_transfer"]["rows"]
    get = lambda p: next(r for r in rows if r["model"].startswith(p))
    series = [
        ("Domain Expert", get("Domain Expert"), C["expert"], 3.2, "7 6"),
        ("DomainMix", get("DomainMix"), C["blue_mid"], 4, None),
        ("ZGCM-1.5", get("ZGCM-1.5"), C["blue"], 5.5, None),
    ]
    out = []
    gap = 40
    pw = (W - gap) / 2
    top, ph = 44, 206
    vmin, vmax = -15, 15
    yo = lambda v: top + ph * (vmax - v) / (vmax - vmin)
    for k, metric in enumerate(("Mean", "Pass@1")):
        ox = k * (pw + gap)
        xa, xb = ox + 100, ox + pw - 104
        pa, pb = xa - 12, xb + 12
        out.append(T((xa + xb) / 2, 24, metric, LBL, 700, C["ink"], "middle"))
        out.append(rect(pa, yo(0), pb - pa, yo(vmin) - yo(0), C["amber100"], 0))
        out.append(T((xa + xb) / 2, yo(vmin) - 12, "below base", SM, 600, C["amber"], "middle"))
        out.append(line(pa, yo(0), pb, yo(0), C["base"], 2.6))
        out.append(T(pb + 8, yo(0) + cap(SM), "base", SM, 600, C["ink2"]))
        for x, lab in ((xa, "v1.0"), (xb, "v1.1")):
            out.append(line(x, top - 6, x, top + ph, C["line2"], 1.2))
            out.append(T(x, top + ph + 30, lab, LBL, 600, C["ink2"], "middle"))
        left, right = [], []
        for name, r, col, sw, dash in series:
            a, b = r["v10_delta"][k], r["v11_delta"][k]
            da = f' stroke-dasharray="{dash}"' if dash else ""
            out.append(f'<line x1="{xa:.1f}" y1="{yo(a):.1f}" x2="{xb:.1f}" y2="{yo(b):.1f}" stroke="{col}" '
                       f'stroke-width="{sw}" stroke-linecap="round"{da}/>')
            if name != "DomainMix":   # its line tracks ZGCM-1.5 closely; the legend names it
                left.append([yo(a), a, col])
                right.append([yo(b), b, col])
        for name, r, col, sw, dash in series:
            for x, v in ((xa, r["v10_delta"][k]), (xb, r["v11_delta"][k])):
                out.append(f'<circle cx="{x:.1f}" cy="{yo(v):.1f}" r="8.5" fill="{col}" stroke="#FFFFFF" stroke-width="3"/>')
        for side, x, anchor in ((left, xa - 20, "end"), (right, xb + 20, "start")):
            side.sort(key=lambda t: t[0])
            for i in range(1, len(side)):        # push overlapping labels apart
                if side[i][0] - side[i - 1][0] < 26:
                    side[i][0] = side[i - 1][0] + 26
            for y, v, col in side:
                tc = C["amber"] if v < 0 else (C["blue"] if col == C["blue"] else C["ink2"])
                out.append(T(x, y + cap(23), signed(v), 23, 700, tc, anchor, tnum=True))
    return svg(W, top + ph + 40, "\n".join(out), "APEX-Agents version transfer")


# ================================================================ efficiency: SFT waterfall
def waterfall_chart(W):
    st = DATA["sft_speedup"]["stages"]
    out = []
    id_w = tw("B11", SM, 700) + 14
    lab_w = max(tw(s["label"], SM) for s in st) + 18
    val_w = tw("≈3.23×", SM, 700) + 12
    x0, x1 = id_w + lab_w, W - val_w
    vmax = 3.5
    xo = lambda v: x0 + (x1 - x0) * v / vmax
    row_h, bh, top = 28, 19, 4
    pb = top + len(st) * row_h
    grid = []
    for v in (0, 1, 2, 3):
        grid.append(line(xo(v), top - 4, xo(v), pb + 2, C["line"], 1.1))
        grid.append(tick(xo(v), pb + 27, f"{v}×"))
    prev = 0.0
    for i, s in enumerate(st):
        yc = top + i * row_h + row_h / 2
        proj = s.get("projected", False)
        key = s["id"] in ("B7", "B11")
        out.append(T(0, yc + cap(SM), s["id"], SM, 700, C["ink"]))
        out.append(T(id_w, yc + cap(SM), s["label"], SM, 400, C["ink2"]))
        a, b = (0.0, s["speedup"]) if i == 0 else (prev, s["speedup"])
        fill = C["blue300"] if i == 0 else (C["blue_mid"] if proj else C["navy2"])
        out.append(rect(xo(a), yc - bh / 2, max(xo(b) - xo(a), 3), bh, fill, 3))
        if i > 0:
            out.append(line(xo(a), yc - row_h + bh / 2, xo(a), yc - bh / 2, C["line2"], 1.4))
        lab = ("≈" if proj else "") + f"{s['speedup']:.2f}×"
        out.append(T(xo(b) + 8, yc + cap(SM), lab, SM, 700 if key else 500, C["ink"], tnum=True))
        prev = s["speedup"]
    yb7 = top + 8 * row_h
    out.append(line(0, yb7, W, yb7, C["line2"], 1.4, ' stroke-dasharray="6 5"'))
    return svg(W, pb + 34, "\n".join(grid + out), "SFT speedup waterfall")
