"""Fonts for the poster.

The browser view uses the shared variable fonts (shared/fonts/fonts.css).
For the printed PDF we instance the same font files at the exact weights the
poster uses, so Chromium embeds them as regular TrueType subsets (variable
fonts would be embedded as Type 3 glyph procedures). Optical size is pinned
(Inter opsz 32, Newsreader opsz 72) and poster.css pins the same values, so
screen and print match.

Also provides text measurement (advance widths) for laying out SVG charts.
"""
import re
from functools import lru_cache
from pathlib import Path

from fontTools.ttLib import TTFont
from fontTools.varLib import instancer

HERE = Path(__file__).resolve().parent
SHARED_FONTS = HERE.parent / "shared" / "fonts"
BUILD_FONTS = HERE / "build" / "fonts"

# weights used by poster.css / charts.py
NEEDED = {
    ("Inter", "normal"): [400, 500, 600, 700],
    ("Inter", "italic"): [400],
    ("Newsreader", "normal"): [400, 500, 600],
    ("Newsreader", "italic"): [400, 500],
    ("JetBrains Mono", "normal"): [400],
}
OPSZ = {"Inter": 32, "Newsreader": 72}
WEIGHT_NAMES = {400: "Regular", 500: "Medium", 600: "SemiBold", 700: "Bold"}


def parse_fonts_css():
    css = (SHARED_FONTS / "fonts.css").read_text()
    faces = []
    for block in re.findall(r"@font-face\s*{([^}]*)}", css):
        faces.append(dict(
            family=re.search(r"font-family:\s*'([^']+)'", block).group(1),
            style=re.search(r"font-style:\s*(\w+)", block).group(1),
            src=re.search(r"url\(([^)]+)\)", block).group(1).strip("'\""),
            urange=re.search(r"unicode-range:\s*([^;]+);", block).group(1).strip(),
        ))
    return faces


def _instance(src, family, style, wght):
    f = TTFont(SHARED_FONTS / src)
    loc = {"wght": wght}
    if "fvar" in f and any(a.axisTag == "opsz" for a in f["fvar"].axes):
        loc["opsz"] = OPSZ[family]
    inst = instancer.instantiateVariableFont(f, loc)
    # readable names in the PDF font list, e.g. "Inter-SemiBold"
    sub = WEIGHT_NAMES[wght] + ("Italic" if style == "italic" else "")
    ps = family.replace(" ", "") + "-" + sub
    name = inst["name"]
    for rec in list(name.names):
        if rec.nameID in (1, 4, 6, 16, 17):
            name.removeNames(nameID=rec.nameID)
    name.setName(family, 1, 3, 1, 0x409)
    name.setName(f"{family} {sub}", 4, 3, 1, 0x409)
    name.setName(ps, 6, 3, 1, 0x409)
    return inst


def build_static_fonts(force=False):
    """Write build/fonts/*.woff2 + build/fonts/static.css. Cached."""
    BUILD_FONTS.mkdir(parents=True, exist_ok=True)
    rules = []
    for face in parse_fonts_css():
        key = (face["family"], face["style"])
        for wght in NEEDED.get(key, []):
            out = BUILD_FONTS / f"{Path(face['src']).stem}-{wght}.woff2"
            if force or not out.exists():
                inst = _instance(face["src"], face["family"], face["style"], wght)
                inst.flavor = "woff2"
                inst.save(out)
            rules.append(
                "@font-face { font-family: '%s'; font-style: %s; font-weight: %d; "
                "font-display: block; src: url(%s) format('woff2'); unicode-range: %s; }"
                % (face["family"], face["style"], wght, out.name, face["urange"]))
    (BUILD_FONTS / "static.css").write_text("\n".join(rules) + "\n")
    return BUILD_FONTS / "static.css"


@lru_cache(maxsize=None)
def _faces(family, style, wght):
    build_static_fonts()
    out = []
    for face in parse_fonts_css():
        if (face["family"], face["style"]) == (family, style):
            p = BUILD_FONTS / f"{Path(face['src']).stem}-{wght}.woff2"
            f = TTFont(p)
            out.append((f.getBestCmap(), f["hmtx"], f["head"].unitsPerEm))
    return out


def text_width(s, size, family="Inter", wght=400, style="normal"):
    """Advance width of s in pt at font size `size` pt (kerning ignored)."""
    faces = _faces(family, style, wght)
    total = 0.0
    for ch in s:
        cp = ord(ch)
        for cmap, hmtx, upm in faces:
            if cp in cmap:
                total += hmtx[cmap[cp]][0] / upm
                break
        else:  # fallback glyph (symbols missing from Newsreader come from Inter)
            total += 0.55
    return total * size


def wrap(s, size, max_w, family="Inter", wght=400, style="normal"):
    words, lines, cur = [], [], ""
    for w in s.split(" "):  # words wider than the line break after their hyphens
        if "-" in w and text_width(w, size, family, wght, style) > max_w:
            parts = w.split("-")
            words += [p + "-" for p in parts[:-1]] + [parts[-1]]
        else:
            words.append(w)
    for w in words:
        if cur.endswith("-"):
            t = cur + w
            if text_width(t, size, family, wght, style) > max_w:
                lines.append(cur)
                cur = w
            else:
                cur = t
            continue
        t = (cur + " " + w).strip()
        if cur and text_width(t, size, family, wght, style) > max_w:
            lines.append(cur)
            cur = w
        else:
            cur = t
    if cur:
        lines.append(cur)
    return lines
