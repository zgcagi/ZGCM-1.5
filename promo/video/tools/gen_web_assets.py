#!/usr/bin/env python3
"""Generate web/data.js (from shared/data.json) and web/brand.js (from shared/brand/mark.svg).
Keeping these generated means every number on screen comes straight from data.json."""
import json, re, sys
from pathlib import Path
import segno

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, SHARED, load_data  # noqa: E402


def main():
    data = load_data()
    (ROOT / "web" / "data.js").write_text("window.DATA = " + json.dumps(data, ensure_ascii=False) + ";\n")

    svg = (SHARED / "brand" / "mark.svg").read_text()
    paths = re.findall(r'<path d="([^"]+)"', svg)
    stops = re.findall(r'<stop offset="([\d.]+)" stop-color="(#[0-9A-Fa-f]{6})"', svg)
    grad = re.search(r'<linearGradient id="zg" gradientUnits="userSpaceOnUse" x1="([\d.]+)" y1="([\d.]+)" x2="([\d.]+)" y2="([\d.]+)"', svg)
    sw = re.search(r'stroke-width="([\d.]+)" stroke-linecap', svg)
    head = re.findall(r'<path d="[^"]+" fill="(#[0-9A-Fa-f]{6})"', svg)
    brand = {
        "loop": paths[0], "arrow": paths[1], "stroke": float(sw.group(1)), "head": head[0] if head else None,
        "grad": {"x1": grad.group(1), "y1": grad.group(2), "x2": grad.group(3), "y2": grad.group(4),
                 "stops": [{"o": o, "c": c} for o, c in stops]},
        "seals": {"zgca": "../../shared/logos/zgca-seal-white.png", "zgcai": "../../shared/logos/zgcai-seal-white.png"},
        "releaseQrs": {key: segno.make(url, error="m", micro=False).svg_data_uri(border=4, dark="#17233f", light="#ffffff")
                       for key, url in data["meta"]["links"].items() if url},
    }
    (ROOT / "web" / "brand.js").write_text("window.BRAND = " + json.dumps(brand) + ";\n")
    print("wrote web/data.js, web/brand.js")


if __name__ == "__main__":
    main()
