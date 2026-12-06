#!/usr/bin/env python3
"""Number audit: every numeric token visible on screen (end of each scene) and in the captions,
checked against the numbers in shared/data.json (in the formats the paper uses).
usage: python tools/audit_numbers.py"""
import asyncio, json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_data  # noqa: E402
from capture import open_page  # noqa: E402

NUM = re.compile(r"[−+-]?\d+(?:[.,]\d+)?")


def data_numbers(d):
    out = set()
    def walk(x):
        if isinstance(x, bool):
            return
        if isinstance(x, (int, float)):
            for dec in (0, 1, 2):
                out.add(f"{abs(x):.{dec}f}")
            if isinstance(x, int) or float(x).is_integer():
                out.add(str(int(abs(x))))
                out.add(f"{int(abs(x)):,}")
        elif isinstance(x, str):
            for m in NUM.findall(x):
                out.add(m.lstrip("+−-"))
        elif isinstance(x, dict):
            for k, v in x.items():
                walk(k); walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(d)
    return out


async def main():
    from playwright.async_api import async_playwright
    D = load_data()
    known = data_numbers(D)
    # The released FP8 stack uses the decimal "262K" label for its 262,144-token context.
    known.add(str(round(D["training_setup"]["max_seq_len"] / 1000)))
    TL = json.loads((ROOT / "build" / "timeline.json").read_text())
    report, flagged = [], set()
    async with async_playwright() as pw:
        b, pg, info, err = await open_page(pw)
        for sc in TL["scenes"]:
            t = sc["t1"] - 0.5
            await pg.evaluate(f"window.HIDE_CAPS = true; window.seek({t})")
            txt = await pg.evaluate("document.getElementById('stage').innerText")
            toks = sorted(set(m.lstrip("+−-") for m in NUM.findall(txt)), key=lambda s: (len(s), s))
            unk = [x for x in toks if x not in known]
            report.append((sc["id"], t, toks, unk))
            flagged.update((sc["id"], u) for u in unk)
        await b.close()
    caps = [c["text"] for c in TL["chunks"]]
    ctoks = sorted(set(m.lstrip("+−-") for c in caps for m in NUM.findall(c)))
    for sid, t, toks, unk in report:
        print(f"{sid:11s} t={t:6.2f}  numbers: {' '.join(toks)}")
        if unk:
            print(f"{'':11s}   not in data.json: {' '.join(unk)}")
    print("captions numbers:", " ".join(ctoks))
    print("captions not in data.json:", " ".join(x for x in ctoks if x not in known) or "none")


if __name__ == "__main__":
    asyncio.run(main())
