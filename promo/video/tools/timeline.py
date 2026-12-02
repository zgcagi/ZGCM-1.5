#!/usr/bin/env python3
"""Build the master timeline from script.json + synthesized line clips.

Outputs
  build/timeline.json     scenes, lines, caption chunks, beat marks (seconds)
  web/timeline.js         same data as `window.TL = {...}` for the HTML engine
  audio/narration.wav     48 kHz mono float narration stem placed on the timeline
  out/ZGCM-1.5_intro.srt / .vtt   captions (one cue per caption chunk)
"""
import json, re, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_script, clean_tts, split_chunks, read_wav, write_wav, FPS  # noqa: E402

SR = 48000
LINES = ROOT / "audio" / "lines"
SCENE_LEAD = 0.55      # a scene appears this long before its first word
XFADE = 0.7            # scene transition length (centered on the boundary)


def norm(w):
    return re.sub(r"[^a-z0-9]", "", w.lower())


def word_index_of(tts_clean, words, sub):
    """Index of the word in `words` where substring `sub` of the tts text begins."""
    pos = tts_clean.find(sub)
    if pos < 0:
        raise SystemExit(f"mark substring not found: {sub!r} in {tts_clean!r}")
    # count words before pos in the tts text, then align to boundary words by content
    prefix_tokens = [norm(t) for t in tts_clean[:pos].split() if norm(t)]
    target = norm(sub.split()[0])
    # walk the boundary words, consuming prefix tokens greedily
    joined_prefix = "".join(prefix_tokens)
    acc = ""
    for i, w in enumerate(words):
        if len(acc) >= len(joined_prefix):
            # first word at/after the prefix: sanity check its start
            if not norm(w["w"]).startswith(target[:3]) and not target.startswith(norm(w["w"])[:3]):
                print(f"   warn: mark {sub!r} landed on word {w['w']!r}")
            return i
        acc += norm(w["w"])
    raise SystemExit(f"mark {sub!r} beyond words")


def chunk_starts(tts_raw, words):
    """Word index where each '|' chunk of the tts text starts."""
    chunks = split_chunks(tts_raw)
    idx, starts = 0, []
    acc_tokens = 0
    for c in chunks:
        starts.append(acc_tokens)
        acc_tokens += len([t for t in c.split() if norm(t)])
    # map token counts to boundary-word indices by content length
    toks = [norm(t) for t in clean_tts(tts_raw).split() if norm(t)]
    out = []
    for s in starts:
        target = "".join(toks[:s])
        acc = ""
        for i, w in enumerate(words):
            if len(acc) >= len(target):
                out.append(i)
                break
            acc += norm(w["w"])
        else:
            out.append(len(words) - 1)
    return out


def fmt_srt(t):
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def main():
    S = load_script()
    t = S["lead_in"]
    scenes_out, lines_out, chunks_out, marks = [], [], [], {}
    narr_parts = []
    for si, sc in enumerate(S["scenes"]):
        if si > 0:
            t += S["gap_scene"]
        first_start = None
        for li, ln in enumerate(sc["lines"]):
            if li > 0:
                t += S["gap_line"]
            t += ln.get("pause_before", 0.0)
            meta = json.loads((LINES / f"{ln['id']}.json").read_text())
            if meta["text"] != clean_tts(ln["tts"]):
                raise SystemExit(f"{ln['id']}: clip is stale, run tools/tts.py")
            words = meta["words"]
            start, dur = t, meta["dur"]
            first_start = start if first_start is None else first_start
            tts_clean = clean_tts(ln["tts"])
            for name, sub in ln.get("marks", {}).items():
                wi = word_index_of(tts_clean, words, sub)
                marks[f"{ln['id']}.{name}"] = round(start + max(0.0, words[wi]["t"]), 3)
            caps = split_chunks(ln["caption"])
            cst = chunk_starts(ln["tts"], words)
            if len(caps) != len(cst):
                raise SystemExit(f"{ln['id']}: caption/tts chunk count differs")
            for ci, cap in enumerate(caps):
                c0 = start + (0.0 if ci == 0 else max(0.0, words[cst[ci]]["t"] - 0.05))
                c1 = start + (dur if ci == len(caps) - 1 else max(0.0, words[cst[ci + 1]]["t"] - 0.05))
                chunks_out.append({"line": ln["id"], "scene": sc["id"], "text": cap, "t0": round(c0, 3),
                                   "t1": round(c1, 3), "hl": ln.get("highlight", []),
                                   "nocap": bool(ln.get("nocap"))})
            marks[f"{ln['id']}.start"] = round(start, 3)
            marks[f"{ln['id']}.end"] = round(start + dur, 3)
            lines_out.append({"id": ln["id"], "scene": sc["id"], "t0": round(start, 3), "t1": round(start + dur, 3),
                              "words": [{"w": w["w"], "t": round(start + w["t"], 3)} for w in words]})
            narr_parts.append((start, ln["id"]))
            t = start + dur + ln.get("pause_after", 0.0)
        scenes_out.append({"id": sc["id"], "kicker": sc.get("kicker"), "title": sc.get("title"),
                           "tone": sc.get("tone", "gain"), "accent_mark": sc.get("accent_mark"),
                           "first": round(first_start, 3), "last_end": round(t, 3)})
    total = t + S["tail"]
    # scene windows: each scene starts SCENE_LEAD before its first word (first scene at 0)
    for i, sc in enumerate(scenes_out):
        sc["t0"] = 0.0 if i == 0 else round(sc["first"] - SCENE_LEAD, 3)
    for i, sc in enumerate(scenes_out):
        sc["t1"] = round(scenes_out[i + 1]["t0"], 3) if i + 1 < len(scenes_out) else round(total, 3)
    TL = {"fps": FPS, "duration": round(total, 3), "xfade": XFADE, "scenes": scenes_out,
          "lines": lines_out, "chunks": chunks_out, "marks": marks}
    (ROOT / "build").mkdir(exist_ok=True)
    (ROOT / "build" / "timeline.json").write_text(json.dumps(TL, indent=1, ensure_ascii=False))
    (ROOT / "web" / "timeline.js").write_text("window.TL = " + json.dumps(TL, ensure_ascii=False) + ";\n")

    # narration stem
    n = int(np.ceil(total * SR))
    narr = np.zeros(n, np.float32)
    for start, lid in narr_parts:
        x, sr = read_wav(LINES / f"{lid}.wav")
        assert sr == SR
        a = int(round(start * SR))
        narr[a:a + len(x)] += x[: max(0, n - a)]
    write_wav(ROOT / "audio" / "narration.wav", narr, SR)

    # captions: one cue per chunk; extend each cue a little into the following silence
    out = ROOT / "out"
    out.mkdir(exist_ok=True)
    srt, vtt = [], ["WEBVTT", ""]
    for i, c in enumerate(chunks_out):
        nxt = chunks_out[i + 1]["t0"] if i + 1 < len(chunks_out) else total
        e = min(c["t1"] + 0.6, nxt - 0.04)
        text = c["text"]
        srt += [str(i + 1), f"{fmt_srt(c['t0'])} --> {fmt_srt(e)}", text, ""]
        vtt += [f"{fmt_srt(c['t0']).replace(',', '.')} --> {fmt_srt(e).replace(',', '.')}", text, ""]
    (out / "ZGCM-1.5_intro.srt").write_text("\n".join(srt), encoding="utf-8")
    (out / "ZGCM-1.5_intro.vtt").write_text("\n".join(vtt), encoding="utf-8")

    print(f"duration {total:.2f}s ({int(total // 60)}:{total % 60:05.2f}), {len(lines_out)} lines, "
          f"{len(chunks_out)} caption cues")
    for sc in scenes_out:
        print(f"  {sc['id']:11s} {sc['t0']:7.2f} -> {sc['t1']:7.2f}  ({sc['t1'] - sc['t0']:5.2f}s)")


if __name__ == "__main__":
    main()
