#!/usr/bin/env python3
"""Synthesize one narration clip per script line with edge-tts.

Writes audio/lines/<id>.mp3, <id>.wav (48 kHz mono float, silence-trimmed) and
<id>.json (word timings relative to the trimmed clip, duration, cache key).
A line is re-synthesized only when its tts text / voice / rate / pitch changes.

usage: python tools/tts.py [--force] [--prune] [line_id ...]
"""
import asyncio, hashlib, json, sys, types, subprocess, time, inspect
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from common import FF, load_script, clean_tts, read_wav, write_wav  # noqa: E402

LINES = ROOT / "audio" / "lines"
FMT = "audio-24khz-96kbitrate-mono-mp3"   # 2x the edge-tts default bitrate
SR = 48000


def patched_communicate():
    """edge-tts hard-codes a 48 kbps stream; swap in the 96 kbps variant."""
    import edge_tts.communicate as cm
    src = inspect.getsource(cm)
    if "audio-24khz-48kbitrate-mono-mp3" not in src:
        return cm.Communicate
    src = src.replace("audio-24khz-48kbitrate-mono-mp3", FMT)
    mod = types.ModuleType("edge_tts_communicate_96k")
    mod.__dict__.update(cm.__dict__)
    exec(compile(src, cm.__file__, "exec"), mod.__dict__)
    mod.MP3_BITRATE_BPS = 96_000
    return mod.Communicate


async def synth(Comm, text, voice, rate, pitch, mp3_path):
    c = Comm(text, voice, rate=rate, pitch=pitch, boundary="WordBoundary")
    words, audio = [], bytearray()
    async for ch in c.stream():
        if ch["type"] == "audio":
            audio += ch["data"]
        elif ch["type"] == "WordBoundary":
            words.append({"t": ch["offset"] / 1e7, "d": ch["duration"] / 1e7, "w": ch["text"]})
    if not audio:
        raise RuntimeError("no audio")
    mp3_path.write_bytes(bytes(audio))
    return words


def decode(mp3, wav):
    subprocess.run([FF, "-v", "error", "-y", "-i", str(mp3), "-ac", "1", "-ar", str(SR),
                    "-c:a", "pcm_f32le", str(wav)], check=True)


def trim(x, words):
    """Trim leading/trailing silence (keep 25 ms / 90 ms pads); shift word times."""
    win = int(0.010 * SR)
    n = len(x) // win
    rms = np.sqrt(np.mean(x[: n * win].reshape(n, win) ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(rms + 1e-9)
    thr = max(db.max() - 45, -60)
    on = np.where(db > thr)[0]
    a = max(0, on[0] * win - int(0.025 * SR))
    b = min(len(x), (on[-1] + 1) * win + int(0.090 * SR))
    y = x[a:b].copy()
    f = int(0.004 * SR)  # tiny fades against clicks
    y[:f] *= np.linspace(0, 1, f)
    y[-f:] *= np.linspace(1, 0, f)
    shift = a / SR
    w2 = [{**w, "t": round(w["t"] - shift, 4)} for w in words]
    return y, w2, shift


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    force = "--force" in sys.argv
    S = load_script()
    voice, rate, pitch = S["voice"], S["rate"], S["pitch"]
    LINES.mkdir(parents=True, exist_ok=True)
    Comm = patched_communicate()
    ids = {ln["id"] for sc in S["scenes"] for ln in sc["lines"]}
    if "--prune" in sys.argv:  # drop clips of lines that left the script
        for f in LINES.iterdir():
            if f.name.split(".")[0] not in ids:
                f.unlink()
                print("  - pruned", f.name)
    for sc in S["scenes"]:
        for ln in sc["lines"]:
            lid = ln["id"]
            if args and lid not in args:
                continue
            text = clean_tts(ln["tts"])
            key = hashlib.sha1(json.dumps([text, voice, rate, pitch, FMT]).encode()).hexdigest()[:16]
            meta_p = LINES / f"{lid}.json"
            if not force and meta_p.exists():
                old = json.loads(meta_p.read_text())
                if old.get("key") == key and (LINES / f"{lid}.wav").exists():
                    print(f"  = {lid:8s} {old['dur']:6.2f}s (cached)")
                    continue
                if old.get("key") == key and (LINES / f"{lid}.mp3").exists():
                    # the repo ships mp3 + json only: rebuild the trimmed wav offline
                    raw = LINES / f"{lid}.raw.wav"
                    decode(LINES / f"{lid}.mp3", raw)
                    x, _ = read_wav(raw)
                    y, _, _ = trim(x, [])
                    write_wav(LINES / f"{lid}.wav", y, SR)
                    raw.unlink()
                    print(f"  = {lid:8s} {old['dur']:6.2f}s (restored from cached mp3)")
                    continue
            mp3 = LINES / f"{lid}.mp3"
            for attempt in range(6):
                try:
                    words = asyncio.run(asyncio.wait_for(synth(Comm, text, voice, rate, pitch, mp3), 75))
                    break
                except Exception as e:  # service hiccups / rate limiting
                    print(f"  ! {lid} attempt {attempt + 1}: {type(e).__name__}: {str(e)[:90]}")
                    time.sleep(2 + 3 * attempt)
            else:
                raise SystemExit(f"TTS failed for {lid}")
            raw = LINES / f"{lid}.raw.wav"
            decode(mp3, raw)
            x, _ = read_wav(raw)
            y, words2, shift = trim(x, words)
            write_wav(LINES / f"{lid}.wav", y, SR)
            raw.unlink()
            dur = len(y) / SR
            meta_p.write_text(json.dumps({"id": lid, "key": key, "dur": round(dur, 4), "trim": round(shift, 4),
                                          "text": text, "words": words2}, indent=1))
            print(f"  + {lid:8s} {dur:6.2f}s  {len(words2)} words")
            time.sleep(0.6)


if __name__ == "__main__":
    main()
