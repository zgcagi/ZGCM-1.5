#!/usr/bin/env python3
"""Synthesize the ambient music bed (48 kHz stereo float) -> audio/music.wav

Warm slow-attack pad chords that change at scene boundaries (harmony follows the story:
open/bright for method and results, darker for robustness and limits, resolving at the end),
a soft sub, sparse mallet tones, and a synthetic convolution reverb. Deterministic (seeded).
All note envelopes are raised-cosine attacks/releases, so chord changes crossfade without clicks.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, write_wav  # noqa: E402

SR = 48000
RNG = np.random.default_rng(15)


def hz(name):
    names = {"C": 0, "C#": 1, "D": 2, "D#": 3, "E": 4, "F": 5, "F#": 6, "G": 7, "G#": 8, "A": 9, "A#": 10, "B": 11}
    n, o = name[:-1], int(name[-1])
    return 440.0 * 2 ** ((names[n] + 12 * (o + 1) - 69) / 12)


CHORDS = {
    "Dadd9": ["D3", "A3", "E4", "F#4"],
    "Dmaj9": ["D3", "A3", "C#4", "E4", "F#4"],
    "Gmaj9": ["G2", "D3", "F#3", "A3", "B3"],
    "A6sus": ["A2", "E3", "B3", "D4", "F#4"],
    "Bm9": ["B2", "F#3", "A3", "C#4", "D4"],
    "Em9": ["E3", "B3", "D4", "F#4", "G4"],
    "F#m7": ["F#2", "C#3", "E3", "A3"],
    "Asus4": ["A2", "D3", "E3", "A3", "B3"],
    "A": ["A2", "E3", "A3", "C#4", "E4"],
}
# chord plan per scene: list of (fraction of scene where the chord starts, chord)
PLAN = {
    "hook": [(0.0, "Dadd9")], "title": [(0.0, "Dmaj9")],
    "method": [(0.0, "Gmaj9"), (0.5, "A6sus")], "routes": [(0.0, "Bm9")], "skills": [(0.0, "Gmaj9")],
    "results": [(0.0, "Dmaj9")], "h2h": [(0.0, "A6sus")], "heldout": [(0.0, "Bm9")], "apex": [(0.0, "Em9")],
    "limits": [(0.0, "F#m7"), (0.55, "Bm9")], "efficiency": [(0.0, "Gmaj9")], "release": [(0.0, "Asus4")],
    "end": [(0.0, "Dmaj9")],
}


def rc_env(n, a, r):
    """raised-cosine attack (a samples) and release (r samples) over n samples"""
    e = np.ones(n)
    a = min(a, n // 2); r = min(r, n - a)
    if a > 0: e[:a] = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, a))
    if r > 0: e[n - r:] = 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, r))
    return e


def pad_note(f, dur, att=2.6, rel=3.2, level=1.0):
    n = int((dur + rel) * SR)
    t = np.arange(n) / SR
    out = np.zeros((n, 2))
    for k, cents in enumerate((-7.0, 0.0, 6.0)):
        fd = f * 2 ** (cents / 1200)
        ph = RNG.uniform(0, 2 * np.pi, 8)
        tone = np.zeros(n)
        for h in range(1, 7):
            if fd * h > 3800: break
            tone += np.sin(2 * np.pi * fd * h * t + ph[h]) / h ** 1.9
        pan = (k - 1) * 0.35
        out[:, 0] += tone * (1 - pan) * 0.5
        out[:, 1] += tone * (1 + pan) * 0.5
    lfo = 1 + 0.12 * np.sin(2 * np.pi * (0.05 + 0.03 * RNG.random()) * t + RNG.uniform(0, 6.28))
    env = rc_env(n, int(att * SR), int(rel * SR)) * lfo * level
    return out * env[:, None]


def mallet(f, level):
    n = int(3.2 * SR)
    t = np.arange(n) / SR
    y = np.zeros(n)
    for mult, amp, dec in ((1.0, 1.0, 1.9), (2.0, 0.22, 0.8), (3.0, 0.07, 0.42), (4.17, 0.035, 0.22)):
        y += amp * np.sin(2 * np.pi * f * mult * t) * np.exp(-t / dec)
    y *= rc_env(n, int(0.006 * SR), int(0.4 * SR)) * level
    return y


def reverb_ir(rt60=3.4, pre=0.022):
    n = int((rt60 + 0.3) * SR)
    t = np.arange(n) / SR
    tau = rt60 / 6.91
    ir = np.zeros((n, 2))
    b, a = signal.butter(1, 3500 / (SR / 2))
    for c in range(2):
        noise = RNG.standard_normal(n)
        noise = signal.lfilter(b, a, noise)
        ir[:, c] = noise * np.exp(-t / tau)
    ir[: int(pre * SR)] = 0
    ir /= np.sqrt(np.sum(ir ** 2, axis=0, keepdims=True))
    return ir


def main():
    TL = json.loads((ROOT / "build" / "timeline.json").read_text())
    dur = TL["duration"]
    n = int(np.ceil(dur * SR))
    pad = np.zeros((n + 6 * SR, 2))
    sub = np.zeros(n + 6 * SR)
    # chord events from the scene windows
    events = []
    for sc in TL["scenes"]:
        L = sc["t1"] - sc["t0"]
        for frac, ch in PLAN[sc["id"]]:
            events.append((sc["t0"] + frac * L, ch))
    events.sort()
    for i, (t0, ch) in enumerate(events):
        t1 = events[i + 1][0] if i + 1 < len(events) else dur + 0.5
        start = max(0.0, t0 - 0.4)          # chord swells in slightly ahead of the cut
        d = t1 - start + 0.3
        first = i == 0
        for k, note in enumerate(CHORDS[ch]):
            f = hz(note)
            lvl = 0.9 if k == 0 else 0.62
            y = pad_note(f, d, att=4.5 if first else 2.4, rel=3.4, level=lvl)
            a = int(start * SR)
            pad[a:a + len(y)] += y[: len(pad) - a]
        # sub: root one octave below the lowest note, very soft
        f0 = hz(CHORDS[ch][0]) / 2
        if f0 < 50: f0 *= 2
        m = int((d + 3.0) * SR)
        tt = np.arange(m) / SR
        s = np.sin(2 * np.pi * f0 * tt) * rc_env(m, int(2.5 * SR), int(3.0 * SR)) * 0.55
        a = int(start * SR)
        sub[a:a + m] += s[: len(sub) - a]
    # mallet accents: logo moments + scene starts (soft) + sparse texture
    pent = [hz(x) for x in ("D5", "E5", "F#5", "A5", "B5", "D6")]
    hits = [(TL["marks"]["title1.name"] - 0.05, hz("A5"), 0.55), (TL["marks"]["title1.name"] + 0.32, hz("D6"), 0.4),
            (TL["marks"]["z1.start"], hz("D5"), 0.42), (TL["marks"]["z2.name"], hz("E5"), 0.40),
            (TL["marks"]["z3.gains"] - 0.05, hz("F#5"), 0.45), (TL["marks"]["z3.limit"], hz("A5"), 0.38)]
    for sc in TL["scenes"][2:-1]:
        hits.append((sc["t0"] + 0.25, pent[RNG.integers(0, 4)], 0.22))
    t = 3.0
    while t < dur - 6:
        if RNG.random() < 0.42:
            hits.append((t, pent[RNG.integers(0, len(pent))], 0.10 + 0.06 * RNG.random()))
        t += 2.4 + 1.6 * RNG.random()
    mal = np.zeros((n + 6 * SR, 2))
    for (th, f, lv) in hits:
        y = mallet(f, lv)
        a = int(th * SR)
        pan = RNG.uniform(-0.4, 0.4)
        mal[a:a + len(y), 0] += y[: len(mal) - a] * (1 - pan)
        mal[a:a + len(y), 1] += y[: len(mal) - a] * (1 + pan)
    dry = pad * 0.16 + mal * 0.13 + np.stack([sub, sub], 1) * 0.10
    # gentle tone shaping: HP 45 Hz, LP 2.8 kHz
    b, a = signal.butter(2, 45 / (SR / 2), "high")
    dry = signal.lfilter(b, a, dry, axis=0)
    b, a = signal.butter(2, 2800 / (SR / 2))
    dry = signal.lfilter(b, a, dry, axis=0)
    ir = reverb_ir()
    wet = np.stack([signal.fftconvolve(dry[:, c], ir[:, c])[: len(dry)] for c in range(2)], 1)
    mix = dry * 0.78 + wet * 0.55
    mix = mix[:n]
    # global fades: in over 2.2 s, out over the last 4.5 s (raised cosine)
    g = rc_env(n, int(2.2 * SR), int(4.5 * SR))
    mix *= g[:, None]
    mix /= np.max(np.abs(mix)) / 0.5        # peak -6 dBFS; final level is set in the mix
    write_wav(ROOT / "audio" / "music.wav", mix.astype(np.float32), SR)
    print(f"music.wav {dur:.2f}s, {len(events)} chords, {len(hits)} mallet hits")


if __name__ == "__main__":
    main()
