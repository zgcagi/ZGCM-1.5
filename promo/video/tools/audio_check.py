#!/usr/bin/env python3
"""Numeric audio checks: peak, clipping, DC, band energy, envelope smoothness, click detection.
usage: python tools/audio_check.py file.wav [--speech]"""
import sys
from pathlib import Path
import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import read_wav  # noqa: E402


def main():
    x, sr = read_wav(sys.argv[1])
    if x.ndim == 1: x = x[:, None]
    print(f"{sys.argv[1]}: {x.shape[0] / sr:.2f}s, {x.shape[1]} ch, {sr} Hz")
    pk = np.max(np.abs(x)); print(f"  peak {20 * np.log10(pk + 1e-12):6.2f} dBFS   clipped samples {int(np.sum(np.abs(x) >= 0.999))}")
    print(f"  DC offset {np.mean(x, 0)}")
    if x.shape[1] == 2:
        c = np.corrcoef(x[:, 0], x[:, 1])[0, 1]; print(f"  L/R correlation {c:.3f}")
    m = x.mean(1)
    f, P = signal.welch(m, sr, nperseg=8192)
    tot = np.sum(P)
    bands = [(20, 60), (60, 250), (250, 1000), (1000, 3000), (3000, 6000), (6000, 12000), (12000, 24000)]
    print("  band energy:", "  ".join(f"{a}-{b}Hz {10 * np.log10(np.sum(P[(f >= a) & (f < b)]) / tot + 1e-15):6.1f}dB" for a, b in bands))
    cen = np.sum(f * P) / tot; print(f"  spectral centroid {cen:.0f} Hz")
    # short-term RMS (50 ms) smoothness
    w = int(0.05 * sr); nfr = len(m) // w
    r = np.sqrt(np.mean(m[: nfr * w].reshape(nfr, w) ** 2, 1) + 1e-12)
    db = 20 * np.log10(r + 1e-9)
    act = db > (db.max() - 50)
    jumps = np.abs(np.diff(db))[act[1:] & act[:-1]]
    print(f"  50ms RMS: max {db.max():.1f} dB, max frame-to-frame jump {jumps.max():.2f} dB, 99th pct {np.percentile(jumps, 99):.2f} dB")
    # click detector: high-passed (>7 kHz) sample peaks vs local RMS of the full signal
    b, a = signal.butter(4, 7000 / (sr / 2), "high")
    hp = signal.lfilter(b, a, m)
    hw = int(0.01 * sr); nh = len(hp) // hw
    hpk = np.max(np.abs(hp[: nh * hw].reshape(nh, hw)), 1)
    loc = np.sqrt(np.mean(m[: nh * hw].reshape(nh, hw) ** 2, 1)) + 1e-6
    ratio = hpk / loc
    bad = np.where((ratio > 1.0) & (hpk > 0.005))[0]
    print(f"  click candidates (HF peak > local RMS): {len(bad)}" + (f" first at {bad[:8] * 0.01}" if len(bad) else ""))


if __name__ == "__main__":
    main()
