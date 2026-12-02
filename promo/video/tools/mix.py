#!/usr/bin/env python3
"""Mix narration + music and master to -16 LUFS / <= -1.5 dBTP.

  audio/narration.wav (mono) + audio/music.wav (stereo)
  -> audio/mix_premaster.wav (music under the voice, ducked during speech)
  -> audio/mix_master.wav   (ffmpeg loudnorm, two-pass, linear)

Music sits MUSIC_REL dB under the voice (integrated loudness), dips DUCK_DB further while the
voice speaks, and lifts SWELL_DB in longer pauses (intro, title card, end card).
"""
import json, re, subprocess, sys
from pathlib import Path
import numpy as np
from scipy import signal, ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, FF, read_wav, write_wav  # noqa: E402

SR = 48000
MUSIC_REL = -18.0
DUCK_DB = -5.0
SWELL_DB = 4.0
TARGET_I, TARGET_TP = -16.0, -1.5


def kweight(x):
    b1, a1 = [1.53512485958697, -2.69169618940638, 1.19839281085285], [1.0, -1.69065929318241, 0.73248077421585]
    b2, a2 = [1.0, -2.0, 1.0], [1.0, -1.99004745483398, 0.99007225036621]
    return signal.lfilter(b2, a2, signal.lfilter(b1, a1, x, axis=0), axis=0)


def lufs(x):
    """ITU-R BS.1770-4 integrated loudness (x: n x ch)."""
    y = kweight(x)
    blk, hop = int(0.4 * SR), int(0.1 * SR)
    n = 1 + (len(y) - blk) // hop
    ms = np.array([np.sum(np.mean(y[i * hop:i * hop + blk] ** 2, axis=0)) for i in range(n)])
    L = -0.691 + 10 * np.log10(ms + 1e-20)
    g = ms[L > -70]
    rel = -0.691 + 10 * np.log10(np.mean(g)) - 10
    g2 = ms[(L > -70) & (L > rel)]
    return -0.691 + 10 * np.log10(np.mean(g2))


def speech_activity(v):
    w = int(0.01 * SR); nf = len(v) // w
    r = np.sqrt(np.mean(v[: nf * w].reshape(nf, w) ** 2, 1) + 1e-12)
    db = 20 * np.log10(r)
    act = (db > db.max() - 38).astype(float)
    act = ndimage.maximum_filter1d(act, 25)        # bridge short gaps between words (250 ms)
    out = np.zeros_like(act); a = 0.0
    for i, x in enumerate(act):                     # fast attack, slow release
        k = 0.35 if x > a else 0.045
        a += k * (x - a); out[i] = a
    # long pauses: no speech within +-0.9 s
    quiet = 1 - ndimage.maximum_filter1d(act, 180)
    sw = signal.lfilter([0.02], [1, -0.98], quiet)
    return out, sw, nf, w


def limiter(x, ceiling_db, look=0.005, release=0.08):
    """lookahead peak limiter using 4x-oversampled peaks (true-peak aware)."""
    c = 10 ** (ceiling_db / 20)
    up = signal.resample_poly(x, 4, 1, axis=0)
    pk = np.max(np.abs(up), axis=1).reshape(-1, 4).max(1)[: len(x)]
    g = np.minimum(1.0, c / np.maximum(pk, 1e-9))
    L = int(look * SR)
    g = ndimage.minimum_filter1d(g, 2 * L + 1)
    # smooth: instant attack (already via lookahead min), exponential release
    rel = np.exp(-1 / (release * SR))
    gs = signal.lfilter([1 - rel], [1, -rel], 1 - g)
    gs = 1 - np.maximum(gs, 1 - g)
    return x * gs[:, None], float(20 * np.log10(gs.min()))


def ff_loudnorm_pass1(path):
    r = subprocess.run([FF, "-hide_banner", "-nostats", "-i", str(path), "-af",
                        f"loudnorm=I={TARGET_I}:TP={TARGET_TP}:LRA=20:print_format=json", "-f", "null", "-"],
                       capture_output=True, text=True)
    js = json.loads(re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", r.stderr, re.S).group(0))
    return js


def main():
    v, sr = read_wav(ROOT / "audio" / "narration.wav"); assert sr == SR
    m, sr = read_wav(ROOT / "audio" / "music.wav"); assert sr == SR
    n = min(len(v), len(m))
    v, m = v[:n], m[:n]
    V = np.stack([v, v], 1)
    lv, lm = lufs(V), lufs(m)
    gm = 10 ** ((lv + MUSIC_REL - lm) / 20)
    act, sw, nf, w = speech_activity(v)
    gdb = DUCK_DB * act + SWELL_DB * sw
    tf = (np.arange(nf) + 0.5) * w
    gain = 10 ** (np.interp(np.arange(n), tf, gdb) / 20)
    M = m * gm * gain[:, None]
    mix = V + M
    write_wav(ROOT / "audio" / "mix_premaster.wav", mix.astype(np.float32), SR)
    # pre-gain to target, then true-peak limit so loudnorm can stay linear
    mix *= 10 ** ((TARGET_I - lufs(mix)) / 20)
    mix, gr = limiter(mix, TARGET_TP - 0.6)
    pre = ROOT / "build" / "mix_prelimited.wav"
    write_wav(pre, mix.astype(np.float32), SR)
    js = ff_loudnorm_pass1(pre)
    af = (f"loudnorm=I={TARGET_I}:TP={TARGET_TP}:LRA=20:measured_I={js['input_i']}:measured_TP={js['input_tp']}:"
          f"measured_LRA={js['input_lra']}:measured_thresh={js['input_thresh']}:offset={js['target_offset']}:linear=true:print_format=json")
    out = ROOT / "audio" / "mix_master.wav"
    r = subprocess.run([FF, "-hide_banner", "-nostats", "-y", "-i", str(pre), "-af", af, "-ar", str(SR), "-c:a", "pcm_s24le", str(out)],
                       capture_output=True, text=True)
    js2 = json.loads(re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", r.stderr, re.S).group(0))
    print(f"voice {lv:.2f} LUFS, music (raw) {lm:.2f} LUFS -> music gain {20 * np.log10(gm):+.2f} dB (rel {MUSIC_REL} dB, duck {DUCK_DB} dB, swell +{SWELL_DB} dB)")
    print(f"limiter max gain reduction {gr:.2f} dB")
    print(f"loudnorm pass 1: I={js['input_i']} TP={js['input_tp']} LRA={js['input_lra']}")
    print(f"loudnorm pass 2: normalization_type={js2['normalization_type']} output I={js2['output_i']} TP={js2['output_tp']} LRA={js2['output_lra']}")


if __name__ == "__main__":
    main()
