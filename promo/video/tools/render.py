#!/usr/bin/env python3
"""Render video frames in parallel worker processes, then encode + mux.

usage:
  python tools/render.py preview [FPS]   -> build/preview.mp4 (low fps, 960x540, with the master mix)
  python tools/render.py final           -> out/ZGCM-1.5_intro.mp4 (1080p30) + out/ZGCM-1.5_intro_720p.mp4
  python tools/render.py encode          -> re-encode both MP4s from build/master_rgb.mkv + audio/mix_master.wav

Frames are captured by WORKERS headless Chromium pages over disjoint frame ranges, each piped into
a lossless RGB x264 intermediate (build/seg_*.mkv); segments are concatenated, encoded and muxed.
Progress is logged to build/render_<n>.log.
"""
import subprocess, sys, time, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, FF  # noqa: E402

PY = sys.executable
B = ROOT / "build"
OUT = ROOT / "out"
WORKERS = 4


def duration():
    return json.loads((B / "timeline.json").read_text())["duration"]


def capture_segments(fps, tag, jpeg=False):
    dur = duration()
    n = int(round(dur * fps))
    cuts = [round(i * n / WORKERS) for i in range(WORKERS + 1)]
    procs, segs = [], []
    for i in range(WORKERS):
        seg = B / f"seg_{tag}_{i}.mkv"
        segs.append(seg)
        a, b = cuts[i] / fps, cuts[i + 1] / fps
        cmd = [PY, str(ROOT / "tools" / "capture.py"), "video", str(seg), str(fps), "--from", f"{a:.6f}", "--to", f"{b:.6f}",
               "--log", str(B / f"render_{tag}_{i}.log")] + (["--jpeg"] if jpeg else [])
        procs.append(subprocess.Popen(cmd))
    t0 = time.time()
    for p in procs:
        p.wait()
        if p.returncode:
            raise SystemExit("capture worker failed")
    print(f"captured {n} frames in {time.time() - t0:.0f}s")
    lst = B / f"segs_{tag}.txt"
    lst.write_text("".join(f"file '{s}'\n" for s in segs))
    return lst, n


def main():
    mode = sys.argv[1]
    audio = ROOT / "audio" / "mix_master.wav"
    if mode == "preview":
        fps = float(sys.argv[2]) if len(sys.argv) > 2 else 2
        lst, n = capture_segments(fps, "prev", jpeg=True)
        out = B / "preview.mp4"
        subprocess.run([FF, "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-i", str(audio),
                        "-vf", "scale=960:540:flags=lanczos:out_range=tv:out_color_matrix=bt709,format=yuv420p,fps=10",
                        "-c:v", "libx264", "-crf", "26", "-preset", "fast", "-colorspace", "bt709", "-c:a", "aac", "-b:a", "128k", "-shortest", str(out)], check=True)
        print("preview ->", out)
    elif mode == "final":
        lst, n = capture_segments(30, "final")
        master = B / "master_rgb.mkv"
        subprocess.run([FF, "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(master)], check=True)
        encode(master, audio)


def encode(master, audio):
    OUT.mkdir(exist_ok=True)
    # 1080p30 H.264 High, CRF 18, BT.709 tags, faststart, AAC 48 kHz stereo 192k
    out = OUT / "ZGCM-1.5_intro.mp4"
    tags = "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709"
    vf = "scale=out_range=tv:out_color_matrix=bt709,format=yuv420p," + tags
    subprocess.run([FF, "-v", "error", "-y", "-i", str(master), "-i", str(audio), "-map", "0:v", "-map", "1:a",
                    "-vf", vf, "-c:v", "libx264", "-profile:v", "high", "-preset", "slow", "-crf", "18",
                    "-tune", "animation", "-x264-params", "aq-mode=3:colorprim=bt709:transfer=bt709:colormatrix=bt709", "-g", "60",
                    "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
                    "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", "-movflags", "+faststart", "-shortest", str(out)], check=True)
    print("final ->", out, f"{out.stat().st_size / 1e6:.1f} MB")
    out7 = OUT / "ZGCM-1.5_intro_720p.mp4"
    vf7 = "scale=1280:720:flags=lanczos:out_range=tv:out_color_matrix=bt709,format=yuv420p," + tags
    subprocess.run([FF, "-v", "error", "-y", "-i", str(master), "-i", str(audio), "-map", "0:v", "-map", "1:a",
                    "-vf", vf7, "-c:v", "libx264", "-profile:v", "high", "-preset", "veryslow", "-crf", "24",
                    "-tune", "animation", "-x264-params", "aq-mode=3:colorprim=bt709:transfer=bt709:colormatrix=bt709", "-g", "60",
                    "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
                    "-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-ac", "2", "-movflags", "+faststart", "-shortest", str(out7)], check=True)
    print("web ->", out7, f"{out7.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    if sys.argv[1] == "encode":
        encode(B / "master_rgb.mkv", ROOT / "audio" / "mix_master.wav")
    else:
        main()
