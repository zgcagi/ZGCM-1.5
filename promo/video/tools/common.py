"""Shared helpers for the ZGCM-1.5 intro video pipeline."""
import json, os, re
from pathlib import Path
import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parent.parent          # video/
PROMO = ROOT.parent                                     # paper-promo/
SHARED = PROMO / "shared"

# ffmpeg 7.x with libx264/libass/loudnorm: $FFMPEG, else ffmpeg on PATH, else the imageio-ffmpeg build.
def _find_ffmpeg():
    import shutil
    if os.environ.get("FFMPEG"):
        return os.environ["FFMPEG"]
    if shutil.which("ffmpeg"):
        return shutil.which("ffmpeg")
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


FF = _find_ffmpeg()

FPS = 30
W, H = 1920, 1080


def load_script():
    return json.loads((ROOT / "script.json").read_text())


def load_data():
    return json.loads((SHARED / "data.json").read_text())


def clean_tts(s):
    """Text actually sent to the voice: drop chunk separators, normalise spaces."""
    return re.sub(r"\s+", " ", s.replace("|", " ")).strip()


def split_chunks(s):
    return [c.strip() for c in s.split("|")]


def read_wav(p):
    sr, x = wavfile.read(str(p))
    if x.dtype == np.int16:
        x = x.astype(np.float32) / 32768.0
    elif x.dtype == np.int32:
        x = x.astype(np.float32) / 2147483648.0
    return x.astype(np.float32), sr


def write_wav(p, x, sr):
    wavfile.write(str(p), sr, np.asarray(x, dtype=np.float32))
