"""Reading, writing and shaping the audio that goes in and out of the model."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

SAMPLE_RATE = 24000
AUDIO_SUFFIXES = (".wav", ".flac", ".ogg", ".opus", ".mp3", ".m4a")


def read(path: str | Path) -> tuple[np.ndarray, int]:
    """Read any file libsndfile understands and return mono float32 samples."""
    data, rate = sf.read(str(path), dtype="float32", always_2d=True)
    return data.mean(axis=1), rate


def write(path: str | Path, samples: np.ndarray, rate: int = SAMPLE_RATE) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(samples, -1.0, 1.0), rate)
    return path


def duration(samples: np.ndarray, rate: int = SAMPLE_RATE) -> float:
    return len(samples) / float(rate)


def trim_silence(samples: np.ndarray, rate: int = SAMPLE_RATE, threshold: float = 0.01, pad_ms: int = 80) -> np.ndarray:
    """Cut leading and trailing silence so the model hears speech, not room tone."""
    if samples.size == 0:
        return samples
    loud = np.flatnonzero(np.abs(samples) > threshold)
    if loud.size == 0:
        return samples
    pad = int(rate * pad_ms / 1000)
    return samples[max(0, loud[0] - pad) : min(len(samples), loud[-1] + pad)]


def normalize(samples: np.ndarray, peak: float = 0.9) -> np.ndarray:
    top = float(np.max(np.abs(samples))) if samples.size else 0.0
    if top < 1e-6:
        return samples
    return samples * (peak / top)


def select_window(samples: np.ndarray, rate: int = SAMPLE_RATE, seconds: float = 25.0, frame_ms: int = 30) -> np.ndarray:
    """Pick the densest stretch of speech from a long recording.

    The model conditions on about half a minute no matter how much you give it, so a
    minute-long file is better spent on its best 25 seconds than on its first 25.
    """
    window = int(seconds * rate)
    if len(samples) <= window:
        return samples
    frame = max(1, int(rate * frame_ms / 1000))
    frames = len(samples) // frame
    energy = np.sqrt((samples[: frames * frame].reshape(frames, frame) ** 2).mean(axis=1))
    steps = max(1, window // frame)
    rolling = np.convolve(energy, np.ones(steps) / steps, mode="valid")
    start = int(np.argmax(rolling)) * frame
    return samples[start : start + window]


def prepare_reference(source: str | Path, target: str | Path, window_seconds: float = 25.0) -> Path:
    """Trim, window and level a reference clip, keeping its own sample rate.

    The model resamples the reference itself, so there is no reason to do it twice.
    """
    samples, rate = read(source)
    samples = select_window(samples, rate, window_seconds)
    return write(target, normalize(trim_silence(samples, rate)), rate)


def to_ogg(wav_path: str | Path, ogg_path: str | Path | None = None, bitrate: str = "32k") -> Path | None:
    """Voice notes sent in chat are ogg/opus. Returns None when ffmpeg is missing."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return None
    wav_path = Path(wav_path)
    ogg_path = Path(ogg_path) if ogg_path else wav_path.with_suffix(".ogg")
    command = [
        ffmpeg, "-y", "-loglevel", "error",
        "-i", str(wav_path),
        "-c:a", "libopus", "-b:a", bitrate,
        str(ogg_path),
    ]
    subprocess.run(command, check=True)
    return ogg_path
