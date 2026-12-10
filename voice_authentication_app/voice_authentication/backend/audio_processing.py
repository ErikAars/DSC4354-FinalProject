"""
Shared audio I/O and preprocessing.

Both models consume the same normalized representation: a mono float32
numpy array at config.TARGET_SAMPLE_RATE. Keeping this in one place
guarantees the registered and submitted recordings are preprocessed
identically.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Union

import librosa
import numpy as np
import soundfile as sf

import config

AudioSource = Union[str, Path, bytes, io.BytesIO]


class AudioError(ValueError):
    """Raised when audio can't be loaded or fails basic quality checks."""


@dataclass
class ProcessedAudio:
    waveform: np.ndarray       # mono float32, TARGET_SAMPLE_RATE
    sample_rate: int
    duration_sec: float
    original_duration_sec: float


def _to_buffer(source: AudioSource):
    """Normalize the different input types into something librosa can read."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise AudioError(f"Audio file not found: {path}")
        return str(path)
    if isinstance(source, bytes):
        return io.BytesIO(source)
    if hasattr(source, "read"):
        data = source.read()
        if hasattr(source, "seek"):
            source.seek(0)
        return io.BytesIO(data)
    raise AudioError(f"Unsupported audio source type: {type(source)!r}")


def load_audio(source: AudioSource, sample_rate: int = config.TARGET_SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """Load any common audio format as mono float32 at `sample_rate`."""
    buf = _to_buffer(source)
    try:
        # soundfile first: fast, exact for WAV/FLAC/OGG
        data, sr = sf.read(buf, dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=1)
        if sr != sample_rate:
            data = librosa.resample(data, orig_sr=sr, target_sr=sample_rate)
    except Exception:
        # Fall back to librosa/audioread for MP3/M4A etc. (needs ffmpeg)
        if hasattr(buf, "seek"):
            buf.seek(0)
        try:
            data, _ = librosa.load(buf, sr=sample_rate, mono=True)
        except Exception as exc:  # noqa: BLE001
            raise AudioError(
                f"Could not decode audio ({exc}). Use WAV, or install ffmpeg for MP3/M4A."
            ) from exc
    return np.asarray(data, dtype=np.float32), sample_rate


def preprocess(source: AudioSource) -> ProcessedAudio:
    """Load + clean audio exactly the same way for every model and recording."""
    wav, sr = load_audio(source)
    original_duration = len(wav) / sr

    if wav.size == 0 or not np.isfinite(wav).all():
        raise AudioError("Audio is empty or contains invalid samples.")

    if config.TRIM_SILENCE:
        trimmed, _ = librosa.effects.trim(wav, top_db=config.TRIM_TOP_DB)
        if trimmed.size > 0:
            wav = trimmed

    max_len = int(config.MAX_DURATION_SEC * sr)
    if len(wav) > max_len:
        wav = wav[:max_len]

    duration = len(wav) / sr
    if duration < config.MIN_DURATION_SEC:
        raise AudioError(
            f"Recording has only {duration:.1f}s of speech; need at least "
            f"{config.MIN_DURATION_SEC:.1f}s. Please record the full prompt."
        )

    peak = float(np.max(np.abs(wav)))
    if peak < 1e-4:
        raise AudioError("Recording is silent. Check your microphone.")
    if config.NORMALIZE_AUDIO:
        wav = wav * (config.NORMALIZE_PEAK / peak)

    return ProcessedAudio(
        waveform=wav.astype(np.float32),
        sample_rate=sr,
        duration_sec=duration,
        original_duration_sec=original_duration,
    )


def save_wav(source: AudioSource, dest: Union[str, Path], sample_rate: int = config.TARGET_SAMPLE_RATE) -> Path:
    """Convert any input to a 16 kHz mono 16-bit WAV on disk (unprocessed apart from resampling)."""
    wav, sr = load_audio(source, sample_rate)
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dest), wav, sr, subtype="PCM_16")
    return dest


def to_wav_bytes(source: AudioSource, sample_rate: int = config.TARGET_SAMPLE_RATE) -> bytes:
    """Return 16 kHz mono WAV bytes (used for download buttons)."""
    wav, sr = load_audio(source, sample_rate)
    out = io.BytesIO()
    sf.write(out, wav, sr, format="WAV", subtype="PCM_16")
    return out.getvalue()


def timestamped_name(prefix: str) -> str:
    safe = "".join(c for c in prefix if c.isalnum() or c in "-_") or "recording"
    return f"{safe}_{datetime.now():%Y%m%d_%H%M%S_%f}"[:-3] + ".wav"
