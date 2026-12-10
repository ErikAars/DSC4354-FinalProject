"""
Stage 2 - Voice identity verification.

Uses SpeechBrain's ECAPA-TDNN speaker-embedding model. Each recording becomes
a 192-dim embedding that captures *who* is speaking, not *what* is said, so
the registered sample and the submitted prompt can be different sentences.

To swap in another embedding model, subclass `BaseSpeakerEncoder`, implement
`embed()`, and return it from `get_encoder()`.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

import config
from backend.audio_processing import ProcessedAudio, preprocess


@dataclass
class SpeakerResult:
    username: str
    similarity: float        # raw cosine, -1..1
    threshold: float
    passed: bool
    model_id: str

    @property
    def similarity_pct(self) -> float:
        s = self.similarity
        if config.SIMILARITY_DISPLAY == "clipped":
            s = max(s, 0.0)
        return round(s * 100, 1)

    @property
    def threshold_pct(self) -> float:
        return round(self.threshold * 100, 1)


class BaseSpeakerEncoder(ABC):
    model_id: str = "base"

    @abstractmethod
    def embed(self, audio: ProcessedAudio) -> np.ndarray:
        """Return a 1-D speaker embedding."""


class SpeechBrainEncoder(BaseSpeakerEncoder):
    def __init__(self, model_id: str = config.SPEAKER_MODEL_ID, device: str = config.DEVICE):
        import torch
        try:  # SpeechBrain >= 1.0
            from speechbrain.inference.speaker import EncoderClassifier
        except ImportError:  # SpeechBrain 0.5.x
            from speechbrain.pretrained import EncoderClassifier

        self.torch = torch
        self.model_id = model_id
        savedir = str(config.MODEL_CACHE_DIR / model_id.replace("/", "__"))
        kwargs = dict(source=model_id, savedir=savedir, run_opts={"device": device})
        try:
            # COPY avoids the symlink-permission error SpeechBrain hits on Windows
            from speechbrain.utils.fetching import LocalStrategy
            kwargs["local_strategy"] = LocalStrategy.COPY
        except ImportError:
            pass
        self.model = EncoderClassifier.from_hparams(**kwargs)
        self.model.eval()

    def embed(self, audio: ProcessedAudio) -> np.ndarray:
        torch = self.torch
        wav = torch.from_numpy(audio.waveform).float().unsqueeze(0)
        with torch.inference_mode():
            emb = self.model.encode_batch(wav)
        return emb.squeeze().cpu().numpy().astype(np.float32)


# ---------------------------------------------------------------------------
# Factory + embedding cache for registered voices
# ---------------------------------------------------------------------------
_ENCODER: BaseSpeakerEncoder | None = None
_REG_CACHE: dict[tuple[str, float, str], np.ndarray] = {}


def get_encoder() -> BaseSpeakerEncoder:
    global _ENCODER
    if _ENCODER is None:
        _ENCODER = SpeechBrainEncoder()
    return _ENCODER


def set_encoder(encoder: BaseSpeakerEncoder) -> None:
    global _ENCODER
    _ENCODER = encoder
    _REG_CACHE.clear()


def embed_registered(voice_file: str | Path) -> np.ndarray:
    """Embed a registered sample, cached by (path, mtime, model)."""
    path = Path(voice_file)
    enc = get_encoder()
    key = (str(path.resolve()), path.stat().st_mtime, enc.model_id)
    if key not in _REG_CACHE:
        _REG_CACHE[key] = enc.embed(preprocess(path))
    return _REG_CACHE[key]


def compare(emb_a: np.ndarray, emb_b: np.ndarray) -> float:
    return float(cosine_similarity(emb_a.reshape(1, -1), emb_b.reshape(1, -1))[0, 0])


def verify_speaker(
    username: str,
    submitted: ProcessedAudio,
    registered_voice_file: str | Path,
    threshold: float | None = None,
) -> SpeakerResult:
    """Public entry point used by the pipeline."""
    threshold = config.SPEAKER_THRESHOLD if threshold is None else threshold
    enc = get_encoder()
    reg_emb = embed_registered(registered_voice_file)
    sub_emb = enc.embed(submitted)
    sim = compare(reg_emb, sub_emb)
    return SpeakerResult(
        username=username,
        similarity=sim,
        threshold=threshold,
        passed=sim >= threshold,
        model_id=enc.model_id,
    )
