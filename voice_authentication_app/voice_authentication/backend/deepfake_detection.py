"""
Stage 1 - Audio deepfake detection.

Wraps any Hugging Face `audio-classification` checkpoint (default:
config.DEEPFAKE_MODEL_ID, a wav2vec2-based real/fake classifier).

To plug in a different detector, subclass `BaseDeepfakeDetector`, implement
`real_probability()`, and return it from `get_detector()`. Nothing else in
the app needs to change.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import re

import numpy as np

import config
from backend.audio_processing import ProcessedAudio


@dataclass
class DeepfakeResult:
    classification: str          # "REAL" or "FAKE"
    authenticity_score: float    # P(real), 0-1
    threshold: float
    passed: bool
    model_id: str
    raw_scores: dict = field(default_factory=dict)  # label -> mean prob
    n_windows: int = 1

    @property
    def authenticity_pct(self) -> float:
        return round(self.authenticity_score * 100, 1)


class BaseDeepfakeDetector(ABC):
    model_id: str = "base"

    @abstractmethod
    def real_probability(self, audio: ProcessedAudio) -> tuple[float, dict, int]:
        """Return (P(real), {label: prob}, n_windows)."""

    def detect(self, audio: ProcessedAudio, threshold: float | None = None) -> DeepfakeResult:
        threshold = config.DEEPFAKE_THRESHOLD if threshold is None else threshold
        p_real, raw, n = self.real_probability(audio)
        passed = p_real >= threshold
        return DeepfakeResult(
            classification="REAL" if passed else "FAKE",
            authenticity_score=float(p_real),
            threshold=threshold,
            passed=passed,
            model_id=self.model_id,
            raw_scores=raw,
            n_windows=n,
        )


def _label_kind(label: str) -> str | None:
    """Map a model's label string to 'real' / 'fake' / None."""
    lab = label.lower()
    tokens = set(re.split(r"[^a-z0-9]+", lab))
    for kw in config.REAL_LABEL_KEYWORDS:
        if kw in tokens or (len(kw) >= 4 and kw in lab):
            return "real"
    for kw in config.FAKE_LABEL_KEYWORDS:
        if kw in tokens or (len(kw) >= 4 and kw in lab):
            return "fake"
    return None


def _windows(wav: np.ndarray, sr: int) -> list[np.ndarray]:
    win = int(config.DEEPFAKE_WINDOW_SEC * sr)
    hop = int(config.DEEPFAKE_HOP_SEC * sr)
    if len(wav) <= win:
        return [wav]
    starts = list(range(0, len(wav) - win + 1, hop))
    if starts[-1] + win < len(wav):          # cover the tail
        starts.append(len(wav) - win)
    return [wav[s:s + win] for s in starts]


class HuggingFaceDeepfakeDetector(BaseDeepfakeDetector):
    """Any HF AutoModelForAudioClassification real/fake checkpoint."""

    def __init__(self, model_id: str = config.DEEPFAKE_MODEL_ID, device: str = config.DEVICE):
        import torch
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

        self.torch = torch
        self.model_id = model_id
        self.device = device
        cache = str(config.MODEL_CACHE_DIR / "huggingface")
        self.extractor = AutoFeatureExtractor.from_pretrained(model_id, cache_dir=cache)
        self.model = AutoModelForAudioClassification.from_pretrained(model_id, cache_dir=cache).to(device).eval()

        id2label = {int(k): v for k, v in self.model.config.id2label.items()}
        self.labels = [id2label[i] for i in range(len(id2label))]
        kinds = [_label_kind(l) for l in self.labels]
        if "real" not in kinds and "fake" not in kinds:
            raise RuntimeError(
                f"Can't tell which label means real/fake for {model_id}: {self.labels}. "
                "Edit REAL_LABEL_KEYWORDS / FAKE_LABEL_KEYWORDS in config.py."
            )
        self.real_idx = [i for i, k in enumerate(kinds) if k == "real"]
        self.fake_idx = [i for i, k in enumerate(kinds) if k == "fake"]
        self.sr = getattr(self.extractor, "sampling_rate", config.TARGET_SAMPLE_RATE)

    def real_probability(self, audio: ProcessedAudio):
        torch = self.torch
        wav = audio.waveform
        if self.sr != audio.sample_rate:
            import librosa
            wav = librosa.resample(wav, orig_sr=audio.sample_rate, target_sr=self.sr)

        probs_all = []
        with torch.inference_mode():
            for chunk in _windows(wav, self.sr):
                inputs = self.extractor(chunk, sampling_rate=self.sr, return_tensors="pt")
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                logits = self.model(**inputs).logits[0]
                probs_all.append(torch.softmax(logits, dim=-1).cpu().numpy())
        probs = np.mean(probs_all, axis=0)

        if self.real_idx:
            p_real = float(probs[self.real_idx].sum())
        else:
            p_real = 1.0 - float(probs[self.fake_idx].sum())
        raw = {lab: round(float(p), 4) for lab, p in zip(self.labels, probs)}
        return p_real, raw, len(probs_all)


# ---------------------------------------------------------------------------
# Factory (cached singleton so the model loads once per process)
# ---------------------------------------------------------------------------
_DETECTOR: BaseDeepfakeDetector | None = None


def get_detector() -> BaseDeepfakeDetector:
    global _DETECTOR
    if _DETECTOR is None:
        _DETECTOR = HuggingFaceDeepfakeDetector()
    return _DETECTOR


def set_detector(detector: BaseDeepfakeDetector) -> None:
    """Swap in a different detector (also used by tests)."""
    global _DETECTOR
    _DETECTOR = detector


def detect_deepfake(audio: ProcessedAudio, threshold: float | None = None) -> DeepfakeResult:
    """Public entry point used by the pipeline."""
    return get_detector().detect(audio, threshold)
