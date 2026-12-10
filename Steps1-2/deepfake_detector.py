"""
deepfake_detector.py
Backend for an audio deepfake (synthetic speech) detector.

Public API (call this from your UI backend):
    result = detect_deepfake("path/to/audio.wav")

Returns a JSON-serializable dict:
    {
      "is_deepfake": bool,
      "label": "fake" | "real" | "uncertain",
      "fake_probability": float,   # 0..1, mean over analyzed windows
      "confidence": float,         # 0..1, distance from the decision boundary
      "duration_sec": float,
      "n_windows": int,
      "window_scores": [float...], # per-window fake probability
      "backend": str,
      "error": None | str
    }

Backends:
    "hf"        - pretrained wav2vec2-style classifier from Hugging Face (default, no training needed)
    "classical" - MFCC/LFCC + sklearn classifier you train yourself with train_classical()

Install:
    pip install torch transformers librosa soundfile numpy scikit-learn joblib

CLI:
    python deepfake_detector.py detect sample.wav
    python deepfake_detector.py train data/   # data/real/*.wav, data/fake/*.wav
"""

from __future__ import annotations

import os
import sys
import json
import logging
from functools import lru_cache
from pathlib import Path

import numpy as np

# =============================== CONFIG ===============================
BACKEND = "hf"                       # "hf" or "classical"

# --- Hugging Face backend ---
HF_MODEL_ID = "MelodyMachine/Deepfake-audio-detection-V2"  # swap for any audio-classification model
FAKE_LABEL_KEYWORDS = ("fake", "spoof", "synthetic", "deepfake", "ai")  # matched against id2label names
DEVICE = "auto"                      # "auto", "cpu", "cuda", "mps"

# --- Classical backend ---
CLASSICAL_MODEL_PATH = "deepfake_classical.joblib"

# --- Audio / windowing ---
SAMPLE_RATE = 16_000
WINDOW_SEC = 4.0                     # length of each analyzed chunk
HOP_SEC = 2.0                        # stride between chunks (overlap = WINDOW - HOP)
MIN_DURATION_SEC = 1.0               # reject clips shorter than this
MAX_DURATION_SEC = 600.0             # cap analysis length (protects server resources)
TRIM_SILENCE = True
SILENCE_TOP_DB = 35

# --- Decision ---
FAKE_THRESHOLD = 0.50                # mean fake prob >= this -> fake
UNCERTAIN_BAND = 0.10                # within +/- band of threshold -> "uncertain"
AGGREGATION = "mean"                 # "mean", "median", or "max" (max is more paranoid)

ALLOWED_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".webm"}
# ======================================================================

log = logging.getLogger("deepfake_detector")


# ----------------------------- Audio utils -----------------------------
def load_audio(path: str) -> np.ndarray:
    import librosa

    y, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True, duration=MAX_DURATION_SEC)
    if TRIM_SILENCE and len(y) > 0:
        y, _ = librosa.effects.trim(y, top_db=SILENCE_TOP_DB)
    return y.astype(np.float32)


def make_windows(y: np.ndarray) -> list[np.ndarray]:
    win = int(WINDOW_SEC * SAMPLE_RATE)
    hop = int(HOP_SEC * SAMPLE_RATE)
    if len(y) <= win:
        return [y]
    windows = [y[i:i + win] for i in range(0, len(y) - win + 1, hop)]
    # include the tail if it wasn't covered
    if (len(y) - win) % hop != 0:
        windows.append(y[-win:])
    return windows


# ----------------------------- HF backend ------------------------------
@lru_cache(maxsize=1)
def _load_hf():
    import torch
    from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

    device = DEVICE
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    extractor = AutoFeatureExtractor.from_pretrained(HF_MODEL_ID)
    model = AutoModelForAudioClassification.from_pretrained(HF_MODEL_ID).to(device).eval()

    id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    fake_ids = [i for i, name in id2label.items()
                if any(k in name for k in FAKE_LABEL_KEYWORDS)]
    if not fake_ids:
        raise RuntimeError(
            f"Could not find a 'fake' class in model labels {id2label}. "
            f"Edit FAKE_LABEL_KEYWORDS to match."
        )
    log.info("Loaded %s on %s; fake class ids=%s", HF_MODEL_ID, device, fake_ids)
    return extractor, model, device, fake_ids


def _score_hf(windows: list[np.ndarray]) -> list[float]:
    import torch

    extractor, model, device, fake_ids = _load_hf()
    scores = []
    for w in windows:
        inputs = extractor(w, sampling_rate=SAMPLE_RATE, return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0]
        scores.append(float(probs[fake_ids].sum().item()))
    return scores


# -------------------------- Classical backend --------------------------
def extract_features(y: np.ndarray) -> np.ndarray:
    """MFCC + deltas + spectral contrast/flatness/rolloff + linear-freq cepstra (LFCC-style)."""
    import librosa
    import scipy.fftpack

    mfcc = librosa.feature.mfcc(y=y, sr=SAMPLE_RATE, n_mfcc=30)
    d1 = librosa.feature.delta(mfcc)
    d2 = librosa.feature.delta(mfcc, order=2)
    contrast = librosa.feature.spectral_contrast(y=y, sr=SAMPLE_RATE)
    flat = librosa.feature.spectral_flatness(y=y)
    roll = librosa.feature.spectral_rolloff(y=y, sr=SAMPLE_RATE)
    zcr = librosa.feature.zero_crossing_rate(y)

    # LFCC: log power spectrum -> DCT on linear (not mel) frequency axis.
    # Synthetic speech artifacts often show up in high frequencies that mel compresses.
    S = np.abs(librosa.stft(y, n_fft=512, hop_length=160)) ** 2
    lfcc = scipy.fftpack.dct(np.log(S + 1e-10), axis=0, norm="ortho")[:20]

    blocks = [mfcc, d1, d2, contrast, flat, roll, zcr, lfcc]
    feats = [np.concatenate([b.mean(axis=1), b.std(axis=1)]) for b in blocks]
    return np.concatenate(feats).astype(np.float32)


@lru_cache(maxsize=1)
def _load_classical():
    import joblib

    if not os.path.exists(CLASSICAL_MODEL_PATH):
        raise FileNotFoundError(
            f"{CLASSICAL_MODEL_PATH} not found. Run train_classical('data_dir') first."
        )
    return joblib.load(CLASSICAL_MODEL_PATH)


def _score_classical(windows: list[np.ndarray]) -> list[float]:
    model = _load_classical()
    X = np.stack([extract_features(w) for w in windows])
    return model.predict_proba(X)[:, 1].astype(float).tolist()  # class 1 = fake


def train_classical(data_dir: str, out_path: str = CLASSICAL_MODEL_PATH) -> dict:
    """
    Train on a folder layout:  data_dir/real/*.wav   data_dir/fake/*.wav
    Good public datasets: ASVspoof 2019/2021, WaveFake, In-the-Wild (Muller et al.).
    Split by SPEAKER/SOURCE if you can; random file splits will overestimate accuracy.
    """
    import joblib
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.metrics import classification_report, roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X, y = [], []
    for label, name in enumerate(["real", "fake"]):
        for p in sorted((Path(data_dir) / name).rglob("*")):
            if p.suffix.lower() not in ALLOWED_EXTENSIONS:
                continue
            try:
                for w in make_windows(load_audio(str(p))):
                    X.append(extract_features(w))
                    y.append(label)
            except Exception as e:  # noqa: BLE001
                log.warning("skipping %s: %s", p, e)
    X, y = np.stack(X), np.array(y)

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    clf = make_pipeline(StandardScaler(), GradientBoostingClassifier(random_state=42))
    clf.fit(Xtr, ytr)
    proba = clf.predict_proba(Xte)[:, 1]
    print(classification_report(yte, proba >= FAKE_THRESHOLD, target_names=["real", "fake"]))
    auc = float(roc_auc_score(yte, proba))
    print(f"ROC-AUC: {auc:.3f}")
    joblib.dump(clf, out_path)
    _load_classical.cache_clear()
    return {"auc": auc, "n_windows": int(len(y)), "saved_to": out_path}


# ------------------------------ Main API -------------------------------
def _aggregate(scores: list[float]) -> float:
    if AGGREGATION == "median":
        return float(np.median(scores))
    if AGGREGATION == "max":
        return float(np.max(scores))
    return float(np.mean(scores))


def _error(msg: str) -> dict:
    return {
        "is_deepfake": None, "label": "error", "fake_probability": None,
        "confidence": None, "duration_sec": None, "n_windows": 0,
        "window_scores": [], "backend": BACKEND, "error": msg,
    }


def detect_deepfake(audio_path: str) -> dict:
    """Analyze one audio file. Never raises; errors are returned in result['error']."""
    try:
        p = Path(audio_path)
        if not p.is_file():
            return _error(f"File not found: {audio_path}")
        if p.suffix.lower() not in ALLOWED_EXTENSIONS:
            return _error(f"Unsupported file type '{p.suffix}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}")

        y = load_audio(str(p))
        duration = len(y) / SAMPLE_RATE
        if duration < MIN_DURATION_SEC:
            return _error(f"Audio too short ({duration:.2f}s). Need at least {MIN_DURATION_SEC}s of speech.")

        windows = make_windows(y)
        scores = _score_hf(windows) if BACKEND == "hf" else _score_classical(windows)
        fake_p = _aggregate(scores)

        if abs(fake_p - FAKE_THRESHOLD) <= UNCERTAIN_BAND:
            label = "uncertain"
        else:
            label = "fake" if fake_p >= FAKE_THRESHOLD else "real"

        return {
            "is_deepfake": bool(fake_p >= FAKE_THRESHOLD),
            "label": label,
            "fake_probability": round(fake_p, 4),
            "confidence": round(min(1.0, abs(fake_p - FAKE_THRESHOLD) * 2), 4),
            "duration_sec": round(duration, 2),
            "n_windows": len(windows),
            "window_scores": [round(s, 4) for s in scores],
            "backend": HF_MODEL_ID if BACKEND == "hf" else "classical",
            "error": None,
        }
    except Exception as e:  # noqa: BLE001
        log.exception("detection failed")
        return _error(f"{type(e).__name__}: {e}")


# -------------------------------- CLI ----------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    if len(sys.argv) >= 3 and sys.argv[1] == "detect":
        print(json.dumps(detect_deepfake(sys.argv[2]), indent=2))
    elif len(sys.argv) >= 3 and sys.argv[1] == "train":
        BACKEND = "classical"
        print(json.dumps(train_classical(sys.argv[2]), indent=2))
    else:
        print(__doc__)
