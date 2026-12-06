"""
verifier.py
Speaker verification backend (SpeechBrain ECAPA-TDNN) plus enrollment storage.

Public API (used by app.py):
    clean_username(name)            -> validated username (raises ValueError)
    enroll(username, [audio_paths]) -> dict   saves one averaged voiceprint per user
    verify(username, audio_path)    -> dict   {"score", "threshold", "match"}
    is_enrolled / list_users / delete_user

Voiceprints are stored as 192-number vectors in enrolled/<username>.npy.
They are biometric data: keep enrolled/ out of git (see .gitignore) unless every
participant has signed a consent form.
"""

from __future__ import annotations

import json
import re
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

import deepfake_detector as dd  # reuse load_audio (16 kHz mono + silence trim)

# =============================== CONFIG ===============================
ENROLL_DIR = Path("enrolled")
MODEL_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
MODEL_DIR = "pretrained_models/ecapa"

VERIFY_THRESHOLD = 0.25   # cosine score >= this -> same speaker (SpeechBrain's default).
                          # Tune it on your own genuine vs. impostor recordings.
MIN_ENROLL_SEC = 3.0      # speech needed per enrollment sample (after silence trim)
MIN_LOGIN_SEC = 1.5       # speech needed for a login attempt
# ======================================================================

USERNAME_RE = re.compile(r"^[A-Za-z0-9_-]{2,32}$")


def clean_username(name: str | None) -> str:
    name = (name or "").strip()
    if not USERNAME_RE.match(name):
        raise ValueError("Username must be 2-32 characters: letters, numbers, - or _.")
    return name


def _path(user: str) -> Path:
    return ENROLL_DIR / f"{user}.npy"


def is_enrolled(user: str) -> bool:
    return _path(user).is_file()


def list_users() -> list[str]:
    if not ENROLL_DIR.is_dir():
        return []
    return sorted(p.stem for p in ENROLL_DIR.glob("*.npy"))


def delete_user(user: str) -> bool:
    removed = False
    for p in (_path(user), ENROLL_DIR / f"{user}.json"):
        if p.is_file():
            p.unlink()
            removed = True
    return removed


@lru_cache(maxsize=1)
def _load_model():
    import torch
    from speechbrain.inference.speaker import SpeakerRecognition

    run_opts = {"device": "cuda"} if torch.cuda.is_available() else {}
    return SpeakerRecognition.from_hparams(
        source=MODEL_SOURCE, savedir=MODEL_DIR, run_opts=run_opts
    )


def embed(path: str, min_sec: float) -> np.ndarray:
    """Audio file -> unit-length 192-d voiceprint. Raises ValueError if too little speech."""
    import torch

    y = dd.load_audio(path)
    seconds = len(y) / dd.SAMPLE_RATE
    if seconds < min_sec:
        raise ValueError(
            f"Only {seconds:.1f}s of speech found; at least {min_sec:g}s is needed."
        )
    model = _load_model()
    with torch.no_grad():
        e = model.encode_batch(torch.from_numpy(y).unsqueeze(0)).squeeze().cpu().numpy()
    e = e.astype(np.float32)
    return e / (np.linalg.norm(e) + 1e-9)


def enroll(username: str, audio_paths: list[str]) -> dict:
    """Average the voiceprints of several samples into one stored voiceprint."""
    user = clean_username(username)
    embs = []
    for i, p in enumerate(audio_paths, 1):
        try:
            embs.append(embed(p, MIN_ENROLL_SEC))
        except ValueError as e:
            raise ValueError(f"Sample {i}: {e}") from None

    E = np.stack(embs)
    centroid = E.mean(axis=0)
    centroid /= np.linalg.norm(centroid) + 1e-9

    # How similar the samples are to each other (low = noisy or different speakers).
    pairwise = [float(E[i] @ E[j]) for i in range(len(E)) for j in range(i + 1, len(E))]

    replaced = is_enrolled(user)
    ENROLL_DIR.mkdir(parents=True, exist_ok=True)
    np.save(_path(user), centroid)
    (ENROLL_DIR / f"{user}.json").write_text(json.dumps({
        "n_samples": len(embs),
        "pairwise_scores": [round(s, 4) for s in pairwise],
        "enrolled_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, indent=2))
    return {
        "user": user,
        "n_samples": len(embs),
        "pairwise_scores": [round(s, 3) for s in pairwise],
        "replaced": replaced,
    }


def verify(username: str, audio_path: str) -> dict:
    """Compare a login recording to the stored voiceprint (cosine similarity)."""
    user = clean_username(username)
    if not is_enrolled(user):
        raise ValueError(f"'{user}' is not enrolled.")
    ref = np.load(_path(user), allow_pickle=False)
    probe = embed(audio_path, MIN_LOGIN_SEC)
    score = float(ref @ probe)
    return {
        "score": round(score, 4),
        "threshold": VERIFY_THRESHOLD,
        "match": bool(score >= VERIFY_THRESHOLD),
    }
