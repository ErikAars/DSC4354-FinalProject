"""
JSON + filesystem voice registration database.

database/users.json
    {"isaac": {"voice_file": "database/voice_database/isaac/registered_voice.wav",
               "registered_at": "2026-12-10T10:30:00"}}
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

import config
from backend.audio_processing import AudioSource, preprocess, save_wav

USERNAME_RE = re.compile(r"^[a-z0-9_\-]{2,32}$")


class UserNotFoundError(KeyError):
    pass


def normalize_username(username: str) -> str:
    return (username or "").strip().lower()


def validate_username(username: str) -> str:
    u = normalize_username(username)
    if not USERNAME_RE.match(u):
        raise ValueError("Username must be 2-32 characters: letters, numbers, '_' or '-'.")
    return u


def _load() -> dict:
    if not config.USERS_JSON.exists():
        return {}
    text = config.USERS_JSON.read_text(encoding="utf-8").strip()
    return json.loads(text) if text else {}


def _save(data: dict) -> None:
    config.USERS_JSON.parent.mkdir(parents=True, exist_ok=True)
    tmp = config.USERS_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(config.USERS_JSON)


def _resolve(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else config.PROJECT_ROOT / p


def list_users() -> list[str]:
    return sorted(_load().keys())


def user_exists(username: str) -> bool:
    return normalize_username(username) in _load()


def get_voice_file(username: str) -> Path:
    u = normalize_username(username)
    data = _load()
    if u not in data:
        raise UserNotFoundError(f"Username '{u}' is not registered.")
    path = _resolve(data[u]["voice_file"])
    if not path.exists():
        raise UserNotFoundError(f"Registered voice file for '{u}' is missing: {path}")
    return path


def register_user(username: str, audio: AudioSource, overwrite: bool = False) -> Path:
    """Validate, save as 16 kHz WAV, and record in users.json."""
    u = validate_username(username)
    data = _load()
    if u in data and not overwrite:
        raise ValueError(f"'{u}' is already registered. Tick 'overwrite' to replace the sample.")

    preprocess(audio)  # raises AudioError if too short/silent - fail before writing

    dest = config.VOICE_DB_DIR / u / "registered_voice.wav"
    save_wav(audio, dest)
    data[u] = {
        "voice_file": dest.relative_to(config.PROJECT_ROOT).as_posix(),
        "registered_at": datetime.now().isoformat(timespec="seconds"),
    }
    _save(data)
    return dest


def delete_user(username: str) -> None:
    u = normalize_username(username)
    data = _load()
    if u not in data:
        raise UserNotFoundError(f"Username '{u}' is not registered.")
    path = _resolve(data[u]["voice_file"])
    del data[u]
    _save(data)
    if path.exists():
        path.unlink()
