"""
Create a synthetic (TTS) voice clip for Scenario 2, fully offline.

    python scripts/make_synthetic_sample.py
    python scripts/make_synthetic_sample.py --text "I am completing a voice authentication demonstration." \
        --out test_audio/deepfake_voice.wav

Uses pyttsx3 (Windows SAPI5 / macOS NSSpeechSynthesizer / Linux eSpeak).
These classic voices are clearly synthetic, but the detector was trained on
modern neural TTS, so ALWAYS run scripts/calibrate.py afterwards to confirm the
model actually scores this file low. If it doesn't, generate a sample with a
neural TTS tool instead (see README) and use whichever the model reliably flags.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.audio_processing import save_wav  # noqa: E402

DEFAULT_TEXT = ("Hello, my name is Isaac, and I am testing this authentication system. "
                "Technology continues to change the way we interact with the world.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default=DEFAULT_TEXT)
    ap.add_argument("--out", default=str(ROOT / "test_audio" / "deepfake_voice.wav"))
    ap.add_argument("--rate", type=int, default=170, help="words per minute")
    ap.add_argument("--voice-index", type=int, default=0)
    args = ap.parse_args()

    try:
        import pyttsx3
    except ImportError:
        sys.exit("pip install pyttsx3   (Linux also needs: sudo apt install espeak-ng)")

    engine = pyttsx3.init()
    voices = engine.getProperty("voices")
    if voices:
        engine.setProperty("voice", voices[min(args.voice_index, len(voices) - 1)].id)
    engine.setProperty("rate", args.rate)

    # macOS writes AIFF regardless of extension, so render to a temp file then convert.
    with tempfile.TemporaryDirectory() as td:
        raw = Path(td) / "tts_raw.aiff" if sys.platform == "darwin" else Path(td) / "tts_raw.wav"
        engine.save_to_file(args.text, str(raw))
        engine.runAndWait()
        out = save_wav(raw, args.out)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
