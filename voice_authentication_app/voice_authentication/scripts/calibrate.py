"""
Score your demo recordings with BOTH models so you can pick thresholds.

Usage
-----
    python scripts/calibrate.py --user isaac
    python scripts/calibrate.py --user isaac --files test_audio/real_voice.wav other.wav

For every file it prints the deepfake P(real) and the speaker cosine
similarity against the user's registered sample, then suggests thresholds
that sit midway between your passing and failing examples.

Naming convention used for suggestions (rename your files to match):
    *deepfake* / *fake* / *synthetic*   -> should FAIL Stage 1
    *different* / *other* / *impostor*  -> should PASS Stage 1, FAIL Stage 2
    anything else                       -> genuine user, should PASS both
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from backend import user_database  # noqa: E402
from backend.audio_processing import AudioError, preprocess  # noqa: E402
from backend.deepfake_detection import get_detector  # noqa: E402
from backend.speaker_verification import compare, embed_registered, get_encoder  # noqa: E402

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}


def kind_of(name: str) -> str:
    n = name.lower()
    if any(k in n for k in ("deepfake", "fake", "synthetic", "tts", "ai_")):
        return "fake"
    if any(k in n for k in ("different", "other", "impostor", "imposter")):
        return "impostor"
    return "genuine"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--user", required=True, help="registered username to compare against")
    ap.add_argument("--files", nargs="*", help="audio files (default: everything in test_audio/)")
    args = ap.parse_args()

    files = [Path(f) for f in args.files] if args.files else sorted(
        p for p in config.TEST_AUDIO_DIR.glob("*") if p.suffix.lower() in AUDIO_EXTS)
    if not files:
        sys.exit(f"No audio files found. Put WAVs in {config.TEST_AUDIO_DIR}")

    reg_path = user_database.get_voice_file(args.user)
    print(f"Loading models...  deepfake={config.DEEPFAKE_MODEL_ID}  speaker={config.SPEAKER_MODEL_ID}")
    det, _ = get_detector(), get_encoder()
    reg_emb = embed_registered(reg_path)

    rows = []
    print(f"\n{'file':<34}{'expect':<10}{'P(real)':>9}{'stage1':>8}{'cosine':>9}{'stage2':>8}")
    print("-" * 78)
    for f in files:
        try:
            audio = preprocess(f)
        except AudioError as exc:
            print(f"{f.name:<34}ERROR: {exc}")
            continue
        df = det.detect(audio)
        sim = compare(reg_emb, get_encoder().embed(audio))
        s1 = "PASS" if df.passed else "FAIL"
        s2 = "PASS" if sim >= config.SPEAKER_THRESHOLD else "FAIL"
        k = kind_of(f.name)
        rows.append((k, df.authenticity_score, sim))
        print(f"{f.name[:33]:<34}{k:<10}{df.authenticity_score:>9.3f}{s1:>8}{sim:>9.3f}{s2:>8}")

    print(f"\nCurrent thresholds: DEEPFAKE_THRESHOLD={config.DEEPFAKE_THRESHOLD}  "
          f"SPEAKER_THRESHOLD={config.SPEAKER_THRESHOLD}")

    real_scores = [p for k, p, _ in rows if k != "fake"]
    fake_scores = [p for k, p, _ in rows if k == "fake"]
    if real_scores and fake_scores:
        lo, hi = max(fake_scores), min(real_scores)
        if hi > lo:
            print(f"Suggested DEEPFAKE_THRESHOLD ~ {(lo + hi) / 2:.2f}  (fakes <= {lo:.3f} < reals >= {hi:.3f})")
        else:
            print(f"WARNING: deepfake scores overlap (max fake {lo:.3f} >= min real {hi:.3f}). "
                  "Try a different synthetic sample or a different DEEPFAKE_MODEL_ID.")

    gen = [s for k, _, s in rows if k == "genuine"]
    imp = [s for k, _, s in rows if k == "impostor"]
    if gen and imp:
        lo, hi = max(imp), min(gen)
        if hi > lo:
            print(f"Suggested SPEAKER_THRESHOLD ~ {(lo + hi) / 2:.2f}  (impostors <= {lo:.3f} < genuine >= {hi:.3f})")
        else:
            print(f"WARNING: speaker scores overlap (max impostor {lo:.3f} >= min genuine {hi:.3f}). "
                  "Re-record the registration sample (longer, quieter room, same mic).")


if __name__ == "__main__":
    main()
