"""
Central configuration for the Voice Authentication demo.

Every tunable knob lives here so you can calibrate the demo without touching
module code. Run `python scripts/calibrate.py` to see real scores for your
recordings, then adjust the thresholds below.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATABASE_DIR = PROJECT_ROOT / "database"
USERS_JSON = DATABASE_DIR / "users.json"
VOICE_DB_DIR = DATABASE_DIR / "voice_database"
PROMPTS_JSON = PROJECT_ROOT / "prompts" / "speaking_prompts.json"
RECORDINGS_DIR = PROJECT_ROOT / "recordings"          # "Save recording" target
TEST_AUDIO_DIR = PROJECT_ROOT / "test_audio"          # demo scenario files
MODEL_CACHE_DIR = PROJECT_ROOT / "pretrained_models"  # downloaded weights

# ---------------------------------------------------------------------------
# Audio preprocessing (shared by both models)
# ---------------------------------------------------------------------------
TARGET_SAMPLE_RATE = 16_000   # both pretrained models expect 16 kHz mono
TRIM_SILENCE = True           # strip leading/trailing silence
TRIM_TOP_DB = 30              # dB below peak treated as silence when trimming
NORMALIZE_AUDIO = True        # peak-normalize to NORMALIZE_PEAK
NORMALIZE_PEAK = 0.95
MIN_DURATION_SEC = 1.5        # reject clips shorter than this (after trimming)
MAX_DURATION_SEC = 30.0       # clips longer than this are truncated

# ---------------------------------------------------------------------------
# Stage 1 - Deepfake detection
# ---------------------------------------------------------------------------
# Which Stage 1 detector to use:
#   "huggingface" -> off-the-shelf classifier (DEEPFAKE_MODEL_ID below)
#   "custom"      -> classifier trained on YOUR recordings
#                    (python scripts/train_deepfake_head.py)
DEEPFAKE_BACKEND = "huggingface"

# --- custom backend settings ---
CUSTOM_ENCODER_ID = "microsoft/wavlm-base-plus"   # frozen feature extractor (also try facebook/wav2vec2-base)
CUSTOM_LAYERS = (3, 4, 5, 6)                       # hidden layers averaged into the feature vector
CUSTOM_WINDOW_SEC = 4.0                            # clips are cut into windows (more training samples)
CUSTOM_HOP_SEC = 2.0
CUSTOM_HEAD_PATH = PROJECT_ROOT / "models" / "deepfake_head.joblib"
TRAINING_DATA_DIR = PROJECT_ROOT / "training_data"  # training_data/real/*.wav, training_data/fake/*.wav
CUSTOM_C = 0.1                                     # logistic-regression regularization (smaller = stronger)

# --- huggingface backend settings ---
# Any Hugging Face "audio-classification" model works. Swap the ID to try
# another detector; label mapping is handled by the keyword lists below.
DEEPFAKE_MODEL_ID = "Simma7/audio_model"   # XLSR-large, fine-tuned on modern TTS fakes; labels real/fake
# Other options (paste one above to switch):
#   "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification"  # base of Simma7, ASVspoof2019
#   "abhishtagatya/wav2vec2-base-960h-itw-deepfake"               # In-the-Wild; missed our deepfake
#   "MelodyMachine/Deepfake-audio-detection-V2"                   # flagged live mic audio as fake

# Labels containing any of these words count as "real" / "fake".
REAL_LABEL_KEYWORDS = ("real", "bonafide", "bona-fide", "bona_fide", "human", "genuine")
FAKE_LABEL_KEYWORDS = ("fake", "spoof", "synthetic", "deepfake", "ai", "generated")

# For models whose labels are generic (LABEL_0 / LABEL_1), say which is which.
# Check the model card. Example:
#   "some-user/some-model": {"LABEL_0": "real", "LABEL_1": "fake"},
DEEPFAKE_LABEL_OVERRIDES = {}

# Detectors that scripts/compare_detectors.py tries on your recordings.
# Pick the one that best separates your real and fake files, then set
# DEEPFAKE_MODEL_ID to it.
DEEPFAKE_CANDIDATES = [
    "MelodyMachine/Deepfake-audio-detection-V2",
    "abhishtagatya/wav2vec2-base-960h-itw-deepfake",   # trained on "In-the-Wild" real-world audio
    "Simma7/audio_model",
    "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification",
    "Shahzaib-Arshad/deepfake_audio_detection",
    "OBITO03/Deepfakewav2vec2",                        # ASVspoof2019
    "Heem2/Deepfake-audio-detection",
]

# Audio passes Stage 1 when P(real) >= this value (0-1).
DEEPFAKE_THRESHOLD = 0.50

# Long clips are scored in windows and averaged (more stable than one pass).
DEEPFAKE_WINDOW_SEC = 6.0
DEEPFAKE_HOP_SEC = 3.0

# ---------------------------------------------------------------------------
# Stage 2 - Speaker verification
# ---------------------------------------------------------------------------
SPEAKER_MODEL_ID = "speechbrain/spkrec-ecapa-voxceleb"   # ECAPA-TDNN

# Cosine similarity (-1..1) needed to pass. ECAPA same-speaker pairs usually
# land around 0.45-0.80 and different speakers around 0.0-0.30, but this
# depends on microphones and rooms, so calibrate with your own recordings.
SPEAKER_THRESHOLD = 0.40

# How the similarity is shown in the UI:
#   "raw"     -> cosine x 100 (e.g. 0.62 -> 62%)
#   "clipped" -> max(cosine, 0) x 100 (no negative percentages)
SIMILARITY_DISPLAY = "clipped"

# ---------------------------------------------------------------------------
# Compute
# ---------------------------------------------------------------------------
DEVICE = "cpu"   # set to "cuda" if you have a GPU and CUDA-enabled torch

# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
APP_TITLE = "Voice Authentication & Deepfake Detection"
SHOW_DEBUG_DETAILS = True   # show raw model labels/scores in an expander
