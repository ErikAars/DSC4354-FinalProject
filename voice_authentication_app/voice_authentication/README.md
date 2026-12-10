# Voice Authentication & Deepfake Detection (Classroom Demo)

A two-stage voice login built with Streamlit:

1. **Stage 1, Deepfake detection.** A pretrained wav2vec2 classifier (`MelodyMachine/Deepfake-audio-detection-V2`) scores whether the audio is real human speech. If the audio fails, authentication stops and Stage 2 never runs.
2. **Stage 2, Speaker verification.** SpeechBrain ECAPA-TDNN (`speechbrain/spkrec-ecapa-voxceleb`) turns the submitted clip and the user's registered sample into speaker embeddings and compares them with cosine similarity. Because it compares voice characteristics rather than the words spoken, the prompt can be a different sentence from the registration recording.

Everything runs locally. There are no paid APIs. The models download once from Hugging Face (several hundred MB up to about 1 GB, depending on the detector) into `pretrained_models/`.

> These thresholds are demo settings. This is not production-grade security.

---

## 1. Install

```bash
cd voice_authentication
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate

# (optional, smaller) CPU-only torch first:
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

WAV files work without anything else. To use **MP3/M4A** uploads, install [ffmpeg](https://ffmpeg.org/download.html).

## 2. Launch

```bash
streamlit run app.py
```

The app opens at http://localhost:8501. The browser needs microphone permission, and `localhost` counts as a secure context, so recording works.
Click **Preload models** in the sidebar before the demo. The first load downloads the weights, and every load after that takes a few seconds.

## 3. Register users

**Register Voice** tab:
1. Enter a username (2–32 characters: letters, numbers, `_` or `-`).
2. Record **10–20 s** of natural speech. A suggested script is shown on the page. Use a quiet room and the same microphone you'll demo with.
3. Click **Register voice**.

The audio is saved as `database/voice_database/<user>/registered_voice.wav` and recorded in `database/users.json`:

```json
{ "isaac": { "voice_file": "database/voice_database/isaac/registered_voice.wav",
             "registered_at": "2026-12-10T10:30:00" } }
```

The **Manage Users** tab lets you play back or delete a registration.

## 4. Authenticate

**Authenticate** tab: enter a username. Read the random prompt (the ↻ button gives you a new one). Record it, then play it back, re-record, save it to `recordings/` or download it. Click **Submit**. Each stage shows PASS/FAIL with its real score, followed by the final result and a plain-text report:

```
AUTHENTICATION RESULTS
[PASS] Audio Authenticity Check
Authenticity Score: 96%
[PASS] Voice Identity Verification
Voice Similarity: 72%
FINAL RESULT: AUTHENTICATION SUCCESSFUL
```

Submit stays disabled until both a username and audio are present. An unknown username returns an error and runs neither model.

---

## 5. Demo recordings (do this before class)

Put three files in `test_audio/`:

| File | How to make it | Expected |
|---|---|---|
| `real_voice.wav` | The registered user reads a prompt. Record it in the app and click **Save recording locally**, then copy it from `recordings/` | Stage 1 PASS, Stage 2 PASS |
| `deepfake_voice.wav` | AI-generated speech (see below) | Stage 1 FAIL, Stage 2 not run |
| `different_speaker.wav` | A classmate reads a prompt | Stage 1 PASS, Stage 2 FAIL |

**Making the synthetic clip.** Run `python scripts/make_synthetic_sample.py` (needs `pip install pyttsx3`) to create an offline system-TTS voice. Older robotic TTS doesn't always look like the neural TTS the detector was trained on, so if the score isn't low, try a neural TTS clip instead (for example a free voice-cloning or TTS demo saved as WAV). Keep whichever clip the model **reliably** flags.

### Calibrate thresholds with real scores

```bash
python scripts/calibrate.py --user isaac
```

```
file                              expect     P(real)  stage1   cosine  stage2
------------------------------------------------------------------------------
deepfake_voice.wav                fake         0.031    FAIL    0.212    FAIL
different_speaker.wav             impostor     0.962    PASS    0.118    FAIL
real_voice.wav                    genuine      0.988    PASS    0.641    PASS
Suggested DEEPFAKE_THRESHOLD ~ 0.50 ...
Suggested SPEAKER_THRESHOLD ~ 0.38 ...
```

*(The numbers above show the format only. Your scores will differ.)* Copy the suggested values into `config.py`, or adjust them live with the sidebar sliders. The app always shows the model's real score and never forces a result.

### Running the three scenarios

In the Authenticate tab, enter the registered username and choose **Audio source → Use a demo file from test_audio/**, then pick each file in turn and submit. For the most convincing demo, do Scenario 1 live with the microphone and Scenario 3 live with a classmate.

---

## 6. Configuration (`config.py`)

| Setting | Default | Meaning |
|---|---|---|
| `DEEPFAKE_THRESHOLD` | 0.50 | Minimum P(real) to pass Stage 1 |
| `SPEAKER_THRESHOLD` | 0.40 | Minimum cosine similarity to pass Stage 2 |
| `DEEPFAKE_MODEL_ID` | MelodyMachine/Deepfake-audio-detection-V2 | Any HF audio-classification real/fake model |
| `REAL_/FAKE_LABEL_KEYWORDS` | | How the model's labels map to real/fake |
| `DEEPFAKE_WINDOW_SEC` / `HOP_SEC` | 6 / 3 | Long clips are scored in windows and averaged |
| `SPEAKER_MODEL_ID` | speechbrain/spkrec-ecapa-voxceleb | Speaker embedding model |
| `SIMILARITY_DISPLAY` | clipped | How cosine is shown as a percentage |
| `TRIM_SILENCE`, `MIN_DURATION_SEC`, ... | | Shared preprocessing |
| `DEVICE` | cpu | `"cuda"` if you have a GPU |

**Swapping a model.** For Stage 1, subclass `BaseDeepfakeDetector` and implement `real_probability()`. For Stage 2, subclass `BaseSpeakerEncoder` and implement `embed()`. Then register your class with `set_detector()` / `set_encoder()`, or change the factory. The pipeline and UI stay the same.

## 7. Project structure

```
voice_authentication/
├── app.py                         # streamlit run app.py
├── config.py                      # all tunable constants
├── frontend/interface.py          # Streamlit UI (Authenticate / Register / Manage)
├── backend/
│   ├── audio_processing.py        # load, resample 16k mono, trim, normalize
│   ├── deepfake_detection.py      # Stage 1
│   ├── speaker_verification.py    # Stage 2
│   ├── user_database.py           # users.json + voice files
│   └── pipeline.py                # sequential Stage 1 -> Stage 2 logic
├── database/{users.json, voice_database/}
├── prompts/speaking_prompts.json  # 15 prompts, edit freely
├── test_audio/                    # your 3 demo recordings
├── scripts/calibrate.py           # score files, suggest thresholds
├── scripts/make_synthetic_sample.py
└── requirements.txt
```

## 8. Troubleshooting

- **Windows "symlink privilege" error from SpeechBrain.** The code already uses `LocalStrategy.COPY`. If the error still appears, delete `pretrained_models/` and run again.
- **"Can't tell which label means real/fake."** Your replacement deepfake model uses labels such as `LABEL_0`. Check its model card and add the label words to `REAL_LABEL_KEYWORDS` / `FAKE_LABEL_KEYWORDS`.
- **Genuine user fails Stage 2.** Re-register with a longer, cleaner sample on the same mic, or lower `SPEAKER_THRESHOLD` after running `calibrate.py`.
- **Real voice flagged as fake.** Laptop mics and heavy noise suppression can lower P(real). Try a headset, turn off "voice isolation" effects, or lower `DEEPFAKE_THRESHOLD`.
