# Voice Authentication & Deepfake Detection (Classroom Demo)

A two-stage voice login that runs entirely on your own computer:

| Stage | Question it answers | Model |
|---|---|---|
| **1. Deepfake detection** | Is this real human speech, or AI-generated? | [`Simma7/audio_model`](https://huggingface.co/Simma7/audio_model): wav2vec2-XLSR (large), fine-tuned on modern TTS / voice-cloning fakes |
| **2. Speaker verification** | Is this the person who registered under this username? | [`speechbrain/spkrec-ecapa-voxceleb`](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb): ECAPA-TDNN speaker embeddings + cosine similarity |

The stages run in order. If Stage 1 fails, authentication stops and Stage 2 never runs. Stage 2 compares *how the person sounds*, not *what they say*, so the login prompt can be a different sentence from the registration recording.

There are no paid APIs and no cloud services. The models download once from Hugging Face into `pretrained_models/`: about 1.2 GB for the deepfake detector and about 80 MB for the speaker model.

> All thresholds are demo settings. This is not production-grade security.

---

## 1. One-time setup (Windows / PowerShell)

**Requirements:** Python **3.10–3.12**. Check with `python --version`. On 3.13, torch and SpeechBrain may not install on Windows.

```powershell
# 1. Go to the folder that CONTAINS app.py (run `dir` to check)
cd C:\path\to\voice_authentication

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
#   If you get "running scripts is disabled": run
#   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned   then activate again.
#   Your prompt should now start with (.venv).

# 3. Install packages (5-10 min)
python -m pip install --upgrade pip
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 4. Verify
python -c "import streamlit, torch, speechbrain, transformers; print('all good')"
```

> **Nested folder?** If unzipping created `voice_authentication\voice_authentication\`, the commands above must run in the **inner** folder, the one where `dir` shows `app.py` and `requirements.txt`. You can keep `.venv` in the outer folder. Activate it there, then `cd` into the inner folder.

macOS/Linux: same steps, but activate with `source .venv/bin/activate`.
WAV files need nothing extra. For MP3/M4A uploads, install [ffmpeg](https://ffmpeg.org/download.html).

## 2. Launch

```powershell
.\.venv\Scripts\Activate.ps1          # every new terminal
python -m streamlit run app.py
```

- The app opens at **http://localhost:8501**. Allow microphone access when the browser asks.
- In the sidebar, click **Preload models**. The first run downloads the weights (a few minutes), and later runs take seconds.
- Stop the app with **Ctrl+C**. Restart it after any change to `config.py`.

Use `python -m streamlit` instead of `streamlit`. It works even when pip's Scripts folder isn't on your PATH.

## 3. Register users

**Register Voice** tab:
1. Enter a username (2–32 characters: letters, numbers, `_`, `-`).
2. Record **10–20 seconds** of natural speech. A suggested script is shown on the page. Use a quiet room and the same microphone you'll use for the demo.
3. Click **Register voice**.

The audio is saved to `database/voice_database/<user>/registered_voice.wav` and recorded in `database/users.json`:
```json
{ "isaac": { "voice_file": "database/voice_database/isaac/registered_voice.wav",
             "registered_at": "2026-12-10T10:30:00" } }
```
The **Manage Users** tab lets you play back or delete a registration.

## 4. Authenticate

**Authenticate** tab:
1. Enter the username.
2. Read the random prompt aloud. The ↻ button gives you a new one.
3. Record it. You can play it back, **Re-record**, **Save recording locally** (to `recordings/`), or **Download WAV**.
4. Click **Submit for authentication**. The button stays disabled until there's both a username and audio.

Results show each stage with its real score, the final verdict, an explanation, and a plain-text report:
```
AUTHENTICATION RESULTS
[PASS] Audio Authenticity Check
Authenticity Score: 96%
[PASS] Voice Identity Verification
Voice Similarity: 72%
FINAL RESULT: AUTHENTICATION SUCCESSFUL
```
An unknown username returns an error and runs neither model. **Model details** at the bottom shows the raw `real`/`fake` probabilities and timings.

---

## 5. Demo preparation (do this before class)

### 5.1 Demo files

Put three files in `test_audio/`:

| File | How to make it | Expected result |
|---|---|---|
| `real_voice.wav` | The registered user reads a prompt. Record it in the app, **Save recording locally**, then move it from `recordings/` and rename it | Stage 1 PASS · Stage 2 PASS · **SUCCESS** |
| `deepfake_voice.wav` | AI-generated speech. We use a Kokoro neural-TTS clip of *"Every great journey begins with a single confident step forward."* | Stage 1 FAIL · Stage 2 NOT EXECUTED · **FAILED** |
| `different_speaker.wav` | A classmate reads a prompt | Stage 1 PASS · Stage 2 FAIL · **FAILED** |

Other ways to make a fake clip: `python scripts\make_synthetic_sample.py` (offline Windows voice; needs `pip install pyttsx3`), or any free AI-voice/TTS tool saved as WAV. Robotic-sounding voices aren't always caught by detectors trained on modern neural TTS, so keep whichever clip the detector **reliably** flags.

### 5.2 Check the scores and set thresholds

Stop the app, then run:
```powershell
python scripts\calibrate.py --user isaac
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
*(The numbers above show the format only. Your scores will differ.)* Files are classified by name: `fake`/`deepfake`/`synthetic` means a fake clip, `different`/`other`/`impostor` means a different speaker, and anything else counts as the genuine user. Copy the suggested values into `config.py`, or set them live with the sidebar sliders. The app always shows the model's real score and never forces a result.

### 5.3 Run the three scenarios

On the Authenticate tab, enter the registered username, choose **Audio source → Use a demo file from test_audio/**, and submit each file in turn. For the most convincing demo, do Scenario 1 live with the microphone and Scenario 3 live with a classmate.

---

## 6. If the deepfake detector misbehaves

Off-the-shelf deepfake detectors are fragile outside their training data. A detector can call a real laptop microphone fake, because browser noise suppression and compression look "processed." It can also miss a fake from a TTS engine it never saw. The project history shows both failure modes:

| Detector | Outcome in our testing |
|---|---|
| `MelodyMachine/Deepfake-audio-detection-V2` | Flagged live browser recordings as 0% authentic |
| `abhishtagatya/wav2vec2-base-960h-itw-deepfake` | Passed our neural-TTS deepfake as real |
| **`Simma7/audio_model`** (current) | Larger XLSR model, fine-tuned on modern TTS fakes |

Work through these fixes in order:

1. **Adjust the threshold.** If fakes score lower than real voices but still pass, raise `DEEPFAKE_THRESHOLD` to the value `calibrate.py` suggests.
2. **Compare detectors on your own audio:**
   ```powershell
   python scripts\compare_detectors.py
   ```
   This tests every model in `DEEPFAKE_CANDIDATES` on `test_audio/` and `recordings/`, then ranks them by margin (lowest real score minus highest fake score). Set `DEEPFAKE_MODEL_ID` to the winner. Each candidate downloads on first use.
3. **Switch the model by editing one line** in `config.py`:
   ```python
   DEEPFAKE_MODEL_ID = "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification"
   ```
   Any Hugging Face `audio-classification` real/fake model works. Labels like `real`/`fake` and `bona-fide`/`spoof` are recognized automatically. For generic `LABEL_0`/`LABEL_1` labels, add an entry to `DEEPFAKE_LABEL_OVERRIDES`.
4. **Train your own detector** (section 7). This is the most reliable fix for microphone mismatch.

Browser tip: on Windows, turn off microphone "Audio enhancements" or "Voice clarity" (Settings → Sound → your microphone). You can also record with the Sound Recorder app and use **Upload a file**.

---

## 7. Optional: train your own deepfake detector

A frozen pretrained speech model (`microsoft/wavlm-base-plus`) turns each clip into feature vectors. A small logistic-regression classifier then learns real vs. fake **from your recordings**, so it's adapted to your microphone and room.

**1. Collect data**
```
training_data/
  real/   20-40 clips, 5-15 s each: you AND several classmates, recorded in the app,
          same mic/room as the demo
  fake/   20-40 clips from SEVERAL TTS voices/engines (subfolders are fine)
```
Keep the demo files in `test_audio/` **out of** `training_data/`, so the demo tests clips the model has never seen.

**2. Train**
```powershell
python scripts\train_deepfake_head.py
```
The script reports cross-validated accuracy and ROC-AUC. The folds are split by clip, so these numbers measure performance on clips the model has never seen. It lists any misclassified clips, then saves `models/deepfake_head.joblib`.

**3. Switch over:** set `DEEPFAKE_BACKEND = "custom"` in `config.py`, then restart the app.

Caveat for your presentation: this detector learns *your* real audio versus *those specific* TTS engines. A voice from an engine it hasn't seen may still get through. You can show this by holding one engine out of training.

---

## 8. Configuration (`config.py`)

| Setting | Default | Meaning |
|---|---|---|
| `DEEPFAKE_BACKEND` | `"huggingface"` | `"custom"` uses your trained detector (section 7) |
| `DEEPFAKE_MODEL_ID` | `"Simma7/audio_model"` | Stage 1 detector (any HF audio-classification real/fake model) |
| `DEEPFAKE_THRESHOLD` | `0.50` | Minimum P(real) to pass Stage 1 |
| `DEEPFAKE_WINDOW_SEC` / `DEEPFAKE_HOP_SEC` | `6` / `3` | Long clips are scored in windows and averaged |
| `DEEPFAKE_CANDIDATES` | list | Models tested by `compare_detectors.py` |
| `DEEPFAKE_LABEL_OVERRIDES` | `{}` | Label mapping for models with generic labels |
| `SPEAKER_MODEL_ID` | `"speechbrain/spkrec-ecapa-voxceleb"` | Stage 2 speaker embedding model |
| `SPEAKER_THRESHOLD` | `0.40` | Minimum cosine similarity to pass Stage 2 |
| `SIMILARITY_DISPLAY` | `"clipped"` | Show negative cosine as 0% (`"raw"` shows it as is) |
| `TRIM_SILENCE`, `MIN_DURATION_SEC`, `MAX_DURATION_SEC` | `True`, `1.5`, `30` | Shared audio preprocessing |
| `DEVICE` | `"cpu"` | `"cuda"` if you have an NVIDIA GPU and CUDA torch |
| `PROMPT_BOX_*` | | Prompt box colors and font size (if you added the custom prompt box) |

**UI colors:** create `.streamlit/config.toml` next to `app.py`:
```toml
[theme]
base = "dark"
primaryColor = "#154734"
backgroundColor = "#0E1117"
secondaryBackgroundColor = "#1C2230"
textColor = "#FAFAFA"
```

**Swapping a model in code:** for Stage 1, subclass `BaseDeepfakeDetector` and implement `real_probability()`. For Stage 2, subclass `BaseSpeakerEncoder` and implement `embed()`. Register them with `set_detector()` / `set_encoder()`. The pipeline and UI stay the same.

## 9. Project structure

```
voice_authentication/
├── app.py                          # python -m streamlit run app.py
├── config.py                       # all tunable settings
├── frontend/interface.py           # Streamlit UI (Authenticate / Register Voice / Manage Users)
├── backend/
│   ├── audio_processing.py         # load, resample to 16 kHz mono, trim, normalize
│   ├── deepfake_detection.py       # Stage 1 (huggingface or custom backend)
│   ├── ssl_features.py             # frozen WavLM features for the custom backend
│   ├── speaker_verification.py     # Stage 2
│   ├── user_database.py            # users.json + voice files
│   └── pipeline.py                 # sequential Stage 1 -> Stage 2 logic
├── database/{users.json, voice_database/}
├── prompts/speaking_prompts.json   # 15 prompts, edit freely
├── test_audio/                     # demo files for the three scenarios
├── recordings/                     # "Save recording locally" output
├── training_data/{real,fake}/      # data for the custom detector
├── models/deepfake_head.joblib     # trained custom detector
├── pretrained_models/              # downloaded weights (auto-created)
├── scripts/
│   ├── calibrate.py                # score demo files, suggest thresholds
│   ├── compare_detectors.py        # rank off-the-shelf detectors on your audio
│   ├── train_deepfake_head.py      # train the custom detector
│   └── make_synthetic_sample.py    # offline TTS clip
└── requirements.txt
```

## 10. Troubleshooting

| Problem | Fix |
|---|---|
| `streamlit` is not recognized | Activate `.venv`, then use `python -m streamlit run app.py` |
| `No module named streamlit` | Packages aren't installed in this venv. Rerun the installs in section 1 from the folder with `requirements.txt` |
| `Could not open requirements file` | You're in the wrong folder. `cd` into the folder where `dir` shows `requirements.txt` |
| "running scripts is disabled" | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| Real voice gets ~0% authenticity | Detector mismatch. See section 6 |
| Deepfake passes Stage 1 | Raise `DEEPFAKE_THRESHOLD`, or switch detectors (section 6) |
| Genuine user fails Stage 2 | Re-register with a longer, cleaner sample on the same mic, or lower `SPEAKER_THRESHOLD` after running `calibrate.py` |
| Windows symlink error from SpeechBrain | Already handled with `LocalStrategy.COPY`. Delete `pretrained_models/` and rerun |
| "Can't tell which label means real/fake" | Add the model to `DEEPFAKE_LABEL_OVERRIDES` in `config.py` |
| Changes to `config.py` don't show up | Restart the app (Ctrl+C, then launch again) |
