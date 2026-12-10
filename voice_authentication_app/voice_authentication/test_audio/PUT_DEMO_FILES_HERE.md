Place your three demo recordings here (16 kHz mono WAV recommended):

- `real_voice.wav` : the registered user reading a prompt (Scenario 1, should PASS both stages)
- `deepfake_voice.wav` : an AI-generated voice clip (Scenario 2, should FAIL Stage 1)
- `different_speaker.wav` : a different person reading a prompt (Scenario 3, should PASS Stage 1 and FAIL Stage 2)

These files appear in the app under **Audio source → Use a demo file from test_audio/**.
Run `python scripts/calibrate.py --user <name>` to check the real scores before your demo.
