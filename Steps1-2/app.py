"""
app.py
Web UI for the voice login prototype.

    pip install -r requirements.txt
    python app.py              # then open http://127.0.0.1:7860
    python app.py --share      # public https link (use this in Colab so the mic works)

Login pipeline (one recording, two checks, both scores always shown):
    1. Spoof / deepfake detector   (deepfake_detector.detect_deepfake)
    2. Speaker verification        (verifier.verify, ECAPA-TDNN)
Access is granted only if the audio passes the spoof check AND the voice matches.

Every login attempt is appended to logs/attempts.csv, including a "test condition"
label, so the file doubles as your results table for the attack tests.
"""

from __future__ import annotations

import argparse
import csv
import html
import secrets
import time
from datetime import datetime
from pathlib import Path

import gradio as gr

import deepfake_detector as dd
import verifier as vf

# =============================== CONFIG ===============================
UNCERTAIN_POLICY = "reject"      # detector says "uncertain": "reject" (safer) or "allow"
LOG_PATH = Path("logs/attempts.csv")
PHRASE_TEMPLATE = "My voice is my password, and today's code is {digits}."
TEST_CONDITIONS = [
    "Genuine attempt",
    "Replay attack",
    "Synthetic voice (TTS / clone)",
    "Other attack",
]
# ======================================================================

LOG_FIELDS = [
    "timestamp", "username", "test_condition", "phrase",
    "fake_probability", "detector_label", "speaker_score", "speaker_match",
    "decision", "reason", "seconds",
]


def new_phrase() -> str:
    digits = " ".join(str(secrets.randbelow(10)) for _ in range(4))
    return PHRASE_TEMPLATE.format(digits=digits)


def _log(row: dict) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    is_new = not LOG_PATH.exists()
    with LOG_PATH.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if is_new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in LOG_FIELDS})


# ------------------------------ rendering ------------------------------
_COLORS = {  # (text, background)
    "ok": ("#0f5132", "#d1e7dd"),
    "deny": ("#842029", "#f8d7da"),
    "error": ("#664d03", "#fff3cd"),
}


def banner(kind: str, title: str, lines: list[str] | None = None) -> str:
    fg, bg = _COLORS[kind]
    body = "".join(f"<div style='margin-top:4px'>{html.escape(l)}</div>" for l in (lines or []))
    return (
        f"<div style='padding:14px 16px;border-radius:8px;background:{bg};color:{fg}'>"
        f"<div style='font-size:1.15em;font-weight:600'>{html.escape(title)}</div>{body}</div>"
    )


def score_table(det: dict, ver: dict) -> str:
    lo = dd.FAKE_THRESHOLD - dd.UNCERTAIN_BAND
    hi = dd.FAKE_THRESHOLD + dd.UNCERTAIN_BAND
    spoof_pass = {"real": "pass", "uncertain": f"uncertain ({UNCERTAIN_POLICY})", "fake": "fail"}[det["label"]]
    rows = [
        "| Check | Score | Rule | Result |",
        "|---|---|---|---|",
        f"| Spoof detector (probability the audio is fake) | {det['fake_probability']:.3f} "
        f"| real below {lo:.2f}, fake above {hi:.2f} | {spoof_pass} |",
        f"| Speaker match (cosine similarity) | {ver['score']:.3f} "
        f"| match at {ver['threshold']:.2f} or higher | {'pass' if ver['match'] else 'fail'} |",
    ]
    windows = ", ".join(f"{s:.2f}" for s in det["window_scores"])
    rows.append("")
    rows.append(f"Detector windows ({det['n_windows']} x {dd.WINDOW_SEC:.0f}s): {windows}")
    return "\n".join(rows)


# ------------------------------- enroll --------------------------------
def users_md() -> str:
    users = vf.list_users()
    return "Enrolled users: " + (", ".join(users) if users else "none yet")


def do_enroll(username, a1, a2, a3):
    try:
        user = vf.clean_username(username)
    except ValueError as e:
        return banner("error", "Check the username", [str(e)]), users_md()
    paths = [p for p in (a1, a2, a3) if p]
    if len(paths) < 2:
        return banner("error", "Add more samples", ["Record at least 2 samples (3 is better)."]), users_md()
    try:
        info = vf.enroll(user, paths)
    except ValueError as e:
        return banner("error", "Enrollment failed", [str(e)]), users_md()
    except Exception as e:  # noqa: BLE001  (model download/load problems, bad audio, ...)
        return banner("error", "Enrollment failed", [f"{type(e).__name__}: {e}"]), users_md()

    lines = [f"Saved a voiceprint from {info['n_samples']} samples."]
    if info["replaced"]:
        lines.append("This replaced the previous voiceprint for this user.")
    if info["pairwise_scores"]:
        lines.append("Sample-to-sample similarity: " + ", ".join(f"{s:.2f}" for s in info["pairwise_scores"]))
        if min(info["pairwise_scores"]) < vf.VERIFY_THRESHOLD:
            lines.append("Some samples differ a lot. Re-record in a quiet room, same microphone, same speaker.")
    return banner("ok", f"Enrolled {user}", lines), users_md()


def do_remove(username):
    try:
        user = vf.clean_username(username)
    except ValueError as e:
        return banner("error", "Check the username", [str(e)]), users_md()
    if vf.delete_user(user):
        return banner("ok", f"Removed {user}"), users_md()
    return banner("error", "User not found", [f"No voiceprint for '{user}'."]), users_md()


# -------------------------------- login --------------------------------
def do_login(username, audio_path, phrase, condition):
    t0 = time.time()
    empty = {}
    try:
        user = vf.clean_username(username)
    except ValueError as e:
        return banner("error", "Check the username", [str(e)]), "", empty
    if not vf.is_enrolled(user):
        return banner("error", "User not enrolled",
                      [f"No voiceprint for '{user}'. Enroll on the Enroll tab first."]), "", empty
    if not audio_path:
        return banner("error", "No recording", ["Record or upload audio, then press Log in."]), "", empty

    det = dd.detect_deepfake(audio_path)
    if det["error"]:
        return banner("error", "Could not analyze the audio", [det["error"]]), "", {"detector": det}
    try:
        ver = vf.verify(user, audio_path)
    except Exception as e:  # noqa: BLE001
        return banner("error", "Could not verify the voice", [f"{type(e).__name__}: {e}"]), "", {"detector": det}

    reasons = []
    if det["label"] == "fake":
        reasons.append("The audio was flagged as fake or synthetic.")
    elif det["label"] == "uncertain" and UNCERTAIN_POLICY == "reject":
        reasons.append("The spoof detector was unsure about this audio.")
    if not ver["match"]:
        reasons.append("The voice does not match the enrolled speaker.")
    granted = not reasons

    elapsed = round(time.time() - t0, 2)
    _log({
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "username": user, "test_condition": condition, "phrase": phrase,
        "fake_probability": det["fake_probability"], "detector_label": det["label"],
        "speaker_score": ver["score"], "speaker_match": ver["match"],
        "decision": "granted" if granted else "denied",
        "reason": " ".join(reasons), "seconds": elapsed,
    })

    if granted:
        view = banner("ok", f"Welcome, {user}", ["Voice matched and the audio passed the spoof check."])
    else:
        view = banner("deny", "Login denied", reasons)
    raw = {"phrase": phrase, "detector": det, "verifier": ver, "decision": "granted" if granted else "denied"}
    return view, score_table(det, ver), raw


# ---------------------------------- UI ----------------------------------
def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Voice login prototype") as demo:
        gr.Markdown("# Voice login\nEnroll a voice, then log in with a live recording. "
                    "Each login runs a spoof check and a speaker check.")

        with gr.Tab("Enroll"):
            gr.Markdown("Record 3 samples of about 8 seconds each. Speak naturally and use "
                        "different sentences for each sample.")
            e_user = gr.Textbox(label="Username", placeholder="alice")
            with gr.Row():
                e1 = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Sample 1")
                e2 = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Sample 2")
                e3 = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Sample 3")
            e_btn = gr.Button("Enroll voice", variant="primary")
            e_out = gr.HTML()
            e_users = gr.Markdown(users_md())
            with gr.Accordion("Remove a user", open=False):
                r_user = gr.Textbox(label="Username to remove")
                r_btn = gr.Button("Remove user")

        with gr.Tab("Log in"):
            l_user = gr.Textbox(label="Username", placeholder="alice")
            with gr.Row():
                l_phrase = gr.Textbox(label="Say this phrase", interactive=False, scale=4)
                l_new = gr.Button("New phrase", scale=1)
            l_audio = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Your recording")
            with gr.Accordion("Testing options", open=False):
                l_cond = gr.Dropdown(TEST_CONDITIONS, value=TEST_CONDITIONS[0], label="Test condition",
                                     info="Saved with each attempt in logs/attempts.csv.")
            l_btn = gr.Button("Log in", variant="primary")
            l_out = gr.HTML()
            l_scores = gr.Markdown()
            with gr.Accordion("Raw output", open=False):
                l_raw = gr.JSON()

        e_btn.click(do_enroll, [e_user, e1, e2, e3], [e_out, e_users])
        r_btn.click(do_remove, [r_user], [e_out, e_users])
        l_new.click(new_phrase, outputs=l_phrase)
        l_btn.click(do_login, [l_user, l_audio, l_phrase, l_cond], [l_out, l_scores, l_raw])
        demo.load(new_phrase, outputs=l_phrase)
        demo.load(users_md, outputs=e_users)
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="create a public https link (needed for the mic in Colab)")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    build_ui().launch(share=args.share, server_port=args.port)
