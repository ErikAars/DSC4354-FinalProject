"""
Sequential two-stage authentication pipeline.

    submit -> preprocess -> Stage 1 (deepfake) --FAIL--> stop
                                     |
                                    PASS
                                     v
                           Stage 2 (speaker) -> SUCCESS / FAIL

The frontend calls `authenticate()` and renders the returned AuthReport.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from backend import user_database
from backend.audio_processing import AudioError, AudioSource, preprocess
from backend.deepfake_detection import DeepfakeResult, detect_deepfake
from backend.speaker_verification import SpeakerResult, verify_speaker


@dataclass
class AuthReport:
    username: str
    submitted: bool = False
    audio_duration_sec: float | None = None
    deepfake: DeepfakeResult | None = None
    speaker: SpeakerResult | None = None
    success: bool = False
    stage_failed: str | None = None   # "input" | "deepfake" | "speaker"
    reason: str = ""
    timings: dict = field(default_factory=dict)

    def to_text(self) -> str:
        """Plain-text report in the format shown in the project brief."""
        lines = ["AUTHENTICATION RESULTS", ""]
        if self.deepfake is None:
            lines += ["[FAIL] Audio Submission", f"Reason: {self.reason}", ""]
        else:
            tag = "PASS" if self.deepfake.passed else "FAIL"
            lines += [f"[{tag}] Audio Authenticity Check",
                      f"Authenticity Score: {self.deepfake.authenticity_pct:.0f}%", ""]
            if self.speaker is None:
                lines += ["[SKIPPED] Voice Identity Verification",
                          "Not executed (audio failed authenticity check)", ""]
            else:
                tag = "PASS" if self.speaker.passed else "FAIL"
                lines += [f"[{tag}] Voice Identity Verification",
                          f"Voice Similarity: {self.speaker.similarity_pct:.0f}%", ""]
        lines.append(f"FINAL RESULT: AUTHENTICATION {'SUCCESSFUL' if self.success else 'FAILED'}")
        return "\n".join(lines)


def authenticate(
    username: str,
    audio: AudioSource,
    deepfake_threshold: float | None = None,
    speaker_threshold: float | None = None,
    progress=None,
) -> AuthReport:
    """
    Run the full pipeline. `progress(stage, message)` is an optional callback
    the UI uses for live status updates.
    """
    say = progress or (lambda stage, msg: None)
    u = user_database.normalize_username(username)
    report = AuthReport(username=u)

    # ---- Input validation -------------------------------------------------
    if not u:
        report.stage_failed, report.reason = "input", "No username entered."
        return report
    if audio is None:
        report.stage_failed, report.reason = "input", "No audio recording provided."
        return report
    try:
        voice_file = user_database.get_voice_file(u)
    except user_database.UserNotFoundError as exc:
        report.stage_failed, report.reason = "input", exc.args[0]
        return report

    say("input", "Preprocessing audio...")
    t0 = time.perf_counter()
    try:
        processed = preprocess(audio)
    except AudioError as exc:
        report.stage_failed, report.reason = "input", str(exc)
        return report
    report.submitted = True
    report.audio_duration_sec = round(processed.duration_sec, 2)
    report.timings["preprocess"] = time.perf_counter() - t0

    # ---- Stage 1: deepfake detection --------------------------------------
    say("deepfake", "Stage 1: analyzing audio authenticity...")
    t0 = time.perf_counter()
    report.deepfake = detect_deepfake(processed, deepfake_threshold)
    report.timings["deepfake"] = time.perf_counter() - t0
    if not report.deepfake.passed:
        report.stage_failed = "deepfake"
        report.reason = (
            f"Audio classified as {report.deepfake.classification}: authenticity "
            f"{report.deepfake.authenticity_pct:.1f}% is below the "
            f"{report.deepfake.threshold * 100:.0f}% threshold. Voice identity check was not run."
        )
        return report

    # ---- Stage 2: speaker verification ------------------------------------
    say("speaker", f"Stage 2: comparing voice with registered sample for '{u}'...")
    t0 = time.perf_counter()
    report.speaker = verify_speaker(u, processed, voice_file, speaker_threshold)
    report.timings["speaker"] = time.perf_counter() - t0
    if not report.speaker.passed:
        report.stage_failed = "speaker"
        report.reason = (
            f"Speaker does not match '{u}': similarity {report.speaker.similarity:.3f} "
            f"is below the {report.speaker.threshold:.2f} threshold."
        )
        return report

    report.success = True
    report.reason = (
        f"Audio judged authentic ({report.deepfake.authenticity_pct:.1f}%) and voice matches "
        f"'{u}' (similarity {report.speaker.similarity:.3f} >= {report.speaker.threshold:.2f})."
    )
    return report
