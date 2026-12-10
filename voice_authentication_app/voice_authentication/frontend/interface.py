"""
Streamlit user interface.

Tabs
----
1. Authenticate      - username, random prompt, record/upload, submit, results
2. Register Voice    - enroll a user's reference sample into the database
3. Manage Users      - view / delete registered users

Thresholds can be tuned live from the sidebar (defaults come from config.py).
"""
from __future__ import annotations

import json
import random

import streamlit as st

import config
from backend import user_database
from backend.audio_processing import AudioError, preprocess, timestamped_name, to_wav_bytes
from backend.pipeline import AuthReport, authenticate

ENROLL_PROMPT = (
    "Hello, my name is ____, and I am registering my voice for this authentication "
    "system. I will speak naturally at my normal pace and volume so the system can "
    "learn the sound of my voice."
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
@st.cache_data
def load_prompts() -> list[str]:
    data = json.loads(config.PROMPTS_JSON.read_text(encoding="utf-8"))
    return data["prompts"] if isinstance(data, dict) else list(data)


def new_prompt() -> None:
    prompts = load_prompts()
    current = st.session_state.get("prompt")
    choices = [p for p in prompts if p != current] or prompts
    st.session_state.prompt = random.choice(choices)


@st.cache_resource(show_spinner="Loading models (first run downloads them, this can take a minute)...")
def load_models():
    from backend.deepfake_detection import get_detector
    from backend.speaker_verification import get_encoder
    return get_detector(), get_encoder()


def init_state() -> None:
    st.session_state.setdefault("prompt", None)
    if st.session_state.prompt is None:
        new_prompt()
    st.session_state.setdefault("rec_key", 0)
    st.session_state.setdefault("reg_key", 0)
    st.session_state.setdefault("report", None)


def test_audio_files() -> list[str]:
    if not config.TEST_AUDIO_DIR.exists():
        return []
    exts = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
    return sorted(p.name for p in config.TEST_AUDIO_DIR.iterdir() if p.suffix.lower() in exts)


def audio_picker(key_prefix: str, counter_key: str, record_label: str):
    """Shared record / upload / test-file widget. Returns (bytes | None, source_label)."""
    modes = ["Record with microphone", "Upload a file"]
    if key_prefix == "auth":
        modes.append("Use a demo file from test_audio/")
    mode = st.radio("Audio source", modes, horizontal=True, key=f"{key_prefix}_mode")

    audio_bytes, label = None, None
    if mode == modes[0]:
        rec = st.audio_input(record_label, key=f"{key_prefix}_rec_{st.session_state[counter_key]}")
        if rec is not None:
            audio_bytes, label = rec.getvalue(), "microphone recording"
    elif mode == modes[1]:
        up = st.file_uploader("Audio file (WAV preferred)", type=["wav", "flac", "mp3", "ogg", "m4a"],
                              key=f"{key_prefix}_up_{st.session_state[counter_key]}")
        if up is not None:
            audio_bytes, label = up.getvalue(), up.name
    else:
        files = test_audio_files()
        if not files:
            st.info(f"No audio files in `{config.TEST_AUDIO_DIR.name}/` yet. See README, section 'Demo recordings'.")
        else:
            name = st.selectbox("Demo file", files, key=f"{key_prefix}_testfile")
            audio_bytes, label = (config.TEST_AUDIO_DIR / name).read_bytes(), name
    return audio_bytes, label


# ---------------------------------------------------------------------------
# Results rendering
# ---------------------------------------------------------------------------
def render_report(report: AuthReport) -> None:
    st.subheader("Authentication Results")

    if report.deepfake is None:
        st.error(f"**Submission rejected:** {report.reason}")
        return

    st.success(f"Audio submitted ({report.audio_duration_sec:.1f}s of speech after trimming).")
    c1, c2 = st.columns(2)

    df = report.deepfake
    with c1:
        badge = "✅ PASS" if df.passed else "❌ FAIL"
        st.markdown(f"#### Stage 1 · Audio Authenticity  \n**{badge}**")
        st.metric("Authenticity score", f"{df.authenticity_pct:.1f}%",
                  delta=f"threshold {df.threshold * 100:.0f}%", delta_color="off")
        st.progress(min(max(df.authenticity_score, 0.0), 1.0))
        st.caption(f"Classification: **{df.classification}**")

    sp = report.speaker
    with c2:
        if sp is None:
            st.markdown("#### Stage 2 · Voice Identity  \n**⏭️ NOT EXECUTED**")
            st.caption("Skipped because the audio failed the authenticity check.")
        else:
            badge = "✅ PASS" if sp.passed else "❌ FAIL"
            st.markdown(f"#### Stage 2 · Voice Identity  \n**{badge}**")
            st.metric("Voice similarity", f"{sp.similarity_pct:.1f}%",
                      delta=f"threshold {sp.threshold_pct:.0f}%", delta_color="off")
            st.progress(min(max(sp.similarity, 0.0), 1.0))
            st.caption(f"Compared against registered sample for **{sp.username}**")

    if report.success:
        st.success("### FINAL RESULT: AUTHENTICATION SUCCESSFUL")
    else:
        st.error("### FINAL RESULT: AUTHENTICATION FAILED")
    st.write(f"**Why:** {report.reason}")

    st.code(report.to_text(), language=None)

    if config.SHOW_DEBUG_DETAILS:
        with st.expander("Model details"):
            st.json({
                "deepfake_model": df.model_id,
                "deepfake_raw_label_probs": df.raw_scores,
                "deepfake_windows_scored": df.n_windows,
                "speaker_model": sp.model_id if sp else None,
                "cosine_similarity_raw": round(sp.similarity, 4) if sp else None,
                "timings_sec": {k: round(v, 2) for k, v in report.timings.items()},
            })


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
def authenticate_tab(df_thr: float, sp_thr: float) -> None:
    users = user_database.list_users()

    # A. Username
    username = st.text_input("Username", placeholder="e.g. isaac", key="auth_user")
    if users:
        st.caption("Registered users: " + ", ".join(users))
    else:
        st.warning("No users registered yet. Use the **Register Voice** tab first.")

    # B. Randomized prompt + refresh
    st.markdown("**Read this prompt aloud:**")
    pc1, pc2 = st.columns([12, 1])
    with pc1:
        st.info(f"### “{st.session_state.prompt}”")
    with pc2:
        st.button("", icon=":material/refresh:", help="New prompt", on_click=new_prompt, key="refresh_prompt")

    # C. Recording
    audio_bytes, label = audio_picker("auth", "rec_key", "Record yourself reading the prompt")

    if audio_bytes:
        st.markdown("**Playback**")
        st.audio(audio_bytes, format="audio/wav")
        b1, b2, b3 = st.columns(3)
        with b1:
            if st.button("Re-record", icon=":material/restart_alt:", use_container_width=True):
                st.session_state.rec_key += 1
                st.session_state.report = None
                st.rerun()
        with b2:
            if st.button("Save recording locally", icon=":material/save:", use_container_width=True):
                try:
                    config.RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
                    dest = config.RECORDINGS_DIR / timestamped_name(username or "recording")
                    dest.write_bytes(to_wav_bytes(audio_bytes))
                    st.toast(f"Saved to {dest.relative_to(config.PROJECT_ROOT)}")
                except AudioError as exc:
                    st.error(str(exc))
        with b3:
            try:
                st.download_button("Download WAV", data=to_wav_bytes(audio_bytes),
                                   file_name=timestamped_name(username or "recording"),
                                   mime="audio/wav", icon=":material/download:", use_container_width=True)
            except AudioError as exc:
                st.error(str(exc))

    # D. Submit
    st.divider()
    missing = []
    if not username.strip():
        missing.append("username")
    if not audio_bytes:
        missing.append("audio recording")
    if missing:
        st.caption("To submit, provide: " + " and ".join(missing) + ".")

    if st.button("Submit for authentication", type="primary", disabled=bool(missing),
                 icon=":material/verified_user:", use_container_width=True):
        try:
            load_models()
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not load models: {exc}")
            st.stop()
        with st.status("Authenticating...", expanded=True) as status:
            def progress(stage, msg):
                status.write(msg)
            report = authenticate(username, audio_bytes, df_thr, sp_thr, progress=progress)
            status.update(label="Authentication complete", state="complete")
        st.session_state.report = report
        st.session_state.report_source = label
        new_prompt()  # next attempt gets a fresh sentence

    # E. Results
    if st.session_state.report is not None:
        st.caption(f"Submitted audio: {st.session_state.get('report_source', '')}")
        render_report(st.session_state.report)


def register_tab() -> None:
    st.markdown(
        "Enroll a user by recording a **10–20 second** reference sample in a quiet room. "
        "Longer, natural speech gives a more reliable voice profile."
    )
    username = st.text_input("New username", placeholder="e.g. isaac", key="reg_user")
    st.markdown("**Suggested enrollment script:**")
    st.info(ENROLL_PROMPT.replace("____", username.strip().title() or "____"))

    audio_bytes, _ = audio_picker("reg", "reg_key", "Record your reference sample")
    if audio_bytes:
        st.audio(audio_bytes, format="audio/wav")
        try:
            dur = preprocess(audio_bytes).duration_sec
            (st.success if dur >= 8 else st.warning)(
                f"{dur:.1f}s of speech detected" + ("" if dur >= 8 else " (aim for 10s or more)")
            )
        except AudioError as exc:
            st.error(str(exc))

    overwrite = st.checkbox("Overwrite if this user already exists")
    if st.button("Register voice", type="primary", disabled=not (username.strip() and audio_bytes),
                 icon=":material/person_add:"):
        try:
            dest = user_database.register_user(username, audio_bytes, overwrite=overwrite)
            st.success(f"Registered **{user_database.normalize_username(username)}** → "
                       f"`{dest.relative_to(config.PROJECT_ROOT).as_posix()}`")
            st.session_state.reg_key += 1
        except (ValueError, AudioError) as exc:
            st.error(str(exc))


def manage_tab() -> None:
    users = user_database.list_users()
    if not users:
        st.info("No registered users.")
        return
    for u in users:
        c1, c2, c3 = st.columns([2, 5, 1])
        c1.markdown(f"**{u}**")
        try:
            c2.audio(str(user_database.get_voice_file(u)))
        except user_database.UserNotFoundError as exc:
            c2.error(exc.args[0])
        if c3.button("Delete", key=f"del_{u}", icon=":material/delete:"):
            user_database.delete_user(u)
            st.rerun()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title=config.APP_TITLE, page_icon="🎙️", layout="centered")
    init_state()

    st.title("🎙️ " + config.APP_TITLE)
    st.caption("Two-stage demo: Stage 1 checks the audio is real human speech; "
               "Stage 2 checks the speaker matches the registered user.")

    with st.sidebar:
        st.header("Thresholds")
        df_thr = st.slider("Deepfake: min authenticity P(real)", 0.0, 1.0,
                           float(config.DEEPFAKE_THRESHOLD), 0.01)
        sp_thr = st.slider("Speaker: min cosine similarity", -0.2, 1.0,
                           float(config.SPEAKER_THRESHOLD), 0.01)
        st.caption("Defaults come from `config.py`. These are demo settings, "
                   "not production security guarantees.")
        st.header("Models")
        st.caption(f"Deepfake: `{config.DEEPFAKE_MODEL_ID}`")
        st.caption(f"Speaker: `{config.SPEAKER_MODEL_ID}`")
        if st.button("Preload models", icon=":material/download:"):
            try:
                load_models()
                st.success("Models ready.")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Model load failed: {exc}")

    t1, t2, t3 = st.tabs(["Authenticate", "Register Voice", "Manage Users"])
    with t1:
        authenticate_tab(df_thr, sp_thr)
    with t2:
        register_tab()
    with t3:
        manage_tab()
