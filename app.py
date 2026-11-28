"""Run with: streamlit run app.py (after pip install -e .)."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import mimetypes
import os

import pandas as pd
import streamlit as st

from context_caption.captions import apply_edits
from context_caption.env import load_env, save_env
from context_caption.exporters import timeline, to_json, to_srt, to_vtt
from context_caption.media import MAX_BYTES, SUPPORTED
from context_caption.pipeline import Settings, process_cancellable
from context_caption.player import player_html
from context_caption.schema import Project
from context_caption.sounds import THRESHOLD, apply_sound_edits, format_sound

ROOT = Path(__file__).parent
ENV_FILE = ROOT / ".env"
st.set_page_config(page_title="Context Caption", page_icon="💬", layout="wide")
st.markdown("""<style>
.block-container{max-width:1250px;padding-top:2rem}
[data-testid="stMetric"]{background:white;border:1px solid #c7d2fe;border-left:4px solid #4338CA;padding:16px;border-radius:12px}
h1{letter-spacing:-.04em}
</style>""", unsafe_allow_html=True)
st.title("Every voice. In context.")
st.write("Turn recordings into speaker-aware captions. Review the words, name the voices, and export.")

with st.sidebar:
    st.subheader("Processing settings")
    model = st.selectbox("Whisper model", ["base", "tiny", "small", "medium", "large-v3"])
    language = st.text_input("Language code (blank = detect)", placeholder="en")
    # A widget can't be changed after it renders, so detected counts are applied on the next run.
    if "detected_speakers" in st.session_state:
        st.session_state.speaker_count = min(st.session_state.pop("detected_speakers"), 20)
    st.session_state.setdefault("speaker_count", 0)
    count = st.number_input("Known speaker count (0 = detect)", min_value=0, max_value=20,
                            key="speaker_count")
    sounds = st.checkbox("Detect background sounds", value=False,
                         help="Adds bracketed cues such as [dog barking]. Slower on CPU.")
    sound_threshold = THRESHOLD
    if sounds:
        sound_threshold = st.slider(
            "Sound confidence needed", 0.1, 0.9, THRESHOLD, 0.05,
            help="Lower finds quieter sounds under speech but adds more wrong cues.")
    with st.expander("Model access"):
        # Re-read .env every run so edits to the file show up without restarting the app.
        load_env(ENV_FILE)
        env_token = os.getenv("HF_TOKEN", "")
        if st.session_state.get("env_token") != env_token:
            st.session_state.env_token = st.session_state.hf_token = env_token
        token = st.text_input("Hugging Face read token", type="password", key="hf_token")
        if st.button("Save token to .env", disabled=token == env_token, width="stretch"):
            save_env("HF_TOKEN", token.strip(), ENV_FILE)
            st.rerun()
        st.caption("Loaded from .env (or the shell) and editable here. "
                   "Saving writes it to .env, which git ignores. Never included in project exports.")
        st.link_button("Accept diarization model access", "https://huggingface.co/pyannote/speaker-diarization-community-1")
    with st.expander("Advanced"):
        device = st.selectbox("Compute device", ["cpu", "cuda"])
        batch = st.select_slider("Batch size", [1, 2, 4, 8, 16], value=4)
        st.caption("CPU works on macOS, Windows, and Linux. NVIDIA CUDA is optional.")
    if st.button("Clear session", width="stretch"):
        for key in list(st.session_state):
            del st.session_state[key]
        st.rerun()

upload_tab, reopen_tab = st.tabs(["New recording", "Open saved project"])
with upload_tab:
    col1, col2 = st.columns([3, 1])
    with col1:
        # A new recording goes back to auto-detect instead of reusing the last detected count.
        upload = st.file_uploader("Upload audio or video", type=sorted(s[1:] for s in SUPPORTED),
                                  on_change=lambda: st.session_state.update(speaker_count=0))
        consent = st.checkbox("I have permission to process the voices in this recording.")
    with col2:
        st.write("Explore first")
        if st.button("Load sample project", width="stretch"):
            st.session_state.project = Project.from_dict(json.loads(
                (ROOT / "examples/demo_project.json").read_text(encoding="utf-8")
            ))
            sample = ROOT / "examples/demo.wav"
            st.session_state.media = sample.read_bytes() if sample.exists() else None
            st.session_state.mime = "audio/wav"
            st.session_state.revision = st.session_state.get("revision", 0) + 1
            st.session_state.detected_speakers = len(st.session_state.project.speakers)
            st.rerun()
    if not (upload and consent):
        st.caption("Upload a recording and confirm permission to enable caption generation.")
    if st.button("Generate captions", type="primary", disabled=not(upload and consent), width="stretch"):
        try:
            if upload.size > MAX_BYTES:
                raise ValueError("Upload limit is 200 MiB.")
            settings = Settings(model=model, device=device, batch_size=batch,
                                language=language.strip() or None,
                                min_speakers=int(count) or None, max_speakers=int(count) or None,
                                emotions=True, sounds=sounds,
                                sound_threshold=sound_threshold, token=token)
            settings.validate()
            bar = st.progress(0, text="Starting")
            cancel_slot = st.empty()
            cancel_slot.button("Cancel processing")  # Any rerun stops this run and kills its worker.
            status = {"value": 0.0, "label": "Starting"}

            def update(value, label):
                if value is not None:
                    status.update(value=value, label=label)
                bar.progress(status["value"], text=status["label"])

            with TemporaryDirectory(prefix="caption-upload-") as directory:
                path = Path(directory) / ("input" + Path(upload.name).suffix.lower())
                path.write_bytes(upload.getvalue())
                project = process_cancellable(path, settings, directory, update)
            cancel_slot.empty()
            st.session_state.project = project
            st.session_state.media = upload.getvalue()
            st.session_state.mime = mimetypes.guess_type(upload.name)[0] or "audio/wav"
            st.session_state.revision = st.session_state.get("revision", 0) + 1
            st.session_state.detected_speakers = len(project.speakers)
        except Exception:
            # Avoid rendering upstream exception strings that may include signed URLs/tokens.
            st.error("Processing failed. Check ML installation, FFmpeg, model access, and memory. "
                     "Try CPU, the tiny model, and batch size 1. Your previous project is retained.")
        if "detected_speakers" in st.session_state:
            st.rerun()  # Outside the try so the rerun isn't caught as a processing failure.
with reopen_tab:
    saved = st.file_uploader("Project JSON", type=["json"])
    if st.button("Open project", disabled=saved is None):
        try:
            if saved.size > 10 * 1024 * 1024:
                raise ValueError("Project JSON limit is 10 MiB.")
            candidate = Project.from_dict(json.loads(saved.getvalue()))
            st.session_state.project = candidate
            st.session_state.media = None
            st.session_state.revision = st.session_state.get("revision", 0) + 1
            st.session_state.detected_speakers = len(candidate.speakers)
        except (ValueError, TypeError, KeyError):
            st.error("Could not open this project. Use a valid Context Caption JSON export.")
        if "detected_speakers" in st.session_state:
            st.rerun()
    attachment = st.file_uploader("Attach original media for playback (optional)",
                                  type=sorted(s[1:] for s in SUPPORTED), key="attach_media")
    if st.button("Attach media", disabled=attachment is None):
        st.session_state.media = attachment.getvalue()
        st.session_state.mime = mimetypes.guess_type(attachment.name)[0] or "audio/wav"

project = st.session_state.get("project")
if project is None:
    st.info("Upload a recording or load the sample to begin. Models download only during real processing.")
    st.stop()

revision = st.session_state.get("revision", 0)
if project.metadata.get("mode") == "demo":
    st.info("Sample project: predefined captions and sound cues over synthetic speech and effects. "
            "Only the emotion cues come from a model.")
if not project.captions:
    st.warning("No speech was detected. Try a recording with clearer speech.")
    if not project.sounds:
        st.stop()
metrics = st.columns(4)
metrics[0].metric("Caption cues", len(project.captions))
metrics[1].metric("Speaker labels", len(project.speakers))
metrics[2].metric("Sound cues", len(project.sounds))
metrics[3].metric("Language", project.language.upper())

preview, editor, words, export = st.tabs(["Playback", "Review & edit", "Word timestamps", "Export"])
with editor:
    st.subheader("Name the voices")
    with st.form(f"names-{revision}"):
        names = {}
        for speaker, name in sorted(project.speakers.items()):
            names[speaker] = st.text_input(speaker, value=name, key=f"name-{revision}-{speaker}")
        if st.form_submit_button("Save speaker names"):
            if all(n.strip() for n in names.values()):
                project.speakers = {key: names[key].strip() for key in project.speakers}
                st.success("Speaker names saved.")
            else:
                st.error("Speaker names cannot be blank.")
    st.subheader("Correct the captions")
    st.caption("Times are seconds. Original words and their alignment remain available after edits. "
               "Text edits clear emotion estimates; playback then shows the edited cue without word highlighting.")
    rows = [{"id": c.id, "start": c.start, "end": c.end,
             "speaker": c.speaker, "text": c.text} for c in project.captions]
    frame = st.data_editor(pd.DataFrame(rows, columns=["id", "start", "end", "speaker", "text"]),
        hide_index=True, disabled=["id"],
        key=f"editor-{revision}", width="stretch",
        column_config={"speaker": st.column_config.SelectboxColumn(options=sorted(project.speakers)),
                       "start": st.column_config.NumberColumn(min_value=0, format="%.3f"),
                       "end": st.column_config.NumberColumn(min_value=0, format="%.3f"),
                       "text": st.column_config.TextColumn(width="large")})
    st.subheader("Background sounds")
    st.caption("Describe non-speech sounds in lowercase present tense, such as dog barking or "
               "door slams. Brackets are added for you. Add rows for sounds that were missed; "
               "delete rows that are wrong or unimportant. Save caption edits stores both tables.")
    sound_rows = pd.DataFrame(
        [{"id": s.id, "start": s.start, "end": s.end, "text": s.text} for s in project.sounds],
        columns=["id", "start", "end", "text"],
    ).astype({"id": "Int64", "start": "float64", "end": "float64", "text": "object"})
    sound_frame = st.data_editor(sound_rows, hide_index=True, disabled=["id"], num_rows="dynamic",
        key=f"sounds-{revision}", width="stretch",
        column_config={"start": st.column_config.NumberColumn(min_value=0, format="%.3f"),
                       "end": st.column_config.NumberColumn(min_value=0, format="%.3f"),
                       "text": st.column_config.TextColumn("sound", width="large")})
    # One save for both tables: saving resets the editors, so a second button would drop
    # whatever was still unsaved in the other table.
    if st.button("Save caption edits", type="primary"):
        try:
            cleaned = sound_frame.astype(object).where(sound_frame.notna(), None)
            st.session_state.project = apply_sound_edits(
                apply_edits(project, frame.to_dict("records")), cleaned.to_dict("records"))
            st.session_state.revision = revision + 1
            st.rerun()
        except (ValueError, TypeError) as exc:
            st.error(str(exc))
with preview:
    show_sounds = st.checkbox("Show background sound cues", value=True)
    st.caption("Speaker names accompany colors. Larger words were spoken louder than that speaker's usual level; "
               "smaller words, quieter. Text emotion is an uncertain inference, not a measurement of feelings. "
               "Sounds appear in brackets, apart from speech.")
    if st.session_state.get("media"):
        st.iframe(player_html(st.session_state.media, st.session_state.mime,
                                    project, True, show_sounds), height=650,
                  alt="Recording with synchronized speaker captions and sound cues")
    else:
        st.info("Attach the original recording in Open saved project to enable synchronized playback.")
    query = st.text_input("Search transcript")
    cues = [(is_sound, c, format_sound(c) if is_sound else c.text)
            for is_sound, c in timeline(project, show_sounds)]
    matches = [cue for cue in cues if not query or query.casefold() in cue[2].casefold()]
    if query:
        st.caption(f"{len(matches)} of {len(cues)} cues match.")
    for is_sound, c, text in matches:
        who = "Sound" if is_sound else project.speakers[c.speaker]
        st.write(f"{c.start:.2f}–{c.end:.2f}s · **{who}**")
        st.text(text)
with words:
    st.caption("These are original model/sample words. Empty times mean alignment was unavailable.")
    st.dataframe(pd.DataFrame([
        {"cue": c.id, **w.__dict__} for c in project.captions for w in c.words
    ]), hide_index=True, width="stretch")
with export:
    include_sounds = st.checkbox("Include background sound cues in subtitles", value=True)
    cols = st.columns(3)
    cols[0].download_button("Download SRT", to_srt(project, True, include_sounds),
                          "captions.srt", "text/plain", width="stretch")
    cols[1].download_button("Download VTT", to_vtt(project, True, include_sounds),
                          "captions.vtt", "text/vtt", width="stretch")
    cols[2].download_button("Save project JSON", to_json(project),
                          "caption-project.json", "application/json", width="stretch")
    st.caption("JSON preserves names, edits, original words, sound cues, and model metadata. "
               "Media and tokens are excluded. SRT carries speaker names; VTT adds color styling "
               "where supported. Sound cues export as their own bracketed cues, such as [dog barking].")
    st.json(project.metadata, expanded=False)
