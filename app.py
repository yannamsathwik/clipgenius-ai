import os
import re
import json
import shutil
import zipfile
import tempfile
import subprocess
from pathlib import Path
from typing import List, Dict, Tuple

import streamlit as st
from faster_whisper import WhisperModel

APP_NAME = "ClipGenius AI"
st.set_page_config(page_title=APP_NAME, page_icon="🎬", layout="wide")

# ---------- Styling ----------
st.markdown("""
<style>
    .stApp { background: #0b1020; color: #eef2ff; }
    [data-testid="stSidebar"] { background: #11182b; }
    .hero {
        padding: 26px 28px; border: 1px solid #263451; border-radius: 18px;
        background: linear-gradient(120deg, #172443, #11182b 65%, #202044);
        margin-bottom: 22px;
    }
    .hero h1 { margin: 0; color: #ffffff; font-size: 2.2rem; }
    .hero p { color: #b9c7e4; margin: 8px 0 0 0; }
    .metric {
        background: #121c32; border: 1px solid #263451; border-radius: 14px;
        padding: 14px 16px;
    }
    .clip-card {
        border: 1px solid #263451; border-radius: 14px; padding: 14px;
        background: #111a2e; margin-bottom: 12px;
    }
    div.stButton > button[kind="primary"] {
        background: #7257ff; border: 0; color: white; border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)

# ---------- Helpers ----------
def run_cmd(args: List[str]) -> subprocess.CompletedProcess:
    return subprocess.run(args, capture_output=True, text=True)

def check_tools() -> Tuple[bool, str]:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        return False, "FFmpeg and FFprobe were not found. Install FFmpeg and add its bin folder to PATH."
    return True, ""

def probe_duration(video_path: str) -> float:
    result = run_cmd([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", video_path
    ])
    if result.returncode != 0:
        raise RuntimeError(result.stderr or "Could not read video metadata.")
    return float(result.stdout.strip())

def fmt_time(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

def transcribe_video(video_path: str, model_size: str, language_choice: str):
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    language = None if language_choice == "Auto detect" else language_choice
    segments, info = model.transcribe(
        video_path, language=language, beam_size=5, vad_filter=True
    )
    rows = []
    for seg in segments:
        txt = (seg.text or "").strip()
        if txt:
            rows.append({"start": float(seg.start), "end": float(seg.end), "text": txt})
    return rows, info

def make_sentences(segments: List[Dict]) -> List[Dict]:
    """Combine Whisper segments into readable sentence-sized units."""
    units, current = [], None
    for seg in segments:
        if current is None:
            current = {"start": seg["start"], "end": seg["end"], "text": seg["text"]}
        else:
            gap = seg["start"] - current["end"]
            if gap > 1.1 or (current["end"] - current["start"] > 12):
                units.append(current)
                current = {"start": seg["start"], "end": seg["end"], "text": seg["text"]}
            else:
                current["end"] = seg["end"]
                current["text"] += " " + seg["text"]
        if re.search(r'[.!?]["\']?$', current["text"]) and current["end"] - current["start"] >= 2.5:
            units.append(current)
            current = None
    if current:
        units.append(current)
    return units

HOOK_WORDS = {
    "secret", "mistake", "important", "amazing", "surprising", "why", "how",
    "never", "always", "best", "worst", "truth", "actually", "problem",
    "solution", "learn", "stop", "remember", "imagine", "because", "first"
}

def score_text(text: str, duration: float) -> float:
    words = re.findall(r"\b[\w']+\b", text.lower())
    if not words:
        return 0
    score = 0.0
    score += min(4.0, sum(1 for w in words if w in HOOK_WORDS) * 0.9)
    score += 1.0 if "?" in text else 0
    score += 0.5 if "!" in text else 0
    score += 0.7 if re.search(r"\b(you|your|we|I)\b", text, re.I) else 0
    score += min(1.2, len(words) / 65)
    # Prefer clips in a practical short-form duration range.
    score += 1.2 if 25 <= duration <= 55 else (0.5 if 15 <= duration <= 60 else 0)
    return score

def detect_highlights(segments: List[Dict], max_clips: int, min_len: int, max_len: int):
    units = make_sentences(segments)
    if not units:
        return []
    candidates = []
    for i in range(len(units)):
        start = units[i]["start"]
        picked = []
        end = start
        for j in range(i, len(units)):
            picked.append(units[j])
            end = units[j]["end"]
            duration = end - start
            if duration >= min_len:
                text = " ".join(x["text"] for x in picked)
                candidates.append({
                    "start": start, "end": end, "duration": duration,
                    "text": text, "score": score_text(text, duration)
                })
            if duration >= max_len:
                break
    candidates.sort(key=lambda x: x["score"], reverse=True)
    chosen = []
    for item in candidates:
        # Avoid near-identical clips that overlap heavily.
        overlaps = any(
            min(item["end"], old["end"]) - max(item["start"], old["start"])
            > 0.45 * min(item["duration"], old["duration"])
            for old in chosen
        )
        if not overlaps:
            chosen.append(item)
        if len(chosen) >= max_clips:
            break
    chosen.sort(key=lambda x: x["start"])
    return chosen

def srt_timestamp(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

def create_srt(segments: List[Dict], clip_start: float, clip_end: float) -> str:
    lines, idx = [], 1
    for seg in segments:
        start = max(seg["start"], clip_start)
        end = min(seg["end"], clip_end)
        if end <= start:
            continue
        lines += [
            str(idx),
            f"{srt_timestamp(start-clip_start)} --> {srt_timestamp(end-clip_start)}",
            seg["text"],
            ""
        ]
        idx += 1
    return "\n".join(lines)

def export_clip(video_path: str, out_path: str, start: float, end: float, aspect: str):
    if aspect == "9:16 Vertical":
        vf = "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920"
    elif aspect == "1:1 Square":
        vf = "scale=1080:1080:force_original_aspect_ratio=increase,crop=1080:1080"
    else:
        vf = "scale=1920:1080:force_original_aspect_ratio=increase,crop=1920:1080"
    result = run_cmd([
        "ffmpeg", "-y", "-ss", f"{start:.3f}", "-i", video_path,
        "-t", f"{max(0.1, end-start):.3f}", "-vf", vf,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", out_path
    ])
    if result.returncode != 0:
        raise RuntimeError(result.stderr[-1800:] or "FFmpeg could not export this clip.")

def save_upload(uploaded_file, folder: str) -> str:
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", uploaded_file.name)
    path = os.path.join(folder, safe_name)
    with open(path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return path

# ---------- Session state ----------
for key, default in {
    "work_dir": None, "video_path": None, "video_name": None, "duration": None,
    "transcript": None, "language": None, "clips": None, "clip_paths": None,
    "zip_bytes": None
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ---------- Header ----------
st.markdown("""
<div class="hero">
  <h1>🎬 ClipGenius AI</h1>
  <p>Turn long videos into short, shareable clips — automatically.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## ⚙️ Clip settings")
    model_size = st.selectbox("Transcription model", ["base", "small", "medium"], index=0,
                              help="Larger models may be more accurate but need more time and memory.")
    language_choice = st.selectbox("Video language", ["Auto detect", "en", "hi", "te", "ta", "es", "fr"])
    max_clips = st.slider("Number of clips", 1, 10, 5)
    min_len = st.slider("Minimum clip length (seconds)", 10, 45, 20)
    max_len = st.slider("Maximum clip length (seconds)", 30, 90, 60)
    aspect = st.selectbox("Clip format", ["9:16 Vertical", "1:1 Square", "16:9 Landscape"])
    st.caption("Highlight ranking is a transcript-based first version, not a guaranteed virality prediction.")

tools_ok, tools_message = check_tools()
if not tools_ok:
    st.error(tools_message)
    st.info("On Windows, install FFmpeg, add its `bin` folder to PATH, then restart VS Code.")

left, right = st.columns([1.15, 0.85], gap="large")
with left:
    st.subheader("1. Upload your video")
    uploaded = st.file_uploader("Choose a video file", type=["mp4", "mov", "mkv", "avi", "webm"])
    if uploaded and st.button("Load video", type="primary", disabled=not tools_ok):
        work_dir = tempfile.mkdtemp(prefix="clipgenius_")
        video_path = save_upload(uploaded, work_dir)
        try:
            duration = probe_duration(video_path)
            st.session_state.update({
                "work_dir": work_dir, "video_path": video_path,
                "video_name": uploaded.name, "duration": duration,
                "transcript": None, "clips": None, "clip_paths": None, "zip_bytes": None
            })
            st.success("Video loaded successfully.")
        except Exception as e:
            st.error(f"Could not load video: {e}")

with right:
    st.subheader("Your workspace")
    if st.session_state.video_path:
        st.markdown(f"<div class='metric'><b>File</b><br>{st.session_state.video_name}<br><br><b>Duration</b><br>{fmt_time(st.session_state.duration)}</div>", unsafe_allow_html=True)
        st.video(st.session_state.video_path)
    else:
        st.markdown("<div class='metric'>Upload a video to start creating clips.</div>", unsafe_allow_html=True)

if st.session_state.video_path:
    st.divider()
    st.subheader("2. Transcribe your video")
    if st.session_state.transcript is None:
        if st.button("✨ Generate transcript", type="primary"):
            try:
                with st.spinner("Listening to your video with Whisper... This can take a while on a CPU."):
                    transcript, info = transcribe_video(
                        st.session_state.video_path, model_size, language_choice
                    )
                st.session_state.transcript = transcript
                st.session_state.language = getattr(info, "language", "unknown")
                st.success(f"Transcription complete. Detected language: {st.session_state.language}")
            except Exception as e:
                st.error(f"Transcription failed: {e}")
    else:
        st.success(f"Transcript ready · detected language: {st.session_state.language}")
        transcript_text = "\n".join(
            f"[{fmt_time(s['start'])} - {fmt_time(s['end'])}] {s['text']}"
            for s in st.session_state.transcript
        )
        st.text_area("Timestamped transcript", transcript_text, height=230)
        st.download_button("⬇️ Download transcript (.txt)", transcript_text,
                           file_name="clipgenius_transcript.txt", mime="text/plain")

    if st.session_state.transcript:
        st.divider()
        st.subheader("3. Find highlights")
        st.write("ClipGenius AI ranks sections using transcript cues, questions, hooks and clip length.")
        if st.button("🔎 Find my best moments", type="primary"):
            clips = detect_highlights(
                st.session_state.transcript, max_clips, min_len, max_len
            )
            if not clips:
                st.warning("No suitable sections found. Try a shorter minimum clip length or a longer video.")
            else:
                st.session_state.clips = clips
                st.session_state.clip_paths = None
                st.session_state.zip_bytes = None
                st.success(f"Found {len(clips)} candidate clips.")

    if st.session_state.clips:
        st.divider()
        st.subheader("4. Review selected moments")
        for i, clip in enumerate(st.session_state.clips, start=1):
            with st.container():
                st.markdown(f"""
                <div class="clip-card">
                <b>Clip {i}</b> · {fmt_time(clip['start'])} – {fmt_time(clip['end'])}
                · {int(clip['duration'])} sec · Match score {clip['score']:.1f}
                <br><br>{clip['text'][:420]}{'...' if len(clip['text']) > 420 else ''}
                </div>
                """, unsafe_allow_html=True)
        if st.button("🎞️ Generate video clips", type="primary"):
            out_dir = os.path.join(st.session_state.work_dir, "clips")
            os.makedirs(out_dir, exist_ok=True)
            paths = []
            progress = st.progress(0)
            status = st.empty()
            try:
                for i, clip in enumerate(st.session_state.clips, start=1):
                    status.write(f"Rendering clip {i} of {len(st.session_state.clips)}...")
                    mp4_path = os.path.join(out_dir, f"clip_{i:02d}.mp4")
                    export_clip(st.session_state.video_path, mp4_path,
                                clip["start"], clip["end"], aspect)
                    srt_path = os.path.join(out_dir, f"clip_{i:02d}.srt")
                    with open(srt_path, "w", encoding="utf-8") as f:
                        f.write(create_srt(st.session_state.transcript, clip["start"], clip["end"]))
                    paths.append((mp4_path, srt_path))
                    progress.progress(i / len(st.session_state.clips))
                zip_path = os.path.join(st.session_state.work_dir, "ClipGeniusAI_clips.zip")
                with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                    for mp4_path, srt_path in paths:
                        zf.write(mp4_path, arcname=os.path.basename(mp4_path))
                        zf.write(srt_path, arcname=os.path.basename(srt_path))
                with open(zip_path, "rb") as f:
                    st.session_state.zip_bytes = f.read()
                st.session_state.clip_paths = paths
                status.success("Your clips are ready!")
            except Exception as e:
                status.empty()
                st.error(f"Clip generation failed: {e}")

    if st.session_state.clip_paths:
        st.divider()
        st.subheader("5. Your generated clips")
        for i, (mp4_path, srt_path) in enumerate(st.session_state.clip_paths, start=1):
            st.markdown(f"**Clip {i}**")
            st.video(mp4_path)
            with open(mp4_path, "rb") as f:
                st.download_button(f"Download clip {i}", f.read(),
                                   file_name=os.path.basename(mp4_path),
                                   mime="video/mp4", key=f"download_mp4_{i}")
            with open(srt_path, "rb") as f:
                st.download_button(f"Download captions for clip {i}", f.read(),
                                   file_name=os.path.basename(srt_path),
                                   mime="application/x-subrip", key=f"download_srt_{i}")
        if st.session_state.zip_bytes:
            st.download_button("📦 Download all clips + captions (ZIP)",
                               st.session_state.zip_bytes,
                               file_name="ClipGeniusAI_clips.zip",
                               mime="application/zip", type="primary")

st.markdown("---")
st.caption("ClipGenius AI · Local prototype. Your uploaded video is processed on your computer when you run this app locally.")
