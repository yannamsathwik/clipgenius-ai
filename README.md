# ClipGenius AI

An original OpusClip-inspired local MVP for turning long videos into short clips.

## Features in this version
- Upload MP4, MOV, MKV, AVI or WEBM videos
- Transcribe speech with faster-whisper
- Show a timestamped transcript and download it
- Rank candidate highlights using transcript-based heuristics
- Export clips in vertical 9:16, square 1:1 or landscape 16:9
- Export SRT caption files and download all clips in one ZIP

## Requirements
- Windows 10/11
- Python 3.10 or 3.11 recommended
- FFmpeg installed and available in PATH
- Internet connection the first time a Whisper model is downloaded

## Run on Windows (PowerShell)

Open this folder in VS Code, then run:

```powershell
py -3.11 -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m streamlit run app.py
```

If you already have a working virtual environment and faster-whisper installed,
you can copy the new `app.py` into your existing project and install any missing
requirements with:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

Then open the local URL Streamlit prints, usually http://localhost:8501.

## FFmpeg
Install FFmpeg for Windows and add its `bin` folder to the Windows PATH.
Close and reopen VS Code after changing PATH. Check with:

```powershell
ffmpeg -version
ffprobe -version
```

## Important notes
- The highlight score is a first-pass heuristic based on transcript text, not a
  trained virality model.
- The first transcription can be slow on a CPU. The `base` model is the
  recommended starting point.
- The current crop is center-crop. Automatic speaker/face tracking and animated
  captions are planned upgrades.
- This is an original prototype and is not affiliated with or a copy of OpusClip.
