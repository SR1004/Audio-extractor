import json
import os
import re
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
JOBS_DIR = BASE_DIR / "_jobs"
JOBS_DIR.mkdir(exist_ok=True)

MAX_JOB_AGE_SECONDS = 3600  # Clean up extracted temp files older than 1 hour

FORMAT_CONFIG = {
    "wav": {
        "ext": ".wav",
        "media_type": "audio/wav",
        "codec_args": ["-c:a", "pcm_s24le"],
        "label": "WAV (24-bit Lossless PCM)",
    },
    "flac": {
        "ext": ".flac",
        "media_type": "audio/flac",
        "codec_args": ["-c:a", "flac", "-compression_level", "8"],
        "label": "FLAC (Lossless Compressed)",
    },
    "mp3": {
        "ext": ".mp3",
        "media_type": "audio/mpeg",
        "codec_args": ["-c:a", "libmp3lame", "-b:a", "320k"],
        "label": "MP3 (320 kbps)",
    },
    "aac": {
        "ext": ".m4a",
        "media_type": "audio/mp4",
        "codec_args": ["-c:a", "aac", "-b:a", "320k", "-movflags", "+faststart"],
        "label": "AAC / M4A (320 kbps)",
    },
    "opus": {
        "ext": ".opus",
        "media_type": "audio/opus",
        "codec_args": ["-c:a", "libopus", "-b:a", "256k"],
        "label": "Opus (256 kbps)",
    },
    "copy": {
        "ext": None,  # Determined dynamically from source codec
        "media_type": "application/octet-stream",
        "codec_args": ["-c:a", "copy"],
        "label": "Original Stream Copy (Zero Re-encoding)",
    },
}

COPY_CODEC_MAP = {
    "aac": (".m4a", "audio/mp4"),
    "mp3": (".mp3", "audio/mpeg"),
    "opus": (".opus", "audio/opus"),
    "vorbis": (".ogg", "audio/ogg"),
    "flac": (".flac", "audio/flac"),
    "pcm_s16le": (".wav", "audio/wav"),
    "pcm_s24le": (".wav", "audio/wav"),
    "pcm_s32le": (".wav", "audio/wav"),
    "ac3": (".ac3", "audio/ac3"),
    "eac3": (".eac3", "audio/eac3"),
}

app = FastAPI(title="HQAUD — High-Quality Audio Extractor", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# In-memory index of active jobs for quick lookup
JOB_REGISTRY: dict[str, dict] = {}


def cleanup_old_jobs() -> None:
    """Remove job directories older than MAX_JOB_AGE_SECONDS."""
    now = time.time()
    for entry in JOBS_DIR.iterdir():
        if not entry.is_dir():
            continue
        try:
            if now - entry.stat().st_mtime > MAX_JOB_AGE_SECONDS:
                shutil.rmtree(entry, ignore_errors=True)
                JOB_REGISTRY.pop(entry.name, None)
        except OSError:
            pass


def sanitize_stem(filename: str) -> str:
    stem = Path(filename or "audio").stem
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    return cleaned or "extracted_audio"


def probe_audio_stream(video_path: Path) -> dict:
    """Inspect the first audio stream in the video using ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        "-select_streams",
        "a:0",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise HTTPException(status_code=400, detail="Unable to read video file with ffprobe.")

    try:
        info = json.loads(res.stdout or "{}")
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid media metadata.")

    streams = info.get("streams") or []
    if not streams:
        raise HTTPException(status_code=400, detail="No audio track found in the uploaded video.")

    stream = streams[0]
    fmt = info.get("format") or {}
    duration = stream.get("duration") or fmt.get("duration")

    return {
        "codec": stream.get("codec_name", "unknown"),
        "sample_rate": int(stream["sample_rate"]) if stream.get("sample_rate") else None,
        "channels": int(stream["channels"]) if stream.get("channels") else None,
        "channel_layout": stream.get("channel_layout", ""),
        "bit_rate": int(stream["bit_rate"]) if stream.get("bit_rate") else None,
        "duration_seconds": round(float(duration), 2) if duration else None,
    }


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    index_file = STATIC_DIR / "index.html"
    return HTMLResponse(content=index_file.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/api/extract")
async def extract_audio(
    file: UploadFile = File(...),
    audio_format: str = Form("wav"),
    sample_rate: str = Form("original"),
    channels: str = Form("original"),
) -> dict:
    cleanup_old_jobs()

    fmt_key = audio_format.lower().strip()
    if fmt_key not in FORMAT_CONFIG:
        raise HTTPException(status_code=400, detail=f"Unsupported format: {audio_format}")

    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    orig_name = file.filename or "upload.mp4"
    input_ext = Path(orig_name).suffix or ".mp4"
    input_path = job_dir / f"input{input_ext}"

    try:
        with input_path.open("wb") as out_f:
            while chunk := await file.read(1024 * 1024):
                out_f.write(chunk)
    except Exception as exc:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"Failed to save upload: {exc}")

    if input_path.stat().st_size == 0:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    source_info = probe_audio_stream(input_path)
    cfg = FORMAT_CONFIG[fmt_key]

    if fmt_key == "copy":
        ext, media_type = COPY_CODEC_MAP.get(
            source_info["codec"], (".mka", "audio/x-matroska")
        )
    else:
        ext = cfg["ext"]
        media_type = cfg["media_type"]

    stem = sanitize_stem(orig_name)
    output_filename = f"{stem}_audio{ext}"
    output_path = job_dir / output_filename

    cmd = ["ffmpeg", "-y", "-i", str(input_path), "-vn", "-map", "0:a:0"]
    cmd.extend(cfg["codec_args"])

    if fmt_key != "copy":
        if sample_rate in {"44100", "48000", "96000"}:
            cmd.extend(["-ar", sample_rate])
        if channels in {"1", "2"}:
            cmd.extend(["-ac", channels])

    cmd.append(str(output_path))

    proc = subprocess.run(cmd, capture_output=True, text=True)
    # Remove source video immediately to save disk space
    input_path.unlink(missing_ok=True)

    if proc.returncode != 0 or not output_path.exists():
        shutil.rmtree(job_dir, ignore_errors=True)
        err_tail = (proc.stderr or "").strip().splitlines()[-3:]
        raise HTTPException(
            status_code=500,
            detail="FFmpeg extraction failed: " + (" ".join(err_tail) or "unknown error"),
        )

    out_size = output_path.stat().st_size
    JOB_REGISTRY[job_id] = {
        "path": str(output_path),
        "filename": output_filename,
        "media_type": media_type,
    }

    return {
        "job_id": job_id,
        "output_filename": output_filename,
        "format": fmt_key,
        "format_label": cfg["label"],
        "output_size_bytes": out_size,
        "source_audio": source_info,
        "stream_url": f"/api/stream/{job_id}",
        "download_url": f"/api/download/{job_id}",
    }


def _resolve_job(job_id: str) -> dict:
    if not re.fullmatch(r"[a-f0-9]{12}", job_id):
        raise HTTPException(status_code=400, detail="Invalid job ID.")
    job = JOB_REGISTRY.get(job_id)
    if job and Path(job["path"]).exists():
        return job
    # Fallback scan if server reloaded
    job_dir = JOBS_DIR / job_id
    if job_dir.is_dir():
        files = [p for p in job_dir.iterdir() if p.is_file()]
        if files:
            p = files[0]
            return {"path": str(p), "filename": p.name, "media_type": "application/octet-stream"}
    raise HTTPException(status_code=404, detail="Extracted audio not found or expired.")


@app.get("/api/stream/{job_id}")
def stream_audio(job_id: str) -> FileResponse:
    job = _resolve_job(job_id)
    return FileResponse(path=job["path"], media_type=job["media_type"])


@app.get("/api/download/{job_id}")
def download_audio(job_id: str) -> FileResponse:
    job = _resolve_job(job_id)
    return FileResponse(
        path=job["path"],
        media_type=job["media_type"],
        filename=job["filename"],
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8090, reload=False)

