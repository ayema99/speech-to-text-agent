"""FastAPI server for the speech-to-text agent."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from transcribe import SUPPORTED_EXTENSIONS, SpeechToTextAgent

STATIC_DIR = Path(__file__).parent / "static"
MODEL_SIZE = os.environ.get("WHISPER_MODEL", "base")

agent: SpeechToTextAgent | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global agent
    agent = SpeechToTextAgent(model_size=MODEL_SIZE)
    yield
    agent = None


app = FastAPI(
    title="Speech-to-Text Agent",
    description="Convert speech to text using local Whisper models.",
    lifespan=lifespan,
)


class TranscriptionResponse(BaseModel):
    text: str
    language: str | None
    duration_seconds: float
    segments: list[dict]


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health():
    return {"status": "ok", "model": MODEL_SIZE}


@app.post("/api/transcribe", response_model=TranscriptionResponse)
async def transcribe_audio(
    file: UploadFile = File(...),
    language: str | None = Form(default=None),
    task: str = Form(default="transcribe"),
):
    if agent is None:
        raise HTTPException(status_code=503, detail="Transcription agent not ready")

    filename = file.filename or "audio.webm"
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported format '{suffix}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )

    if task not in {"transcribe", "translate"}:
        raise HTTPException(status_code=400, detail="task must be 'transcribe' or 'translate'")

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty audio file")

    try:
        result = agent.transcribe_bytes(
            data,
            filename=filename,
            language=language or None,
            task=task,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Transcription failed: {exc}") from exc

    return TranscriptionResponse(
        text=result.text,
        language=result.language,
        duration_seconds=result.duration_seconds,
        segments=result.segments,
    )


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
