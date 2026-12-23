"""FastAPI server for the speech-to-text agent."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.types import ASGIApp, Receive, Scope, Send

from transcribe import (
    GEMINI_MODEL,
    SUPPORTED_EXTENSIONS,
    SpeechToTextAgent,
    is_serverless,
    resolve_backend,
)

STATIC_DIR = Path(__file__).parent / "static"
MODEL_SIZE = os.environ.get("WHISPER_MODEL", "base")
APP_VERSION = "1.4.0"

agent: SpeechToTextAgent | None = None


def _google_error_status(exc: Exception) -> int | None:
    try:
        from google.genai import errors as genai_errors
    except ImportError:
        return None

    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        if code in (401, 403, 429, 503):
            return int(code)
    return None


def _friendly_transcription_error(exc: Exception) -> str:
    google_status = _google_error_status(exc)
    if google_status is not None:
        if google_status == 429:
            return (
                "Google Gemini rate limit or quota exceeded. Wait a moment and try again, "
                "or check your quota at aistudio.google.com."
            )
        if google_status == 503:
            return (
                "Google Gemini is temporarily unavailable or overloaded. Wait a moment and try again."
            )
        return "Invalid or missing Gemini API key. Check GEMINI_API_KEY (or GOOGLE_API_KEY) in your environment variables."

    try:
        from openai import APIStatusError
    except ImportError:
        return f"Transcription failed: {exc}"

    if isinstance(exc, APIStatusError):
        if exc.status_code == 429:
            body = exc.body if isinstance(exc.body, dict) else {}
            code = body.get("error", {}).get("code") if body else None
            if code == "insufficient_quota":
                return (
                    "OpenAI quota exceeded. Add billing/credits at platform.openai.com/settings/billing, "
                    "or switch to Browser live mode in the dropdown (free, works in Chrome/Edge)."
                )
            return "OpenAI rate limit reached. Wait a moment and try again."
        if exc.status_code == 401:
            return "Invalid OpenAI API key. Check OPENAI_API_KEY in Vercel environment variables."
    return f"Transcription failed: {exc}"


def _transcription_error_status(exc: Exception) -> int:
    google_status = _google_error_status(exc)
    if google_status is not None:
        return 401 if google_status == 403 else google_status

    try:
        from openai import APIStatusError
    except ImportError:
        return 500

    if isinstance(exc, APIStatusError):
        if exc.status_code == 429:
            return 429
        if exc.status_code == 401:
            return 401
    return 500


def get_agent() -> SpeechToTextAgent:
    global agent
    if agent is None:
        agent = SpeechToTextAgent(model_size=MODEL_SIZE)
    return agent


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield
    global agent
    agent = None


app = FastAPI(
    title="Speech-to-Text Agent",
    description="Convert speech to text using local Whisper or OpenAI API.",
    lifespan=lifespan,
)


class RestoreVercelPathMiddleware:
    """Undo a leftover rewrite that delivers every request as /api/index."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            path = scope.get("path") or "/"
            if path == "/api/index" or path.startswith("/api/index/"):
                headers = {
                    key.decode("latin-1").lower(): value.decode("latin-1")
                    for key, value in scope.get("headers", [])
                }
                original = (
                    headers.get("x-forwarded-uri")
                    or headers.get("x-invoke-path")
                    or ""
                ).split("?")[0]
                if original and original != "/api/index" and not original.startswith("/api/index/"):
                    restored = original if original.startswith("/") else f"/{original}"
                else:
                    restored = path[len("/api/index"):] or "/"
                scope = {**scope, "path": restored, "raw_path": restored.encode("utf-8")}
        await self.app(scope, receive, send)


app.add_middleware(RestoreVercelPathMiddleware)


class TranscriptionResponse(BaseModel):
    text: str
    language: str | None
    duration_seconds: float
    segments: list[dict]
    backend: str


@app.get("/")
async def index():
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    return Response(
        content=html,
        media_type="text/html",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "X-App-Version": APP_VERSION,
        },
    )


@app.get("/health")
async def health():
    backend = resolve_backend()
    return {
        "status": "ok",
        "version": APP_VERSION,
        "model": MODEL_SIZE,
        "backend": backend,
        "gemini_model": GEMINI_MODEL,
        "serverless": is_serverless(),
        "openai_configured": bool(os.environ.get("OPENAI_API_KEY")),
        "google_configured": bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")),
        "openai_fallback": backend == "google" and bool(os.environ.get("OPENAI_API_KEY")),
        "features": ["live-captions", "browser-live", "server-transcription"],
    }


@app.post("/api/transcribe", response_model=TranscriptionResponse)
async def transcribe_audio(
    file: UploadFile = File(...),
    language: str | None = Form(default=None),
    task: str = Form(default="transcribe"),
):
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
        result = get_agent().transcribe_bytes(
            data,
            filename=filename,
            language=language or None,
            task=task,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        detail = _friendly_transcription_error(exc)
        status_code = _transcription_error_status(exc)
        raise HTTPException(status_code=status_code, detail=detail) from exc

    return TranscriptionResponse(
        text=result.text,
        language=result.language,
        duration_seconds=result.duration_seconds,
        segments=result.segments,
        backend=result.backend,
    )


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
