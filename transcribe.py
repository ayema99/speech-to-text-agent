"""Speech-to-text transcription with local Whisper, Gemini, or OpenAI backends."""

from __future__ import annotations

import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Literal

SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm", ".mp4", ".mpeg", ".mpga", ".oga"}

BackendName = Literal["local", "openai", "google"]

logger = logging.getLogger(__name__)

# Stable Flash-Lite ID: lower latency than gemini-flash-latest, with audio support.
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_TIMEOUT_MS = int(os.environ.get("GEMINI_TIMEOUT_MS", "45000"))

GEMINI_MIME_TYPES = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".mpeg": "audio/mpeg",
    ".mpga": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".mp4": "audio/mp4",
    ".ogg": "audio/ogg",
    ".oga": "audio/ogg",
    ".flac": "audio/flac",
    ".webm": "audio/webm",
}


def gemini_api_key() -> str | None:
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


def openai_api_key() -> str | None:
    return os.environ.get("OPENAI_API_KEY")


def is_serverless() -> bool:
    return bool(os.environ.get("VERCEL") or os.environ.get("VERCEL_ENV") or os.environ.get("AWS_LAMBDA_FUNCTION_NAME"))


def writable_temp_dir() -> str:
    """Return a writable directory for temp files (required on Vercel/Lambda)."""
    if os.name == "nt":
        return os.environ.get("TEMP") or os.environ.get("TMP") or tempfile.gettempdir()

    for candidate in ("/tmp", os.environ.get("TMPDIR"), tempfile.gettempdir()):
        if candidate and os.path.isdir(candidate) and os.access(candidate, os.W_OK):
            return candidate

    return "/tmp"


def configure_serverless_env() -> None:
    """Point cache/temp env vars at writable paths before model or file I/O."""
    if not is_serverless():
        return

    tmp = writable_temp_dir()
    os.environ.setdefault("TMPDIR", tmp)
    os.environ.setdefault("TEMP", tmp)
    os.environ.setdefault("TMP", tmp)
    os.environ.setdefault("HF_HOME", os.path.join(tmp, "hf-home"))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", os.path.join(tmp, "hf-cache"))
    os.environ.setdefault("XDG_CACHE_HOME", os.path.join(tmp, "xdg-cache"))


configure_serverless_env()


@dataclass
class TranscriptionResult:
    text: str
    language: str | None
    duration_seconds: float
    segments: list[dict]
    backend: str


def resolve_backend() -> BackendName:
    forced = os.environ.get("TRANSCRIBE_BACKEND")
    if forced in {"google", "openai", "local"}:
        return forced  # type: ignore[return-value]
    if gemini_api_key():
        return "google"
    if openai_api_key():
        return "openai"
    if is_serverless():
        return "google"
    return "local"


class SpeechToTextAgent:
    """Speech-to-text agent with pluggable local Whisper or OpenAI API backends."""

    def __init__(
        self,
        model_size: str = "base",
        device: str = "auto",
        compute_type: str = "default",
        backend: BackendName | None = None,
    ):
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.backend: BackendName = backend or resolve_backend()
        self._local_model = None

    @property
    def backend_label(self) -> str:
        if self.backend == "openai":
            return "openai-whisper-1"
        if self.backend == "google":
            return f"google-{GEMINI_MODEL}"
        return f"faster-whisper-{self.model_size}"

    def _require_openai_key(self) -> str:
        api_key = openai_api_key()
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is required for the OpenAI backend. "
                "Add it in your environment or Vercel project settings, then redeploy."
            )
        return api_key

    def _can_fallback_to_openai(self) -> bool:
        return self.backend == "google" and bool(openai_api_key())

    def _require_google_key(self) -> str:
        api_key = gemini_api_key()
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY (or GOOGLE_API_KEY) is required for the Google backend. "
                "Get a key from Google AI Studio (aistudio.google.com/apikey), "
                "then set it in your environment or Vercel project settings and redeploy."
            )
        return api_key

    @property
    def local_model(self):
        if self._local_model is None:
            from faster_whisper import WhisperModel

            download_root = os.path.join(writable_temp_dir(), "whisper-models")
            os.makedirs(download_root, exist_ok=True)
            self._local_model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
                download_root=download_root,
            )
        return self._local_model

    def transcribe_file(
        self,
        path: str | Path,
        *,
        language: str | None = None,
        task: str = "transcribe",
    ) -> TranscriptionResult:
        path = Path(path)
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported audio format '{path.suffix}'. "
                f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            )
        return self._transcribe_path(str(path), language=language, task=task)

    def transcribe_bytes(
        self,
        data: bytes,
        *,
        filename: str = "audio.webm",
        language: str | None = None,
        task: str = "transcribe",
    ) -> TranscriptionResult:
        suffix = Path(filename).suffix or ".webm"
        tmp_dir = writable_temp_dir()
        os.makedirs(tmp_dir, exist_ok=True)

        with tempfile.NamedTemporaryFile(suffix=suffix, dir=tmp_dir, delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name

        try:
            return self._transcribe_path(tmp_path, language=language, task=task)
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def transcribe_stream(
        self,
        stream: BinaryIO,
        *,
        filename: str = "audio.webm",
        language: str | None = None,
        task: str = "transcribe",
    ) -> TranscriptionResult:
        return self.transcribe_bytes(stream.read(), filename=filename, language=language, task=task)

    def _transcribe_path(
        self,
        audio_path: str,
        *,
        language: str | None,
        task: str,
    ) -> TranscriptionResult:
        if self.backend == "google":
            return self._transcribe_google_with_fallback(audio_path, language=language, task=task)
        if self.backend == "openai":
            return self._transcribe_openai(audio_path, language=language, task=task)
        return self._transcribe_local(audio_path, language=language, task=task)

    def _transcribe_google_with_fallback(
        self,
        audio_path: str,
        *,
        language: str | None,
        task: str,
    ) -> TranscriptionResult:
        google_error: Exception | None = None
        try:
            result = self._transcribe_google(audio_path, language=language, task=task)
            if result.text:
                return result
            google_error = RuntimeError("Gemini returned an empty transcript")
        except Exception as exc:
            google_error = exc

        if not self._can_fallback_to_openai():
            raise google_error

        logger.warning("Gemini transcription failed (%s); falling back to OpenAI Whisper", google_error)
        try:
            return self._transcribe_openai(audio_path, language=language, task=task)
        except Exception as openai_exc:
            raise RuntimeError(
                f"Gemini transcription failed ({google_error}). "
                f"OpenAI fallback also failed ({openai_exc})."
            ) from openai_exc

    def _transcribe_google(
        self,
        audio_path: str,
        *,
        language: str | None,
        task: str,
    ) -> TranscriptionResult:
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=self._require_google_key(),
            http_options=types.HttpOptions(timeout=GEMINI_TIMEOUT_MS),
        )

        with open(audio_path, "rb") as audio_file:
            audio_bytes = audio_file.read()

        mime_type = GEMINI_MIME_TYPES.get(Path(audio_path).suffix.lower(), "audio/mpeg")

        if task == "translate":
            prompt = (
                "Translate the spoken audio to English and output only the "
                "translation, with no commentary, labels, or timestamps."
            )
        else:
            language_hint = f" The spoken language is {language}." if language else ""
            prompt = (
                "Transcribe the spoken audio verbatim. Output only the transcript "
                "text, with no commentary, labels, or timestamps." + language_hint
            )

        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[prompt, types.Part.from_bytes(data=audio_bytes, mime_type=mime_type)],
        )

        text = (getattr(response, "text", "") or "").strip()

        try:
            duration = self.get_audio_duration(audio_path)
        except Exception:
            duration = 0.0

        return TranscriptionResult(
            text=text,
            language=language,
            duration_seconds=round(duration, 2),
            segments=[],
            backend=f"google-{GEMINI_MODEL}",
        )

    def _transcribe_openai(
        self,
        audio_path: str,
        *,
        language: str | None,
        task: str,
    ) -> TranscriptionResult:
        from openai import OpenAI

        client = OpenAI(api_key=self._require_openai_key(), timeout=60.0)

        with open(audio_path, "rb") as audio_file:
            if task == "translate":
                response = client.audio.translations.create(model="whisper-1", file=audio_file)
                detected_language = None
            else:
                kwargs: dict = {"model": "whisper-1", "file": audio_file, "response_format": "verbose_json"}
                if language:
                    kwargs["language"] = language
                response = client.audio.transcriptions.create(**kwargs)
                detected_language = getattr(response, "language", language)

        segments: list[dict] = []
        raw_segments = getattr(response, "segments", None)
        if raw_segments:
            for segment in raw_segments:
                segments.append(
                    {
                        "start": round(float(segment.get("start", 0)), 2),
                        "end": round(float(segment.get("end", 0)), 2),
                        "text": str(segment.get("text", "")).strip(),
                    }
                )

        duration = float(getattr(response, "duration", 0) or 0)
        text = str(getattr(response, "text", response)).strip()

        return TranscriptionResult(
            text=text,
            language=detected_language,
            duration_seconds=round(duration, 2),
            segments=segments,
            backend="openai-whisper-1",
        )

    def _transcribe_local(
        self,
        audio_path: str,
        *,
        language: str | None,
        task: str,
    ) -> TranscriptionResult:
        segments_iter, info = self.local_model.transcribe(
            audio_path,
            language=language,
            task=task,
            vad_filter=True,
            beam_size=5,
        )

        segments: list[dict] = []
        text_parts: list[str] = []
        for segment in segments_iter:
            segments.append(
                {
                    "start": round(segment.start, 2),
                    "end": round(segment.end, 2),
                    "text": segment.text.strip(),
                }
            )
            if segment.text.strip():
                text_parts.append(segment.text.strip())

        return TranscriptionResult(
            text=" ".join(text_parts).strip(),
            language=info.language,
            duration_seconds=round(info.duration, 2),
            segments=segments,
            backend=f"faster-whisper-{self.model_size}",
        )

    @staticmethod
    def get_audio_duration(path: str | Path) -> float:
        import numpy as np
        import soundfile as sf

        data, sample_rate = sf.read(str(path), always_2d=False)
        if isinstance(data, np.ndarray):
            return len(data) / sample_rate
        return 0.0
