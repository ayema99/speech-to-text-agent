"""Speech-to-text transcription with local Whisper or OpenAI API backends."""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Literal

SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm", ".mp4", ".mpeg", ".mpga", ".oga"}

BackendName = Literal["local", "openai"]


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
    if os.environ.get("TRANSCRIBE_BACKEND") == "openai":
        return "openai"
    if os.environ.get("TRANSCRIBE_BACKEND") == "local":
        return "local"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    if is_serverless():
        return "openai"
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
        return f"faster-whisper-{self.model_size}"

    def _require_openai_key(self) -> str:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is required on Vercel/serverless. "
                #"Add it in Vercel → Project → Settings → Environment Variables, then redeploy."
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
        if self.backend == "openai":
            return self._transcribe_openai(audio_path, language=language, task=task)
        return self._transcribe_local(audio_path, language=language, task=task)

    def _transcribe_openai(
        self,
        audio_path: str,
        *,
        language: str | None,
        task: str,
    ) -> TranscriptionResult:
        from openai import OpenAI

        client = OpenAI(api_key=self._require_openai_key())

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
            backend=self.backend_label,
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
            backend=self.backend_label,
        )

    @staticmethod
    def get_audio_duration(path: str | Path) -> float:
        import numpy as np
        import soundfile as sf

        data, sample_rate = sf.read(str(path), always_2d=False)
        if isinstance(data, np.ndarray):
            return len(data) / sample_rate
        return 0.0
