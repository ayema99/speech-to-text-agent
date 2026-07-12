"""Speech-to-text transcription using faster-whisper."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel

SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm", ".mp4", ".mpeg", ".mpga", ".oga"}


@dataclass
class TranscriptionResult:
    text: str
    language: str | None
    duration_seconds: float
    segments: list[dict]


class SpeechToTextAgent:
    """Local speech-to-text agent backed by OpenAI Whisper (via faster-whisper)."""

    def __init__(self, model_size: str = "base", device: str = "auto", compute_type: str = "default"):
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self._model: WhisperModel | None = None

    @property
    def model(self) -> WhisperModel:
        if self._model is None:
            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
            )
        return self._model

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
        return self._transcribe(str(path), language=language, task=task)

    def transcribe_bytes(
        self,
        data: bytes,
        *,
        filename: str = "audio.webm",
        language: str | None = None,
        task: str = "transcribe",
    ) -> TranscriptionResult:
        suffix = Path(filename).suffix or ".webm"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        try:
            return self._transcribe(tmp_path, language=language, task=task)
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

    def _transcribe(
        self,
        audio_path: str,
        *,
        language: str | None,
        task: str,
    ) -> TranscriptionResult:
        segments_iter, info = self.model.transcribe(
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
        )

    @staticmethod
    def get_audio_duration(path: str | Path) -> float:
        data, sample_rate = sf.read(str(path), always_2d=False)
        if isinstance(data, np.ndarray):
            return len(data) / sample_rate
        return 0.0
