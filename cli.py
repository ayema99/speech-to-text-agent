#!/usr/bin/env python3
"""CLI for the speech-to-text agent."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from transcribe import SUPPORTED_EXTENSIONS, SpeechToTextAgent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert speech to text using local Whisper models.",
    )
    parser.add_argument("audio", type=Path, help="Path to an audio file")
    parser.add_argument(
        "--model",
        default="base",
        choices=["tiny", "base", "small", "medium", "large-v3"],
        help="Whisper model size (default: base)",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Source language code (e.g. en, es). Auto-detected if omitted.",
    )
    parser.add_argument(
        "--task",
        default="transcribe",
        choices=["transcribe", "translate"],
        help="transcribe = keep language; translate = output English",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output full JSON result instead of plain text",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Write transcription to a file",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if not args.audio.exists():
        print(f"Error: file not found: {args.audio}", file=sys.stderr)
        return 1

    if args.audio.suffix.lower() not in SUPPORTED_EXTENSIONS:
        print(
            f"Error: unsupported format '{args.audio.suffix}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
            file=sys.stderr,
        )
        return 1

    print(f"Loading model '{args.model}'...", file=sys.stderr)
    agent = SpeechToTextAgent(model_size=args.model)

    print(f"Transcribing {args.audio}...", file=sys.stderr)
    result = agent.transcribe_file(args.audio, language=args.language, task=args.task)

    if args.json:
        payload = {
            "text": result.text,
            "language": result.language,
            "duration_seconds": result.duration_seconds,
            "segments": result.segments,
        }
        output = json.dumps(payload, indent=2, ensure_ascii=False)
    else:
        output = result.text

    if args.output:
        args.output.write_text(output, encoding="utf-8")
        print(f"Saved to {args.output}", file=sys.stderr)
    else:
        print(output)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
