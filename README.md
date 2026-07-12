# Speech-to-Text Agent

Convert speech to text locally using [OpenAI Whisper](https://github.com/openai/whisper) via [faster-whisper](https://github.com/SYSTRAN/faster-whisper). No cloud API key required.

## Features

- **Web UI** — record from your microphone or upload audio files
- **CLI** — transcribe files from the command line
- **Local processing** — runs entirely on your machine
- **Auto language detection** — or specify a language
- **Translation** — translate speech to English
- **Timestamped segments** — see when each phrase was spoken

## Requirements

- Python 3.10+
- ~2 GB disk space for the default `base` Whisper model (downloaded on first use)

## Quick start

```bash
git clone https://github.com/ayema99/speech-to-text-agent.git
cd speech-to-text-agent
python -m pip install -r requirements-local.txt
python run.py
```

Open **http://127.0.0.1:8765** in your browser.

## CLI usage

```bash
python cli.py path/to/audio.wav
python cli.py recording.mp3 --model small --language en
python cli.py interview.m4a --json -o transcript.txt
python cli.py foreign.mp3 --task translate
```

### Options

| Flag | Description |
|------|-------------|
| `--model` | `tiny`, `base` (default), `small`, `medium`, `large-v3` |
| `--language` | Source language code (e.g. `en`, `es`). Auto-detected if omitted. |
| `--task` | `transcribe` (default) or `translate` (to English) |
| `--json` | Output full JSON with segments |
| `-o`, `--output` | Write result to a file |

## Deploy on Vercel

**Vercel cannot run local Whisper** (read-only filesystem, size/time limits). Use the **OpenAI Whisper API** instead:

1. Push this repo to GitHub
2. Import the project in [Vercel](https://vercel.com)
3. Add environment variable: `OPENAI_API_KEY` = your [OpenAI API key](https://platform.openai.com/api-keys)
4. Redeploy

The app auto-detects Vercel and uses the OpenAI backend. Temp files are written to `/tmp`.

**Without an API key**, switch to **Browser live** mode in the UI (Chrome/Edge) for microphone transcription with no server.

| Environment variable | Purpose |
|---------------------|---------|
| `OPENAI_API_KEY` | Required on Vercel for server transcription |
| `WHISPER_MODEL` | Local backend only (`base`, `small`, etc.) |
| `TRANSCRIBE_BACKEND` | Force `openai` or `local` |

## Local vs Vercel dependencies

| File | Use case |
|------|----------|
| `requirements.txt` | Vercel / serverless (FastAPI + OpenAI API) |
| `requirements-local.txt` | Local dev with offline faster-whisper |

## Configuration

Set the Whisper model size via environment variable:

```bash
# Windows PowerShell
$env:WHISPER_MODEL = "small"
python run.py

# Linux / macOS
WHISPER_MODEL=small python run.py
```

## Supported formats

WAV, MP3, M4A, OGG, FLAC, WebM, MP4

## API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web UI |
| `/health` | GET | Health check |
| `/api/transcribe` | POST | Upload audio (`file`, optional `language`, `task`) |

## Project structure

```
speech-to-text-agent/
├── transcribe.py      # Core SpeechToTextAgent class
├── server.py          # FastAPI server
├── cli.py             # Command-line interface
├── run.py             # Start the web server
├── static/index.html  # Web UI
└── requirements.txt
```

## License

MIT
