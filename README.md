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
git clone https://github.com/YOUR_USERNAME/speech-to-text-agent.git
cd speech-to-text-agent
python -m pip install -r requirements.txt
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
