#!/usr/bin/env python3
"""Start the speech-to-text web server."""

# Install local dependencies first:
#   python -m pip install -r requirements-local.txt
import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "server:app",
        host="127.0.0.1",
        port=8765,
        reload=False,
    )
