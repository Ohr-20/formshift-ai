"""Serve the exact Vercel handler locally for manual QA."""

from http.server import ThreadingHTTPServer
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vercel"))

from api.index import handler

if __name__ == "__main__":
    print("FormShift available at http://127.0.0.1:8000")
    ThreadingHTTPServer(("127.0.0.1", 8000), handler).serve_forever()

