"""Browser chat window for the routing demo.  python scripts/chat_ui.py  ->  http://127.0.0.1:8000

Needs the router bundle (python scripts/train_router.py). The page lets you choose Ollama or the mock model.
"""
import argparse
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from router.bundle import load_bundle
from router.chat_ui import App, make_server
from router.config import Config
from router.features import RegexNLP
from router.serve import get_nlp, load_corpus

ap = argparse.ArgumentParser()
ap.add_argument("--bundle", default=str(ROOT / "models" / "demo_bundle.pkl"))
ap.add_argument("--corpus", default=str(ROOT / "data" / "demo_corpus"))
ap.add_argument("--model", default=Config().model)
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--no-browser", action="store_true")
a = ap.parse_args()

bundle = load_bundle(a.bundle) if Path(a.bundle).exists() else None
nlp = get_nlp(bundle.nlp_kind) if bundle else RegexNLP()
app = App(bundle, load_corpus(a.corpus), nlp, Config(model=a.model), ROOT / "results" / "serve_log.jsonl")
srv = make_server(app, "127.0.0.1", a.port)
url = f"http://127.0.0.1:{a.port}"
print(f"Chat window running at {url}  (Ctrl+C to stop)")
if bundle is None:
    print("NOTE: no router bundle found; queries default to P1. Run: python scripts/train_router.py")
if not a.no_browser:
    webbrowser.open(url)
try:
    srv.serve_forever()
except KeyboardInterrupt:
    print("stopped")
