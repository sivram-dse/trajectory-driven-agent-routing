import json
import threading
import urllib.request

from test_serve import CORPUS, _bundle
from router.chat_ui import App, make_server
from router.config import Config
from router.features import RegexNLP
from router.serve import load_corpus


def _server():
    app = App(_bundle(), load_corpus(CORPUS), RegexNLP(), Config())
    srv = make_server(app, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def _ask(base, **req):
    r = urllib.request.Request(base + "/api/ask", data=json.dumps(req).encode(), method="POST")
    with urllib.request.urlopen(r, timeout=30) as resp:
        return [json.loads(l) for l in resp.read().decode().splitlines() if l.strip()]


def test_page_and_info():
    srv, base = _server()
    try:
        html = urllib.request.urlopen(base + "/").read().decode()
        assert "Workflow Router Demo" in html
        info = json.loads(urllib.request.urlopen(base + "/api/info").read())
        assert info["router"]["source"] == "synthetic" and len(info["corpus"]) == 10
    finally:
        srv.shutdown()


def test_ask_streams_decision_trace_result_one_workflow():
    srv, base = _server()
    try:
        ev = _ask(base, query="Who designed the Sydney Opera House?", llm="mock")
        kinds = [e["type"] for e in ev]
        assert kinds[0] == "decision" and kinds[-1] == "done" and "result" in kinds and "trace" in kinds
        assert "other" not in kinds
        d = ev[0]["decision"]
        res = [e for e in ev if e["type"] == "result"][0]["result"]
        assert res["workflow"] == d["choice"] and res["status"] == "ok"
    finally:
        srv.shutdown()


def test_compare_all_cold_start_and_bad_input():
    srv, base = _server()
    try:
        ev = _ask(base, query="Which is older, the Colosseum or the Taj Mahal?", llm="mock", compare_all=True, cold_start=True)
        assert sum(e["type"] == "other" for e in ev) == 2
        assert ev[0]["decision"]["made_by"].startswith("task-only")
        assert _ask(base, query="", llm="mock")[0]["type"] == "error"
        assert _ask(base, query="x" * 501, llm="mock")[0]["type"] == "error"
    finally:
        srv.shutdown()
