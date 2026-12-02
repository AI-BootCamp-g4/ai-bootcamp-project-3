"""Local API for a live demo of product comparison and manager analytics.

Run from the repository root:

    python -m digikala_assistant.comparison_analytics.demo_server

then open http://127.0.0.1:8765. Needs the cleaned data in data/clean
(python -m digikala_assistant.comparison_analytics.data_prep) and Yalda.
The page itself is reports/live_demo.html (built outside this repository).

Only 127.0.0.1 is served. The LLM key comes from .env as everywhere else.
"""

from __future__ import annotations

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

from . import llm_client
from .config import CLEAN_DIR, ROOT

PORT = int(os.environ.get("DEMO_PORT", "8765"))
DASHBOARD = ROOT / "reports" / "live_demo.html"
OWNERS = {"compare": "Mahdi Tarrah", "manager": "Mahdi Tarrah"}

_lock = threading.Lock()   # one request at a time: shared caches and call log
_state = {"parts": {}, "loading": True, "error": None, "gateway": None, "gateway_note": ""}
_last_check = [0.0]


def _check_gateway() -> None:
    """The LLM gateway only answers Iranian IPs; show a VPN problem up front."""
    import openai

    _last_check[0] = time.time()
    try:
        llm_client.client().with_options(timeout=6, max_retries=0).models.list()
        _state.update(gateway=True, gateway_note="")
    except (openai.APIConnectionError, openai.APITimeoutError):
        _state.update(gateway=False, gateway_note="LLM gateway unreachable: check the internet (Iranian IP needed) or the gateway is down")
    except openai.APIStatusError:  # reachable; the endpoint itself may not exist
        _state.update(gateway=True, gateway_note="")
    except Exception as exc:       # e.g. missing API key
        _state.update(gateway=False, gateway_note=str(exc))


def _warm_up() -> None:
    _check_gateway()
    parts = {k: None for k in OWNERS}
    try:
        if (CLEAN_DIR / "comments.parquet").exists():
            from . import compare, stats
            stats.comments(); stats.products()
            retriever = "Yalda" if compare.default_retriever() else "keywords"
            parts["compare"] = f"{retriever} evidence"
            parts["manager"] = "all reviews, pandas"
    except Exception as exc:  # shown in the dashboard instead of failing silently
        _state["error"] = f"{type(exc).__name__}: {exc}"
    _state.update(parts=parts, loading=False)


def _json_default(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, (set, tuple, np.ndarray)):
        return list(obj)
    return str(obj)


def _usage(start: float) -> dict:
    calls = list(llm_client.CALLS)
    return {"latency_s": round(time.perf_counter() - start, 2),
            "tokens": sum((c.get("prompt_tokens") or 0) + (c.get("completion_tokens") or 0)
                          for c in calls),
            "llm_calls": len(calls), "cached_calls": sum(bool(c.get("cached")) for c in calls)}


def run_manager(question: str) -> dict:
    from . import manager

    llm_client.CALLS.clear()
    start = time.perf_counter()
    out = manager.ask(question)
    return {"routing": out["routing"], "answer": out["answer"], "results": out["results"],
            "checks": out["checks"], "usage": _usage(start)}


def run_compare(ids: list[int], question: str) -> dict:
    from . import compare

    llm_client.CALLS.clear()
    start = time.perf_counter()
    out = compare.compare(ids, question)
    titles = {f["product_id"]: f.get("title") for f in out["facts"]}
    c = out["checks"]["citations"]
    return {"answer": out["answer"], "checks": out["checks"],
            "citations": {"cited": c["citations"], "valid": c["citations"] - len(c["invalid"])},
            "evidence": [dict(e, title=titles.get(e["product_id"])) for e in out["evidence"]],
            "usage": _usage(start)}


def search_products(text: str) -> list[dict]:
    from . import stats

    hits = stats.find_products(text, limit=12)
    return [{"id": int(pid), "title": r["title_fa"], "n_comments": int(r["n_comments"])}
            for pid, r in hits.iterrows()]


GET_ROUTES = {"/api/search": ("compare", search_products)}
POST_ROUTES = {
    "/api/ask": ("manager", lambda b: run_manager(str(b.get("question", "")).strip())),
    "/api/compare": ("compare", lambda b: run_compare([int(i) for i in b.get("ids", [])][:3],
                                                       str(b.get("question", "")))),
}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, kind: str = "application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, data) -> None:
        self._send(code, json.dumps(data, ensure_ascii=False, default=_json_default).encode("utf-8"))

    def _part_ready(self, part: str) -> bool:
        if _state["parts"].get(part):
            return True
        self._json(503, {"error": "still loading" if _state["loading"] else "not set up on this computer"})
        return False

    def do_OPTIONS(self):  # CORS preflight when the dashboard is opened as a file
        self._send(204, b"")

    def do_GET(self):
        url = urlparse(self.path)
        if url.path in ("/", "/index.html"):
            if DASHBOARD.exists():
                return self._send(200, DASHBOARD.read_bytes(), "text/html; charset=utf-8")
            return self._json(404, {"error": f"dashboard not found: {DASHBOARD}"})
        if url.path == "/api/status":
            if _state["gateway"] is False and time.time() - _last_check[0] > 5:
                threading.Thread(target=_check_gateway, daemon=True).start()
            return self._json(200, dict(_state, owners=OWNERS))
        if url.path in GET_ROUTES:
            part, fn = GET_ROUTES[url.path]
            if self._part_ready(part):
                q = parse_qs(url.query).get("q", [""])[0].strip()
                self._json(200, fn(q) if q else [])
            return
        self._json(404, {"error": "not found"})

    def do_POST(self):
        if self.path not in POST_ROUTES:
            return self._json(404, {"error": "not found"})
        part, fn = POST_ROUTES[self.path]
        if not self._part_ready(part):
            return
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            with _lock:
                self._json(200, fn(body))
        except Exception as exc:
            self._json(500, {"error": f"{type(exc).__name__}: {exc}"})

    def log_message(self, fmt, *args):  # quiet console; errors only
        if len(args) > 1 and str(args[1])[:1] == "5":
            super().log_message(fmt, *args)


def main() -> None:
    llm_client.enable_cache(True)
    threading.Thread(target=_warm_up, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Live demo: http://127.0.0.1:{PORT}  (loading data in the background)")
    print("Keep this window open during the presentation. Ctrl+C stops it.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
