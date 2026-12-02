"""Local API for the live demo tab of the presentation dashboard.

Run from the repository root:

    python -m digikala_assistant.comparison_analytics.demo_server

then open http://127.0.0.1:8765 (the dashboard). The "Live Demo" tab sends
questions to this server, which runs the real manager analytics and product
comparison: numbers from pandas on the full data, Yalda evidence retrieval,
gpt-4o-mini through the bootcamp gateway, and the same grounding checks.

Only 127.0.0.1 is served. The LLM cache is on, so a question that was already
asked returns at once and costs no tokens (bonus: caching).
"""

from __future__ import annotations

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from . import compare, llm_client, manager, stats
from .config import ROOT

PORT = int(os.environ.get("DEMO_PORT", "8765"))
DASHBOARD = ROOT / "reports" / "presentation_dashboard.html"

_lock = threading.Lock()          # one analysis at a time (shared caches, call log)
_state = {"ready": False, "error": None, "retriever": None, "device": None,
          "gateway": None, "gateway_note": ""}
_last_check = [0.0]


def _check_gateway() -> None:
    """Can the LLM gateway be reached? (It only answers Iranian IPs, so a VPN
    breaks the demo; the dashboard shows this instead of failing later.)"""
    import openai

    _last_check[0] = time.time()
    try:
        llm_client.client().with_options(timeout=6, max_retries=0).models.list()
        _state.update(gateway=True, gateway_note="")
    except (openai.APIConnectionError, openai.APITimeoutError):
        _state.update(gateway=False, gateway_note="LLM gateway unreachable: turn off VPN (Iranian IP needed)")
    except openai.APIStatusError:  # reachable; the endpoint itself may not exist
        _state.update(gateway=True, gateway_note="")
    except Exception as exc:  # e.g. missing API key
        _state.update(gateway=False, gateway_note=str(exc))


def _warm_up() -> None:
    _check_gateway()
    try:
        stats.comments(); stats.products()
        retriever = compare.default_retriever()
        _state["retriever"] = "Yalda" if retriever else "keywords"
        if retriever:
            from .team import yalda
            _state["device"] = str(yalda.model().device)
        _state["ready"] = True
    except Exception as exc:  # shown in the dashboard instead of a silent failure
        _state["error"] = f"{type(exc).__name__}: {exc}"


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (set, tuple, np.ndarray)):
        return list(obj)
    return str(obj)


def _usage(start: float) -> dict:
    calls = list(llm_client.CALLS)
    return {"latency_s": round(time.perf_counter() - start, 2),
            "tokens": sum((c.get("prompt_tokens") or 0) + (c.get("completion_tokens") or 0)
                          for c in calls),
            "llm_calls": len(calls),
            "cached_calls": sum(bool(c.get("cached")) for c in calls)}


def run_manager(question: str) -> dict:
    with _lock:
        llm_client.CALLS.clear()
        start = time.perf_counter()
        out = manager.ask(question)
        return {"question": question, "routing": out["routing"], "answer": out["answer"],
                "results": out["results"], "checks": out["checks"], "usage": _usage(start)}


def run_compare(ids: list[int], question: str) -> dict:
    with _lock:
        llm_client.CALLS.clear()
        start = time.perf_counter()
        out = compare.compare(ids, question)
        titles = {f["product_id"]: f.get("title") for f in out["facts"]}
        evidence = [dict(e, title=titles.get(e["product_id"])) for e in out["evidence"]]
        return {"question": out["question"], "product_ids": out["product_ids"],
                "answer": out["answer"], "checks": out["checks"], "evidence": evidence,
                "retriever": _state["retriever"], "usage": _usage(start)}


def search(text: str) -> list[dict]:
    hits = stats.find_products(text, limit=12)
    return [{"id": int(pid), "title": r["title_fa"], "brand": r["Brand"],
             "n_comments": int(r["n_comments"])} for pid, r in hits.iterrows()]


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
            return self._json(200, _state)
        if url.path == "/api/search":
            if not _state["ready"]:
                return self._json(503, {"error": "loading data"})
            q = parse_qs(url.query).get("q", [""])[0].strip()
            return self._json(200, search(q) if q else [])
        self._json(404, {"error": "not found"})

    def do_POST(self):
        if not _state["ready"]:
            return self._json(503, {"error": _state["error"] or "loading data, try again in a few seconds"})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if self.path == "/api/ask":
                return self._json(200, run_manager(str(body.get("question", "")).strip()))
            if self.path == "/api/compare":
                ids = [int(i) for i in body.get("ids", [])][:3]
                if len(ids) < 2:
                    return self._json(400, {"error": "choose two or three products"})
                return self._json(200, run_compare(ids, str(body.get("question", ""))))
            self._json(404, {"error": "not found"})
        except Exception as exc:
            self._json(500, {"error": f"{type(exc).__name__}: {exc}"})

    def log_message(self, fmt, *args):  # keep the console quiet except for errors
        if args and str(args[1]).startswith(("4", "5")) and str(args[1]) != "404":
            super().log_message(fmt, *args)


def main() -> None:
    llm_client.enable_cache(True)
    threading.Thread(target=_warm_up, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Demo server: http://127.0.0.1:{PORT}  (loading data and Yalda in the background)")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
