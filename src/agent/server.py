"""Stdlib HTTP server (no dependencies) with per-customer authentication.

Auth: every request needs `Authorization: Bearer <token>`. Tokens map to exactly
one customer id (env AGENT_TOKENS="tokA=CUST-2000,tokB=CUST-2001" — a real
deployment would validate a session/JWT from the bank's IdP instead). The
customer id is taken from the token, never trusted from the request body, so
one customer cannot query another's account. Without AGENT_TOKENS the server
refuses to start unless explicitly run with --insecure-demo.

The HTTP response is a customer-safe view: answer, behaviour, cited claims,
service-request references, trace id. Retrieval scores, tool-call internals,
errors and usage stay in the server-side trace.

Streaming: /chat/stream sends status events as work happens, then the final
validated answer in one event. Answer tokens are deliberately not streamed
before citation validation — an unvalidated figure on screen is already a
mis-sold product, even if retracted a second later.
"""
from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .agent import Agent

MAX_BODY = 8 * 1024
MAX_QUESTION = 1000


def parse_tokens(raw: str) -> dict[str, str]:
    out = {}
    for pair in filter(None, (p.strip() for p in raw.split(","))):
        token, _, customer = pair.partition("=")
        if token and customer:
            out[token.strip()] = customer.strip()
    return out


def public_view(resp) -> dict:
    return {
        "trace_id": resp.trace_id, "behaviour": resp.behaviour, "answer": resp.answer,
        "claims": [{"text": c.text, "citations": [
            {k: v for k, v in (("source", ci.source), ("section", ci.section),
                               ("quote", ci.quote), ("field", ci.field)) if v}
            for ci in c.citations]} for c in resp.claims],
        "service_requests": [{"request_id": s["request_id"], "queue": s["queue"],
                              "sla_hours": s["sla_hours"]} for s in resp.service_requests],
    }


def make_server(agent: Agent, tokens: dict[str, str], port: int = 8000, host: str = "127.0.0.1"):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, body, ctype="application/json"):
            data = body.encode() if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _auth(self):
            header = self.headers.get("Authorization", "")
            if header.startswith("Bearer "):
                return tokens.get(header[7:].strip())
            return None

        def _question_ok(self, question):
            return isinstance(question, str) and 0 < len(question.strip()) <= MAX_QUESTION

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/health":
                return self._send(200, json.dumps({"ok": True, "corpus_version": agent.corpus.version}))
            if url.path == "/chat/stream":
                customer = self._auth()
                if not customer:
                    return self._send(401, json.dumps({"error": "unauthorised"}))
                question = parse_qs(url.query).get("q", [""])[0]
                if not self._question_ok(question):
                    return self._send(400, json.dumps({"error": "bad question"}))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for stage in ("retrieving policy", "checking account"):
                    self.wfile.write(f"event: status\ndata: {json.dumps({'stage': stage})}\n\n".encode())
                    self.wfile.flush()
                resp = agent.handle(customer, question)
                self.wfile.write(f"event: final\ndata: {json.dumps(public_view(resp))}\n\n".encode())
                return
            return self._send(404, json.dumps({"error": "not found"}))

        def do_POST(self):
            if urlparse(self.path).path != "/chat":
                return self._send(404, json.dumps({"error": "not found"}))
            customer = self._auth()
            if not customer:
                return self._send(401, json.dumps({"error": "unauthorised"}))
            length = int(self.headers.get("Content-Length", 0) or 0)
            if length > MAX_BODY:
                return self._send(413, json.dumps({"error": "body too large"}))
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
                question = payload["question"]
            except (KeyError, json.JSONDecodeError, TypeError) as exc:
                return self._send(400, json.dumps({"error": f"bad request: {exc}"}))
            if payload.get("customer_id") not in (None, customer):
                return self._send(403, json.dumps({"error": "customer_id does not match credentials"}))
            if not self._question_ok(question):
                return self._send(400, json.dumps({"error": "bad question"}))
            return self._send(200, json.dumps(public_view(agent.handle(customer, question))))

    return ThreadingHTTPServer((host, port), Handler)


def serve(port: int = 8000, insecure_demo: bool = False):
    tokens = parse_tokens(os.environ.get("AGENT_TOKENS", ""))
    if not tokens and not insecure_demo:
        raise SystemExit("refusing to start without AGENT_TOKENS (token=CUST-ID,...). "
                         "Use --insecure-demo only for local demos.")
    if not tokens:
        # Demo mode: a fixed well-known token per supplied customer. Never for production.
        tokens = {f"demo-{i}": f"CUST-{2000 + i}" for i in range(10)}
        print("INSECURE DEMO: tokens demo-0 .. demo-9 map to CUST-2000 .. CUST-2009")
    server = make_server(Agent(), tokens, port)
    print(f"listening on http://127.0.0.1:{port}  POST /chat  GET /chat/stream  GET /health")
    server.serve_forever()
