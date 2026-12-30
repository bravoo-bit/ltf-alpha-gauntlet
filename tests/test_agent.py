"""Drives the real SDK tool loop against a local fake of the Messages API. No key, no network."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from gauntlet import agent, research

pytest.importorskip("anthropic")


def message(content, stop):
    return {"id": "msg_1", "type": "message", "role": "assistant", "model": agent.MODEL, "content": content,
            "stop_reason": stop, "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}}


def call(i, expr):
    return {"type": "tool_use", "id": f"toolu_{i}", "name": "evaluate_signal",
            "input": {"expr": expr, "rebalance": 16, "rationale": "because"}}


def test_agent_loop(tmp_path, panel, monkeypatch, capsys):
    seen = []
    replies = [message([call(1, "delay(close, -1)"), call(2, "ret")], "tool_use"),
               message([call(3, "-ret")], "tool_use"),
               message([{"type": "text", "text": "Nothing passed."}], "end_turn")]

    class Fake(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
            body = json.dumps(replies[len(seen) - 1]).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    desk = research.Desk(research.Ledger(tmp_path / "ledger.jsonl"), panel)
    monkeypatch.setattr(agent, "Desk", lambda: desk)
    try:
        agent.run(max_trials=1)
    finally:
        server.shutdown()

    # The runner may resend the history or only the new messages, so collect by call id.
    results = {b["tool_use_id"]: json.dumps(b["content"]) for request in seen for m in request["messages"]
               if isinstance(m["content"], list) for b in m["content"] if b["type"] == "tool_result"}
    text = [results[f"toolu_{i}"] for i in (1, 2, 3)]
    assert "Rejected, not counted" in text[0]
    assert "sharpe_net" in text[1]
    assert "budget used up" in text[2]
    assert len(desk.ledger.trials) == 1
    assert [t["name"] for t in seen[0]["tools"]] == ["evaluate_signal"]  # no route to the holdout
    assert "Nothing passed." in capsys.readouterr().out
