import json, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
import pytest
from ampdesign.llm import OpenAICompatClient, extract_json, strip_thinking


def test_extract_json_variants():
    assert extract_json('<think>hmm [1]</think>```json\n[{"id": 0}]\n```') == [{"id": 0}]
    assert extract_json('Sure! {"a": 1} done') == {"a": 1}
    with pytest.raises(ValueError):
        extract_json("no json here")
    assert strip_thinking("<think>x</think>\nhello") == "hello"


class H(BaseHTTPRequestHandler):
    replies = []
    seen = []
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        H.seen.append((self.path, self.headers.get("Authorization"), body))
        text = H.replies.pop(0)
        out = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                          "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
                          "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)
    def log_message(self, *a): pass


def test_client_against_mock_server(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost"); monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    srv = HTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    H.replies[:] = ["<think>plan</think>not json", '[{"id": 0, "EFF": 4}]']; H.seen.clear()
    c = OpenAICompatClient("q", f"http://127.0.0.1:{srv.server_address[1]}/v1", "qwen3.5:9b", api_key="ollama")
    assert c.chat_json("sys", "user") == [{"id": 0, "EFF": 4}]          # first reply has no JSON -> retried
    path, auth, body = H.seen[0]
    assert path == "/v1/chat/completions" and auth == "Bearer ollama" and body["model"] == "qwen3.5:9b"
    assert body["messages"][0]["role"] == "system" and c.calls == 2
    assert "reasoning_effort" not in body                                # only sent when asked for
    srv.shutdown()


def test_reasoning_effort_is_sent_only_when_set(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost"); monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    srv = HTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    H.replies[:] = ["ok"]; H.seen.clear()
    c = OpenAICompatClient("q", f"http://127.0.0.1:{srv.server_address[1]}/v1", "qwen3.5:9b", api_key="ollama", reasoning_effort="none")
    assert c.chat("sys", "user") == "ok" and H.seen[0][2]["reasoning_effort"] == "none"
    srv.shutdown()
