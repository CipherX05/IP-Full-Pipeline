"""One small client for both LLMs, through OpenAI-compatible endpoints.

- Qwen, local: Ollama serves /v1 at http://localhost:11434/v1 (api key can be any string).
- Gemini: Google exposes an OpenAI-compatible endpoint at https://generativelanguage.googleapis.com/v1beta/openai/
  (key from the GEMINI_API_KEY environment variable).
Both endpoints were NOT reached from the build environment; the client is tested against a mock server only.
"""
from __future__ import annotations

import json
import os
import re

_THINK = re.compile(r"<think>.*?</think>", re.S)


def strip_thinking(text: str) -> str:
    """Qwen3-style models can prefix their answer with a <think>...</think> block."""
    return _THINK.sub("", text).strip()


def extract_json(text: str):
    """First JSON object or array in a model reply, tolerating code fences and chatter."""
    text = strip_thinking(text)
    text = re.sub(r"```(?:json)?", "", text)
    for opener, closer in (("[", "]"), ("{", "}")):
        i, j = text.find(opener), text.rfind(closer)
        if i != -1 and j > i:
            try:
                return json.loads(text[i:j + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError("no JSON found in model reply")


class OpenAICompatClient:
    def __init__(self, name: str, base_url: str, model: str, api_key_env: str | None = None,
                 api_key: str | None = None, temperature: float = 0.2, timeout: float = 600.0,
                 reasoning_effort: str | None = None):
        """reasoning_effort: sent as `reasoning_effort` when set. On Ollama's /v1, "none" switches Qwen's thinking off (measured
        on qwen3.5:9b: 7 s instead of 65-80 s for 3 candidates; the scores also differ). Left unset, the model decides."""
        from openai import OpenAI

        key = api_key or (os.environ.get(api_key_env) if api_key_env else None) or "none"
        self.name, self.model, self.temperature, self.reasoning_effort = name, model, temperature, reasoning_effort
        self.client = OpenAI(base_url=base_url, api_key=key, timeout=timeout)
        self.calls = 0

    def chat(self, system: str, user: str) -> str:
        self.calls += 1
        extra = {"reasoning_effort": self.reasoning_effort} if self.reasoning_effort else {}
        r = self.client.chat.completions.create(
            model=self.model, temperature=self.temperature,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}], **extra)
        return strip_thinking(r.choices[0].message.content or "")

    def chat_json(self, system: str, user: str, retries: int = 2):
        last = ValueError("no attempt was made")
        for _ in range(max(0, retries) + 1):
            try:
                return extract_json(self.chat(system, user))
            except ValueError as e:
                last = e
        raise last


def from_config(cfg: dict) -> OpenAICompatClient:
    return OpenAICompatClient(**cfg)
