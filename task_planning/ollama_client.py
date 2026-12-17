"""A local LLM through an Ollama server, with GeminiClient's generate()
interface, so task_planning.planner.ground() can use either. For experiments
that need many calls (evaluation/grounding/): no quota, repeatable at
temperature 0. Tools are not supported; ground() then tells the model to
answer from the JSON alone.

    OLLAMA_MODELS=<dir> ollama serve &      # once
    ollama pull qwen2.5:7b-instruct
"""
from __future__ import annotations

import json
import urllib.request


class OllamaClient:
    supports_tools = False          # generate() ignores tools: the planner must not offer any
    def __init__(self, model: str = "qwen2.5:7b-instruct", host: str = "http://127.0.0.1:11434",
                 timeout_s: float = 300.0):
        self.model, self.host, self.timeout_s = model, host.rstrip("/"), timeout_s

    @property
    def is_stub(self) -> bool:
        try:
            urllib.request.urlopen(f"{self.host}/api/version", timeout=5)
            return False
        except OSError:
            return True

    def generate(self, system_prompt: str, user_prompt: str, tools=None, temperature: float | None = None) -> str:
        body = {"model": self.model, "stream": False,
                "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
                "options": {"num_ctx": 16384, **({"temperature": temperature, "seed": 0} if temperature is not None
                                                 else {})}}
        req = urllib.request.Request(f"{self.host}/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            return json.loads(r.read())["message"]["content"]
