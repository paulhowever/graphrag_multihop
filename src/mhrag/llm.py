import hashlib
import json
import os
import threading
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path

from mhrag.config import ROOT, load_env
from mhrag.tokens import count_tokens


class LLMNotConfigured(RuntimeError):
    pass


@dataclass(frozen=True)
class Completion:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str | None = None


@dataclass(frozen=True)
class Reply:
    text: str
    prompt_tokens: int
    completion_tokens: int
    cached: bool
    finish_reason: str | None = None

    @property
    def tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class StageUsage:
    calls: int = 0
    cached_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    api_prompt_tokens: int = 0
    api_completion_tokens: int = 0


class OpenAITransport:
    def __init__(self, base_url: str, api_key: str):
        self._base_url = base_url
        self._api_key = api_key

    @cached_property
    def _client(self):
        from openai import OpenAI

        return OpenAI(base_url=self._base_url or None, api_key=self._api_key, max_retries=5)

    def __call__(self, model: str, messages: list[dict], **params) -> Completion:
        if not self._api_key or not model:
            raise LLMNotConfigured("Задайте LLM_API_KEY и LLM_MODEL в окружении или в .env")
        response = self._client.chat.completions.create(model=model, messages=messages, **params)
        choice, usage = response.choices[0], response.usage
        return Completion(
            text=choice.message.content or "",
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            finish_reason=choice.finish_reason,
        )


class LLMClient:
    def __init__(self, model: str, cache_dir: Path, transport: Callable[..., Completion]):
        self.model = model
        self.cache_dir = Path(cache_dir)
        self.usage: dict[str, StageUsage] = defaultdict(StageUsage)
        self._transport = transport
        self._lock = threading.Lock()

    @classmethod
    def from_env(
        cls, cache_dir: Path, start: Path = ROOT, transport: Callable[..., Completion] | None = None
    ) -> "LLMClient":
        env = load_env(start)
        transport = transport or OpenAITransport(env["LLM_BASE_URL"], env["LLM_API_KEY"])
        return cls(env["LLM_MODEL"], cache_dir, transport)

    def chat(self, messages: list[dict], stage: str, **params) -> Reply:
        params = {"temperature": 0, **params}
        request = {"model": self.model, "messages": messages, "params": params}
        payload = json.dumps(request, sort_keys=True, ensure_ascii=False)
        key = hashlib.sha256(payload.encode()).hexdigest()
        path = self.cache_dir / key[:2] / f"{key}.json"
        completion = self._read(path)
        cached = completion is not None
        if completion is None:
            sent = {name: value for name, value in params.items() if value is not None}
            completion = self._transport(self.model, messages, **sent)
            if completion.text:
                self._write(path, {"request": request, "completion": asdict(completion)})
        reply = Reply(
            text=completion.text,
            prompt_tokens=sum(count_tokens(message["content"]) for message in messages),
            completion_tokens=count_tokens(completion.text),
            cached=cached,
            finish_reason=completion.finish_reason,
        )
        self._record(stage, reply, completion)
        return reply

    def _record(self, stage: str, reply: Reply, completion: Completion) -> None:
        with self._lock:
            usage = self.usage[stage]
            usage.calls += 1
            usage.cached_calls += reply.cached
            usage.prompt_tokens += reply.prompt_tokens
            usage.completion_tokens += reply.completion_tokens
            if not reply.cached:
                usage.api_prompt_tokens += completion.prompt_tokens
                usage.api_completion_tokens += completion.completion_tokens

    def _read(self, path: Path) -> Completion | None:
        try:
            return Completion(**json.loads(path.read_text(encoding="utf-8"))["completion"])
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    def _write(self, path: Path, record: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f".{os.getpid()}-{threading.get_ident()}.tmp")
        temporary.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        temporary.replace(path)
