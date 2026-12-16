import hashlib
import json
import os
import random
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from functools import cached_property
from pathlib import Path

from mhrag.config import ROOT, load_env
from mhrag.tokens import count_tokens

MAX_IN_FLIGHT = 2
PATIENCE = 120.0
FIRST_PAUSE = 2.0
MAX_PAUSE = 60.0
COOLDOWN = 1.5
SOLO_PERIOD = 300.0
REQUEST_TIMEOUT = 300.0
TEMPORARY_STATUSES = {408, 409, 429}


class LLMNotConfigured(RuntimeError):
    pass


class TemporaryFailure(RuntimeError):
    def __init__(self, message: str, retry_after: float = 0.0):
        super().__init__(message)
        self.retry_after = retry_after


@dataclass(frozen=True)
class Completion:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str | None = None
    seconds: float = 0.0


@dataclass(frozen=True)
class Reply:
    text: str
    prompt_tokens: int
    completion_tokens: int
    cached: bool
    finish_reason: str | None = None
    seconds: float = 0.0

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
    retries: int = 0
    seconds: float = 0.0


def parse_retry_after(value: str | None) -> float:
    try:
        return max(0.0, float(value or 0))
    except ValueError:
        return 0.0


class OpenAITransport:
    def __init__(self, base_url: str, api_key: str, http_client=None):
        self._base_url = base_url
        self._api_key = api_key
        self._http_client = http_client

    @cached_property
    def _client(self):
        from openai import OpenAI

        return OpenAI(
            base_url=self._base_url or None,
            api_key=self._api_key,
            max_retries=0,
            timeout=REQUEST_TIMEOUT,
            http_client=self._http_client,
        )

    def __call__(self, model: str, messages: list[dict], **params) -> Completion:
        if not self._api_key or not model:
            raise LLMNotConfigured("Задайте LLM_API_KEY и LLM_MODEL в окружении или в .env")
        from openai import APIConnectionError, APIStatusError

        try:
            response = self._client.chat.completions.create(model=model, messages=messages, **params)
        except APIConnectionError as error:
            raise TemporaryFailure(type(error).__name__) from error
        except APIStatusError as error:
            if error.status_code not in TEMPORARY_STATUSES and error.status_code < 500:
                raise
            pause = parse_retry_after(error.response.headers.get("retry-after"))
            raise TemporaryFailure(f"HTTP {error.status_code}", pause) from error
        choice, usage = response.choices[0], response.usage
        return Completion(
            text=choice.message.content or "",
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            finish_reason=choice.finish_reason,
        )


class LLMClient:
    def __init__(
        self,
        model: str,
        cache_dir: Path,
        transport: Callable[..., Completion],
        max_in_flight: int = MAX_IN_FLIGHT,
        patience: float = PATIENCE,
        sleep: Callable[[float], None] = time.sleep,
        cooldown: float = 0.0,
    ):
        self.model = model
        self.cache_dir = Path(cache_dir)
        self.usage: dict[str, StageUsage] = defaultdict(StageUsage)
        self._transport = transport
        self._lock = threading.Lock()
        self._slots = threading.Semaphore(max_in_flight)
        self.patience = patience
        self._sleep = sleep
        self._cooldown = cooldown
        self._resume_at = 0.0
        self._solo = threading.Lock()
        self._solo_until = 0.0

    @classmethod
    def from_env(
        cls, cache_dir: Path, start: Path = ROOT, transport: Callable[..., Completion] | None = None
    ) -> "LLMClient":
        env = load_env(start)
        transport = transport or OpenAITransport(env["LLM_BASE_URL"], env["LLM_API_KEY"])
        return cls(env["LLM_MODEL"], cache_dir, transport, cooldown=COOLDOWN)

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
            completion = self._send(stage, messages, sent)
            if completion.text:
                self._write(path, {"request": request, "completion": asdict(completion)})
        reply = Reply(
            text=completion.text,
            prompt_tokens=sum(count_tokens(message["content"]) for message in messages),
            completion_tokens=count_tokens(completion.text),
            cached=cached,
            finish_reason=completion.finish_reason,
            seconds=completion.seconds,
        )
        self._record(stage, reply, completion)
        return reply

    def _send(self, stage: str, messages: list[dict], params: dict) -> Completion:
        waited, pause = 0.0, FIRST_PAUSE
        while True:
            quiet = self._resume_at - time.monotonic()
            if quiet > 0:
                self._sleep(quiet)
            solo = self._solo if time.monotonic() < self._solo_until else nullcontext()
            try:
                with solo, self._slots:
                    started = time.perf_counter()
                    completion = self._transport(self.model, messages, **params)
                    seconds = time.perf_counter() - started
                    if self._cooldown:
                        self._sleep(self._cooldown)
                    return replace(completion, seconds=seconds)
            except TemporaryFailure as failure:
                if waited >= self.patience:
                    raise
                delay = max(pause, failure.retry_after) * random.uniform(1.0, 1.3)
                waited += delay
                pause = min(pause * 2, MAX_PAUSE)
                with self._lock:
                    self.usage[stage].retries += 1
                    self._resume_at = max(self._resume_at, time.monotonic() + delay)
                    self._solo_until = self._resume_at + SOLO_PERIOD

    def _record(self, stage: str, reply: Reply, completion: Completion) -> None:
        with self._lock:
            usage = self.usage[stage]
            usage.calls += 1
            usage.cached_calls += reply.cached
            usage.prompt_tokens += reply.prompt_tokens
            usage.completion_tokens += reply.completion_tokens
            usage.seconds += reply.seconds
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
