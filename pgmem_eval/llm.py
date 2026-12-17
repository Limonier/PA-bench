"""Two chat transports for pgmem_eval: builder (graph construction) and answerer.

Both hit OpenAI-compatible SII gateways over HTTPS with bearer auth. Credentials
are never read from files: they come from the process environment only.

  PGMEM_EVAL_BUILDER_KEY   / PGMEM_EVAL_ANSWERER_KEY
  SII_API_KEY              (fallback for both)
  PA_BENCH_ALT_KEY         (fallback for the answerer)
  PGMEM_EVAL_INSECURE_TLS=1  skip certificate verification (corporate proxy / broken CA bundle)

The builder runs with thinking disabled: PGMem makes thousands of small
extraction/judgement calls, where reasoning tokens cost time and buy nothing.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import ssl
import socket
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
class TransportError(RuntimeError):
    pass

class NetworkError(TransportError):
    pass


def _credential(role: str) -> str:
    for name in (f"PGMEM_EVAL_{role.upper()}_KEY", "SII_API_KEY", "SII_GATEWAY_TOKEN"):
        value = os.environ.get(name)
        if value:
            return value
    if role == "answerer" and os.environ.get("PA_BENCH_ALT_KEY"):
        return os.environ["PA_BENCH_ALT_KEY"]
    raise TransportError(
        f"no credential for {role}: set PGMEM_EVAL_{role.upper()}_KEY or SII_API_KEY"
    )


class ChatClient:
    """OpenAI-compatible chat completions with retries and a per-call ledger."""

    def __init__(self, role: str, ledger: Path | None = None, overrides: dict | None = None):
        spec = dict(CONFIG["models"][role])
        spec.update(overrides or {})
        self.role = role
        self.spec = spec
        self.model = spec["model"]
        self.endpoint = spec["endpoint"].rstrip("/")
        self.thinking = spec.get("thinking")
        self.effort = spec.get("reasoning_effort")
        self.temperature = spec.get("temperature", 0)
        self.max_tokens = spec.get("max_tokens")
        self.timeout = spec.get("timeout", 240)
        self.retries = spec.get("max_retries", 4)
        self.ledger = Path(ledger) if ledger else None
        self.calls = 0
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0}
        self._key = _credential(role)
        self._lock = threading.Lock()
        self._context = threading.local()

    # -- transport ---------------------------------------------------------
    def _post(self, body: dict, timeout: int) -> dict:
        import model_transport as net
        attempt=0
        while True:
            attempt+=1;net.permit();metrics=dict(role=self.role,attempt=attempt,updated=time.time())
            context=getattr(self, '_context', threading.local())
            graph=getattr(context, 'graph', 'healthcheck')
            metrics['graph']=graph
            progress=getattr(context, 'progress', None)
            stopped=threading.Event()
            def monitor():
                from runtime_io import write_json
                while not stopped.wait(15):
                    if progress:write_json(progress.with_name('request.json'),dict(metrics,updated=time.time(),status='waiting'))
            threading.Thread(target=monitor,daemon=True).start()
            try:
                response=net.request(self.endpoint,self._key,body,metrics)
                metrics['status']='complete';net.circuit(True)
                return dict(response,_transport=dict(metrics))
            except Exception as exc:
                metrics.update(status='failed',error_type=type(exc).__name__)
                if isinstance(exc,net.HTTPFailure):metrics['http_status']=exc.status
                net.circuit(False)
                if attempt==6:net.alert(f'{self.role} / {graph}',attempt,exc)
                delay=net.backoff(attempt,exc)
            finally:
                stopped.set()
                if self.ledger:
                    with self._lock:
                        self.ledger.parent.mkdir(parents=True,exist_ok=True)
                        with self.ledger.with_name(self.ledger.stem+'_transport.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(metrics)+'\n')
            if progress:
                from runtime_io import write_json
                write_json(progress.with_name('request.json'),dict(metrics,status='retry_wait',retry_seconds=delay,updated=time.time()))
            time.sleep(delay)

    def complete(self, messages: list, *, temperature=None, max_tokens=None) -> dict:
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        cap = self.max_tokens if max_tokens is None else max_tokens
        if cap:
            body["max_tokens"] = cap
        if self.thinking is False:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        if self.effort:
            body["reasoning_effort"] = self.effort

        started = time.monotonic()
        response = self._post(body, self.timeout)
        effective_effort = self.effort

        choice = (response.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        usage = response.get("usage") or {}
        result = {
            "content": message.get("content") or "",
            "reasoning": message.get("reasoning_content") or "",
            "finish_reason": choice.get("finish_reason"),
            "usage": {
                "prompt_tokens": usage.get("prompt_tokens") or 0,
                "completion_tokens": usage.get("completion_tokens") or 0,
            },
            "seconds": round(time.monotonic() - started, 3),
            "model": self.model,
            "effort_effective": effective_effort,
            "transport": response.get("_transport", {}),
        }
        with self._lock:
            self.calls += 1
            self.usage["prompt_tokens"] += result["usage"]["prompt_tokens"]
            self.usage["completion_tokens"] += result["usage"]["completion_tokens"]
            if self.ledger:
                self.ledger.parent.mkdir(parents=True, exist_ok=True)
                with self.ledger.open("a", encoding="utf-8") as handle:
                    handle.write(
                        json.dumps({"role": self.role, **{k: v for k, v in result.items() if k != "reasoning"}},
                                   ensure_ascii=False)
                        + "\n"
                    )
        return result

    # -- PGMem LLM-client interface ---------------------------------------
    def generate(self, prompt, system_prompt="", guided_json=None, temperature=0,
                 max_tokens=None, json_retry=0, return_usage=True):
        user = prompt
        if guided_json:
            user = (
                prompt
                + "\nReturn a JSON object matching this schema exactly:\n"
                + json.dumps(guided_json, ensure_ascii=False)
            )
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user})

        last_text = ""
        for _ in range(max(1, int(json_retry) + 1)):
            result = self.complete(messages, temperature=temperature, max_tokens=max_tokens)
            last_text = result["content"]
            payload = _parse_json(last_text)
            if payload is not None and result["finish_reason"] == "stop":
                if guided_json:
                    import jsonschema
                    try: jsonschema.validate(payload, guided_json)
                    except jsonschema.ValidationError: continue
                if return_usage:
                    payload["_usage"] = result["usage"]
                return payload
        raise TransportError("Builder output failed JSON/schema/completion validation")


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def _parse_json(text: str):
    if not text:
        return None
    cleaned = _FENCE.sub("", text.strip())
    for candidate in (cleaned, _first_object(cleaned)):
        if not candidate:
            continue
        try:
            value = json.loads(candidate)
        except Exception:
            continue
        if isinstance(value, dict):
            return value
    return None


def _first_object(text: str):
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    for index in range(start, len(text)):
        char = text[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start:index + 1]
    return None


class StubClient:
    """Deterministic offline client for tests: answers every PGMem call type."""

    def __init__(self, role="builder"):
        self.role = role
        self.calls = 0
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0}

    def complete(self, messages, **kwargs):
        return {"content": "", "usage": {"prompt_tokens": 0, "completion_tokens": 0},
                "finish_reason": "stop", "seconds": 0.0, "model": "stub"}

    def generate(self, prompt, system_prompt="", guided_json=None, temperature=0,
                 max_tokens=None, json_retry=0, return_usage=True):
        self.calls += 1
        schema_name = json.dumps(guided_json or {}, ensure_ascii=False)
        payload = _stub_payload(prompt, schema_name)
        payload["_usage"] = {"prompt_tokens": 0, "completion_tokens": 0}
        return payload


def _stub_payload(prompt: str, schema: str) -> dict:
    text = (prompt + schema).lower()
    if '"states"' in schema or "extract up to" in text:
        return {"states": [{
            "id": "new_0",
            "content": "The user mentions " + _probe(prompt)[:40],
            "keywords": ["user", "topic"],
            "domain_label": ["general", "topic", "talk", "daily", "life"],
            "scope": "NARROW",
            "recall_priority": "LOW",
        }]}
    if '"episode"' in schema:
        return {"episode": {
            "id": "new_episode",
            "content": "The user discussed " + _probe(prompt)[:40],
            "keywords": ["user", "topic"],
            "domain_label": ["general", "topic", "talk", "daily", "life"],
            "scope": "NARROW",
        }}
    if '"traits"' in schema:
        return {"traits": [{
            "id": "new_trait",
            "content": "The user tends to bring up personal context. They revisit the same topic. "
                       "They expect the assistant to remember it.",
            "keywords": ["user", "topic"],
            "domain_label": ["general", "topic", "talk", "daily", "life"],
            "scope": "NARROW",
        }]}
    if '"judgments"' in schema:
        return {"judgments": []}
    return {"answer": "a"}


def _probe(prompt: str) -> str:
    marker = prompt.rsplit("\n", 1)[-1]
    return re.sub(r"\s+", " ", marker).strip() or "something"


def cache_key(role: str, model: str, prompt: str, system_prompt: str, guided_json) -> str:
    digest = hashlib.sha256()
    for part in (role, model, system_prompt or "", prompt or "",
                 json.dumps(guided_json, sort_keys=True, ensure_ascii=False) if guided_json else ""):
        digest.update(part.encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()


class CachingClient:
    """Wraps a client so an interrupted build resumes without re-spending tokens.

    A cache hit is never re-billed. Missing usage stays unknown, never zero-filled
    into the cost ledger (that is the ledger's job, not the cache's).
    """

    def __init__(self, client, cache_path: Path, role: str = "builder"):
        self.client = client
        self.role = role
        self.cache_path = Path(cache_path)
        self.model = getattr(client, "model", "stub")
        self._lock = threading.Lock()
        self._store = {}
        if self.cache_path.exists():
            with self.cache_path.open(encoding="utf-8") as handle:
                for line in handle:
                    try:
                        row = json.loads(line)
                    except Exception:
                        continue
                    self._store[row["key"]] = row["value"]
        self.hits = 0
        self.local = threading.local()

    def generate(self, prompt, system_prompt="", guided_json=None, temperature=0,
                 max_tokens=None, json_retry=0, return_usage=True):
        key = cache_key(self.role, self.model, prompt, system_prompt, guided_json)
        if getattr(self.local, 'failure', None): raise self.local.failure
        with self._lock:
            if key in self._store:
                self.hits += 1
                return self._store[key]
        attempt = 0
        if hasattr(self.client, '_context'):
            self.client._context.progress = getattr(self.local, 'progress_path', None)
            self.client._context.graph = str(self.client._context.progress.parent.name) if self.client._context.progress else 'unknown'
        while True:
            try:
                value = self.client.generate(
                    prompt=prompt, system_prompt=system_prompt, guided_json=guided_json,
                    temperature=temperature, max_tokens=max_tokens, json_retry=json_retry,
                    return_usage=return_usage,
                )
                break
            except TransportError as exc:
                attempt += 1
                if attempt==6:
                    import model_transport
                    model_transport.alert(str(getattr(self.local,'progress_path','unknown')),attempt,exc)
                from runtime_io import write_json
                progress = getattr(self.local, 'progress_path', None)
                if progress:
                    old = json.loads(progress.read_text(encoding='utf8'))
                    write_json(progress,dict(old,status='network_retry',request_key=key,request_attempt=attempt,updated=time.time()))
                time.sleep(min(60,10*attempt))
            except Exception as exc:
                self.local.failure = exc
                raise
        with self._lock:
            self._store[key] = value
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"key": key, "value": value}, ensure_ascii=False) + "\n")
        return value
