"""OpenAI-shaped HTTP is a protocol, not a dependency on a serving engine."""
import hashlib
import json
import os
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from mutual_lab.backend import BackendError, NoRedirect, RequestBudget


class EndpointFailure(BackendError):
    def __init__(self, kind, message, retryable=False):
        super().__init__(message)
        self.kind, self.retryable = kind, retryable


class RoutedTransport:
    def __init__(self, settings, record):
        self.settings, self.record = settings, record
        self.budget = RequestBudget(settings.experiment.max_requests)
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    def complete(self, agent, purpose, messages):
        role = "evaluation" if purpose == "evaluation" else "dialogue"
        endpoint_id = self.settings.routes[agent.name][role]
        endpoint = self.settings.endpoints[endpoint_id]
        key = os.environ.get(endpoint.api_key_env, "") if endpoint.api_key_env else ""
        if endpoint.api_key_env and not key:
            raise EndpointFailure("configuration", "Missing key variable for endpoint " + endpoint_id)
        config = self.settings.experiment
        payload = {"model": endpoint.model, "messages": messages, "stream": False,
            "temperature": config.temperature if endpoint.temperature is None else endpoint.temperature,
            "max_tokens": config.max_tokens if endpoint.max_tokens is None else endpoint.max_tokens}
        if endpoint.seed_supported:
            payload["seed"] = config.seed
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
        started = time.monotonic()
        metadata = {"type": "model_request", "request": self.budget.take(), "agent": agent.name,
            "purpose": purpose, "role": role, "endpoint_id": endpoint_id, "backend": endpoint.backend,
            "base_url": endpoint.base_url, "configured_model": endpoint.model,
            "declared_model_revision": endpoint.declared_revision, "verified_weights_revision": None,
            "generation": {k: v for k, v in payload.items() if k not in {"model", "messages"}},
            "seed_supported_declared": endpoint.seed_supported, "deterministic_reproduction_guaranteed": False,
            "request_sha256": hashlib.sha256(body).hexdigest(), "served_model": None,
            "system_fingerprint": None, "response_id": None}
        try:
            if endpoint.backend == "mock":
                if endpoint.mock_error:
                    raise EndpointFailure(endpoint.mock_error, "Offline fixture: " + endpoint.mock_error,
                                          endpoint.mock_error in {"timeout", "unavailable"})
                content = "1" if role == "evaluation" else "Offline fixture utterance."
                data = {"model": endpoint.model, "id": "mock", "system_fingerprint": "offline-fixture-v1",
                    "choices": [{"message": {"content": content}, "finish_reason": "stop"}]}
            else:
                headers = {"Content-Type": "application/json"}
                if key:
                    headers["Authorization"] = "Bearer " + key
                request = Request(endpoint.base_url.rstrip("/") + "/chat/completions", body, headers, method="POST")
                with self.opener.open(request, timeout=endpoint.timeout_seconds) as response:
                    raw = response.read(4_000_001)
                if len(raw) > 4_000_000:
                    raise EndpointFailure("invalid_response", "Response exceeds 4 MB")
                data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError()
            for target, source in (("served_model", "model"), ("system_fingerprint", "system_fingerprint"), ("response_id", "id")):
                value = data.get(source)
                metadata[target] = value[:4096] if isinstance(value, str) else None
            usage = data.get("usage")
            metadata["usage"] = {}
            if isinstance(usage, dict):
                for name in ("prompt_tokens", "completion_tokens"):
                    count = usage.get(name)
                    if type(count) is int and count >= 0:
                        metadata["usage"][name] = count
                        setattr(self.budget, name, getattr(self.budget, name) + count)
            choice = data["choices"][0]
            metadata["finish_reason"] = choice.get("finish_reason")
            if choice.get("finish_reason") == "length":
                raise EndpointFailure("truncated", "Generation reached max_tokens")
            content = choice["message"]["content"]
            if isinstance(content, list):
                content = "".join(p.get("text", "") for p in content if p.get("type") == "text")
            if not isinstance(content, str) or not content.strip() or len(content) > 20_000:
                raise EndpointFailure("invalid_response", "Empty, non-text or oversized generation")
            metadata["status"] = "ok"
            return content.strip()
        except HTTPError as exc:
            metadata["status"] = "http_" + str(exc.code)
            exc.close()
            raise EndpointFailure(metadata["status"], f"Endpoint {endpoint_id} returned HTTP {exc.code}",
                                  exc.code in {408, 429} or 500 <= exc.code <= 599) from None
        except (TimeoutError, URLError, OSError) as exc:
            timeout = isinstance(exc, TimeoutError) or isinstance(getattr(exc, "reason", None), TimeoutError)
            kind = "timeout" if timeout else "unavailable"
            metadata["status"] = kind
            raise EndpointFailure(kind, f"Endpoint {endpoint_id}: {kind}", True) from None
        except EndpointFailure as exc:
            metadata["status"] = exc.kind
            raise
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            metadata["status"] = "invalid_response"
            raise EndpointFailure("invalid_response", f"Endpoint {endpoint_id} returned an invalid response") from None
        finally:
            metadata["latency_seconds"] = round(time.monotonic() - started, 6)
            self.record(metadata)
