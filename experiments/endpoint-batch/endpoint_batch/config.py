"""Non-secret configuration. Environment files are parsed as data, never executed."""
from dataclasses import asdict, dataclass, replace
import json
import ipaddress
import math
import os
from pathlib import Path
import re
from urllib.parse import urlsplit

from mutual_lab.config import AgentConfig, ExperimentConfig


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_env(path):
    """Explicit opt-in; existing environment values win, no shell interpolation."""
    values = {}
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, separator, value = line.partition("=")
        require(separator and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key),
                f"Invalid environment assignment on line {number}")
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key] = value
    for key, value in values.items():
        os.environ.setdefault(key, value)


def expand(value):
    if isinstance(value, dict):
        # A key's environment VARIABLE NAME is configuration, never its value.
        return {k: v if k == "api_key_env" else expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand(v) for v in value]
    if not isinstance(value, str):
        return value
    def resolve(match):
        name = match.group(1)
        require(name in os.environ, "Missing environment variable: " + name)
        return os.environ[name]
    return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", resolve, value)


@dataclass(frozen=True)
class Endpoint:
    backend: str = "openai"
    base_url: str = ""
    model: str = ""
    api_key_env: str = ""
    timeout_seconds: float = 60
    seed_supported: bool = False
    declared_revision: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    mock_error: str | None = None

    def validate(self, allow_remote):
        require(self.backend in {"openai", "mock"}, "Endpoint backend must be openai or mock")
        require(type(self.timeout_seconds) in {int, float} and math.isfinite(self.timeout_seconds)
                and .01 <= self.timeout_seconds <= 3600, "Invalid endpoint timeout")
        require(type(self.seed_supported) is bool, "seed_supported must be boolean")
        require(self.declared_revision is None or isinstance(self.declared_revision, str), "Invalid declared revision")
        require(self.temperature is None or (type(self.temperature) in {int, float}
                and math.isfinite(self.temperature) and 0 <= self.temperature <= 2), "Invalid endpoint temperature")
        require(self.max_tokens is None or (type(self.max_tokens) is int and 8 <= self.max_tokens <= 4096),
                "Invalid endpoint max_tokens")
        if self.backend == "openai":
            AgentConfig("endpoint", "en", "endpoint", self.model, self.base_url, self.api_key_env).validate(allow_remote)
            if self.api_key_env:
                url = urlsplit(self.base_url)
                try:
                    local = ipaddress.ip_address(url.hostname).is_loopback
                except ValueError:
                    local = url.hostname == "localhost"
                require(url.scheme == "https" or local, "Authenticated remote endpoints require HTTPS; loopback HTTP is allowed")
            require(self.mock_error is None, "mock_error is only for the offline fixture")
        else:
            require(isinstance(self.model, str) and bool(self.model), "Mock model label required")
            require(self.base_url == self.api_key_env == "", "Mock endpoints cannot use URLs or credentials")
            require(self.mock_error in {None, "timeout", "unavailable", "invalid"}, "Invalid mock_error")
        return self

    @property
    def model_identity(self):
        return self.backend, self.base_url.rstrip("/"), self.model, self.declared_revision


@dataclass(frozen=True)
class Settings:
    experiment: ExperimentConfig
    endpoints: dict[str, Endpoint]
    routes: dict[str, dict[str, str]]
    batch: dict

    @classmethod
    def from_dict(cls, raw):
        require(isinstance(raw, dict), "Settings must be an object")
        require(set(raw) <= {"schema_version", "experiment", "endpoints", "routes", "batch"}, "Unknown settings field")
        require(type(raw.get("schema_version", 1)) is int and raw.get("schema_version", 1) == 1, "Unknown schema")
        try:
            value = expand(raw)
            definitions = value["endpoints"]
            routes = value["routes"]
            require(isinstance(definitions, dict) and definitions, "Need endpoint definitions")
            require(isinstance(routes, dict) and set(routes) == {"A", "B"}, "Need routes for A and B")
            experiment = dict(value.get("experiment", {}))
            endpoints = {}
            for name, spec in definitions.items():
                require(re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", name), "Invalid endpoint ID")
                spec = dict(spec)
                if isinstance(spec.get("timeout_seconds"), str):
                    try:
                        spec["timeout_seconds"] = float(spec["timeout_seconds"])
                    except ValueError:
                        raise ValueError("Invalid endpoint timeout") from None
                endpoints[name] = Endpoint(**spec).validate(experiment.get("allow_remote", False))
            agents = experiment.pop("agents", [{"name": "A", "language": "ko"}, {"name": "B", "language": "ja"}])
            require(isinstance(agents, list) and len(agents) == 2 and {a["name"] for a in agents} == {"A", "B"},
                    "Need two named endpoint agents A and B")
            configured = []
            for agent in sorted(agents, key=lambda a: a["name"]):
                require(set(agent) <= {"name", "language", "initialization_note"}, "Put endpoint options in endpoints/routes")
                route = routes[agent["name"]]
                require(isinstance(route, dict) and set(route) == {"dialogue", "evaluation"}
                        and all(name in endpoints for name in route.values()), "Invalid endpoint route")
                endpoint = endpoints[route["dialogue"]]
                configured.append({**agent, "backend": "endpoint", "model": endpoint.model,
                    "base_url": endpoint.base_url if endpoint.backend == "openai" else "http://127.0.0.1:1/v1",
                    "api_key_env": endpoint.api_key_env})
            config = ExperimentConfig.from_dict({**experiment, "agents": configured})
            return cls(config, endpoints, routes, dict(value.get("batch", {})))
        except (KeyError, TypeError, AttributeError, OverflowError) as exc:
            raise ValueError("Invalid endpoint configuration structure") from None

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_dict(self):
        experiment = self.experiment.to_dict()
        experiment["agents"] = [{k: getattr(a, k) for k in ("name", "language", "initialization_note")}
                                for a in self.experiment.agents]
        return {"schema_version": 1, "experiment": experiment,
                "endpoints": {n: asdict(e) for n, e in self.endpoints.items()},
                "routes": self.routes, "batch": self.batch}

    def for_pair(self, languages, seed):
        agents = tuple(replace(a, language=language) for a, language in zip(self.experiment.agents, languages))
        return replace(self, experiment=replace(self.experiment, agents=agents, seed=seed).validate())

    @property
    def external_evaluator(self):
        return any(self.endpoints[r["dialogue"]].model_identity != self.endpoints[r["evaluation"]].model_identity
                   for r in self.routes.values())
