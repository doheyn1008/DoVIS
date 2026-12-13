"""Deterministic scratch training on locked, language-specific token shards."""

from array import array
from bisect import bisect_right
import json
from math import gcd, isfinite
import platform
import random
import sys
from tempfile import NamedTemporaryFile
from pathlib import Path
from time import perf_counter

from ..profiles import PROFILES, Profile
from .common import LANGUAGES, child, digest, file_sha, locked_stream, require_sha, verify, write_json


def read_locked_json(path, expected):
    with locked_stream(path, expected) as stream:
        return json.load(stream)


class TokenBlocks:
    def __init__(self, root, receipt_sha, context, seed):
        self.receipt = read_locked_json(root / "token-receipt.json", receipt_sha)
        receipt = self.receipt
        if (receipt.get("format") != "dovis-train-tokens-v1" or receipt.get("language") not in LANGUAGES
                or receipt.get("purpose") not in ("research", "synthetic-fixture") or not receipt.get("shards")):
            raise ValueError("Invalid training token receipt")
        for key in ("corpus_sha256", "protected_sha256", "tokenizer_sha256"):
            require_sha(receipt.get(key), key)
        self.tokenizer_path = child(root, "tokenizer.model")
        verify(self.tokenizer_path, receipt["tokenizer_sha256"])
        self.width = context + 1
        self.shards = []
        self.ends = []
        paths = set()
        for row in receipt["shards"]:
            path = child(root, row["path"])
            if type(row.get("tokens")) is not int or row["tokens"] <= 0 or path.stat().st_size != row["tokens"] * 2:
                raise ValueError("Token receipt has wrong shard length")
            if path in paths:
                raise ValueError("Duplicate token shard path")
            paths.add(path)
            self.shards.append((path, row["sha256"]))
            self.ends.append((self.ends[-1] if self.ends else 0) + row["tokens"] // self.width)
        self.total = self.ends[-1]
        if self.total < 1 or receipt["tokens"] != sum(row["tokens"] for row in receipt["shards"]):
            raise ValueError("Empty schedule or inconsistent token receipt")
        self.verify_files()
        generator = random.Random(seed)
        self.origin = generator.randrange(self.total)
        self.stride = generator.randint(1, self.total)
        while gcd(self.stride, self.total) != 1:
            self.stride = self.stride % self.total + 1

    def verify_files(self):
        verify(self.tokenizer_path, self.receipt["tokenizer_sha256"])
        for path, expected in self.shards:
            verify(path, expected)

    def batch(self, first, size):
        if first < 0 or first + size > self.total:
            raise ValueError(f"Schedule exceeds {self.total} available blocks without replacement")
        result = []
        for cursor in range(first, first + size):
            index = (self.origin + self.stride * cursor) % self.total
            shard = bisect_right(self.ends, index)
            local = index - (self.ends[shard - 1] if shard else 0)
            with self.shards[shard][0].open("rb") as stream:
                stream.seek(local * self.width * 2)
                raw = stream.read(self.width * 2)
            if len(raw) != self.width * 2:
                raise ValueError("Token shard changed during training")
            tokens = array("H")
            tokens.frombytes(raw)
            if sys.byteorder != "little":
                tokens.byteswap()
            result.append(tokens.tolist())
        return result


def model_profile(profile, purpose, vocabulary):
    if profile == "fixture" and purpose == "synthetic-fixture" and type(vocabulary) is int and 260 <= vocabulary <= 8192:
        return Profile(1, 32, 4, 64, vocabulary)
    if profile not in PROFILES or vocabulary != PROFILES[profile].vocabulary:
        raise ValueError("Unknown profile, or tokenizer vocabulary differs from the profile")
    return PROFILES[profile]


def configure(device, allocated_gpu):
    from device_lab.runtime import Runtime

    runtime = Runtime(device, allocated_gpu=allocated_gpu)
    runtime.configure()
    return runtime


def execution(runtime):
    torch = runtime.torch
    sources = [*Path(__file__).parent.glob("*.py"), *Path(__file__).parents[1].glob("*.py"),
               Path(sys.modules[type(runtime).__module__].__file__)]
    return {"device": str(runtime.device), "python": platform.python_version(), "platform": platform.platform(),
            "torch": str(torch.__version__), "torch_cuda": torch.version.cuda, "precision": "float32",
            "deterministic": torch.are_deterministic_algorithms_enabled(),
            "gpu": torch.cuda.get_device_name(runtime.device) if runtime.device.type == "cuda" else None,
            "source_sha256": {f"{path.parent.name}/{path.name}": file_sha(path) for path in sorted(sources)}}


def load_checkpoint(path, expected, torch):
    with locked_stream(path, expected) as stream:
        data = torch.load(stream, map_location="cpu", weights_only=True)
    if data.get("format") != "dovis-language-checkpoint-v1":
        raise ValueError("Expected a study checkpoint from the scratch trainer")
    return data


def save_checkpoint(path, state, torch):
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(state, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return file_sha(path)


def train(root, receipt_sha, output, *, profile, steps, every, context=256, batch=1, accum=4, seed=1,
          learning_rate=0.0003, device="cpu", allocated_gpu=False, resume=None, resume_sha=None):
    if (any(type(n) is not int or n < 1 for n in (steps, every, context, batch, accum))
            or type(seed) is not int or not 0 <= seed < 2**63 or not isfinite(learning_rate) or learning_rate <= 0
            or (resume is None) != (resume_sha is None)):
        raise ValueError("Invalid training schedule, optimizer or checkpoint lock")
    blocks = TokenBlocks(root, receipt_sha, context, seed)
    if steps * batch * accum > blocks.total:
        raise ValueError(f"Plan exceeds the available {blocks.total} disjoint blocks")
    receipt = blocks.receipt
    spec = model_profile(profile, receipt["purpose"], receipt["vocabulary"])
    runtime = configure(device, allocated_gpu)
    torch = runtime.torch
    from torch.nn import functional as F
    from ..model import Decoder

    torch.manual_seed(seed)
    if runtime.device.type == "cuda":
        torch.cuda.manual_seed(seed)
        torch.cuda.reset_peak_memory_stats(runtime.device)
    model = Decoder(spec, context).to(runtime.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, foreach=False)
    settings = {"profile": profile, "vocabulary": spec.vocabulary, "context": context, "batch": batch,
                "accum": accum, "seed": seed, "learning_rate": learning_rate, "purpose": receipt["purpose"],
                "language": receipt["language"], "token_receipt_sha256": receipt_sha,
                "corpus_sha256": receipt["corpus_sha256"], "protected_sha256": receipt["protected_sha256"],
                "tokenizer_sha256": receipt["tokenizer_sha256"], "detector": receipt["detector"]}
    environment = execution(runtime)
    start = 0
    if resume is not None:
        prior = load_checkpoint(resume, resume_sha, torch)
        start = prior["step"]
        if (prior["settings"] != settings or prior["execution"] != environment or prior.get("adaptation") is not None
                or not 0 <= start < steps):
            raise ValueError("Resume requires the original training inputs, runtime and an earlier step")
        model.load_state_dict(prior["model"], strict=True)
        optimizer.load_state_dict(prior["optimizer"])
        torch.set_rng_state(prior["cpu_rng"])
        if runtime.device.type == "cuda":
            torch.cuda.set_rng_state(prior["cuda_rng"], runtime.device)
    report = {"format": "dovis-language-run-v1", "status": "running", "settings": settings,
              "execution": environment, "parameters": spec.parameters, "start_step": start, "steps_planned": steps,
              "checkpoint_interval": every, "resume_sha256": resume_sha, "rows": []}
    output.mkdir(parents=True, exist_ok=False)

    def record(step, loss, update_seconds, latest=None):
        path = output / f"step-{step:08d}.pt"
        sha = save_checkpoint(path, {"format": "dovis-language-checkpoint-v1", "step": step,
            "settings": settings, "execution": environment, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(runtime.device) if runtime.device.type == "cuda" else None}, torch)
        row = {"step": step, "tokens": step * context * batch * accum, "train_loss": loss,
               "update_seconds": update_seconds, "checkpoint": path.name, "checkpoint_sha256": sha,
               "checkpoint_bytes": path.stat().st_size, "last_step_loss": latest}
        report["rows"].append(row)
        write_json(output / "run.json", report)

    update_seconds = 0.0
    interval_loss = 0.0
    interval_count = 0
    step = start
    try:
        record(start, None, update_seconds)
        for step in range(start + 1, steps + 1):
            begin = perf_counter()
            optimizer.zero_grad(set_to_none=True)
            average = 0.0
            for part in range(accum):
                first = ((step - 1) * accum + part) * batch
                tokens = torch.tensor(blocks.batch(first, batch), device=runtime.device)
                loss = F.cross_entropy(model(tokens[:, :-1]).flatten(0, 1), tokens[:, 1:].reshape(-1))
                value = loss.detach().item()
                if not isfinite(value):
                    raise FloatingPointError("Nonfinite next-token training loss")
                (loss / accum).backward()
                average += value / accum
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            runtime.synchronize()
            update_seconds += perf_counter() - begin
            interval_loss += average
            interval_count += 1
            if step % every == 0 or step == steps:
                with torch.no_grad():
                    if not torch.stack([torch.isfinite(parameter).all() for parameter in model.parameters()]).all().item():
                        raise FloatingPointError("Nonfinite parameters after optimizer update")
                blocks.verify_files()
                record(step, interval_loss / interval_count, update_seconds, average)
                interval_loss, interval_count = 0.0, 0
        report["status"] = "completed"
    except BaseException as error:
        report.update(status="failed", failed_step=step, error=f"{type(error).__name__}: {error}")
        raise
    finally:
        if runtime.device.type == "cuda":
            report["gpu_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(runtime.device)
            report["gpu_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(runtime.device)
        write_json(output / "run.json", report)
    return report
