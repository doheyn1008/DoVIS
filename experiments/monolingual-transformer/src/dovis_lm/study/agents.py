"""Read-only generation and separate online adaptation for verified scratch agents."""

from math import exp, isfinite

from .common import locked_stream
from .engine import load_checkpoint, model_profile


ROLE_NAMES = {
    "ko": ("상황", "상대", "나"), "ja": ("状況", "相手", "私"),
    "en": ("Situation", "Partner", "Me"), "es": ("Situación", "Compañero", "Yo"),
}


class Agent:
    def __init__(self, checkpoint, sha, tokenizer, runtime):
        import sentencepiece
        from ..model import Decoder

        self.runtime = runtime
        self.sha = sha
        self.state = load_checkpoint(checkpoint, sha, runtime.torch)
        self.settings = settings = self.state["settings"]
        self.language = settings["language"]
        self.context = settings["context"]
        self.profile = model_profile(settings["profile"], settings["purpose"], settings["vocabulary"])
        with locked_stream(tokenizer, settings["tokenizer_sha256"]) as stream:
            self.tokenizer = sentencepiece.SentencePieceProcessor(model_proto=stream.read())
        if self.tokenizer.vocab_size() != self.profile.vocabulary:
            raise ValueError("Wrong tokenizer vocabulary")
        with runtime.torch.random.fork_rng(devices=[]):
            self.model = Decoder(self.profile, self.context).to(runtime.device)
        self.model.load_state_dict(self.state.pop("model"), strict=True)
        self.state.pop("optimizer", None)
        self.model.eval()
        self.truncated_prompts = 0
        self.optimizer = None

    def encode(self, text):
        return self.tokenizer.encode(text)

    def prompt(self, history, situation=None):
        label, partner, self_label = ROLE_NAMES[self.language]
        lines = [f"{label}: {situation}"] if situation else []
        labels = {"assistant": self_label, "user": partner}
        lines.extend(f"{labels[role]}: {text}" for role, text in history)
        return "\n".join(lines + [f"{self_label}:"])

    def generate(self, history, *, max_new=64, situation=None):
        torch = self.runtime.torch
        if type(max_new) is not int or not 1 <= max_new < self.context:
            raise ValueError("Generation limit must be below the model context")
        ids = [self.tokenizer.bos_id(), *self.encode(self.prompt(history, situation))]
        available = self.context - max_new + 1
        if len(ids) > available:
            self.truncated_prompts += 1
        ids = ids[-available:]
        first = len(ids)
        with torch.inference_mode():
            for _ in range(max_new):
                tokens = torch.tensor([ids], device=self.runtime.device)
                logits = self.model(tokens)[0, -1]
                logits[[self.tokenizer.bos_id(), self.tokenizer.unk_id()]] = -torch.inf
                token = logits.argmax().item()
                if token == self.tokenizer.eos_id():
                    break
                ids.append(token)
        return self.tokenizer.decode(ids[first:]).strip()

    def learn(self, partner_reply, lr):
        """A bounded next-token update on the received utterance alone."""
        if not partner_reply.strip():
            return {"tokens": 0, "loss": None}
        torch = self.runtime.torch
        from torch.nn import functional as F

        tokens = [self.tokenizer.bos_id(), *self.encode(partner_reply), self.tokenizer.eos_id()]
        if len(tokens) > self.context + 1:
            raise ValueError("Received utterance exceeds the learner's context")
        if self.optimizer is None:
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, foreach=False)
        self.model.train()
        try:
            step = torch.tensor([tokens], device=self.runtime.device)
            self.optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(self.model(step[:, :-1]).flatten(0, 1), step[:, 1:].flatten())
            value = loss.detach().item()
            if not isfinite(value):
                raise FloatingPointError("Nonfinite online adaptation loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, error_if_nonfinite=True)
            self.optimizer.step()
        finally:
            self.model.eval()
        return {"tokens": len(tokens) - 1, "loss": value}

    def intrinsic(self, texts):
        torch = self.runtime.torch
        from torch.nn import functional as F

        total = 0.0
        tokens_scored = 0
        with torch.inference_mode():
            for text in texts:
                ids = [self.tokenizer.bos_id(), *self.encode(text), self.tokenizer.eos_id()]
                for start in range(0, len(ids) - 1, self.context):
                    block = torch.tensor([ids[start:start + self.context + 1]], device=self.runtime.device)
                    total += F.cross_entropy(self.model(block[:, :-1]).flatten(0, 1), block[:, 1:].flatten(),
                                             reduction="sum").item()
                    tokens_scored += block.numel() - 1
        if not tokens_scored:
            return None
        mean = total / tokens_scored
        if not isfinite(mean):
            raise FloatingPointError("Nonfinite held-out loss")
        return {"tokens": tokens_scored, "loss": mean, "perplexity": exp(mean) if mean < 700 else None}
