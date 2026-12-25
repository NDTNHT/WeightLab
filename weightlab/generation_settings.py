"""Resolve local greedy decoding settings without importing the model runtime."""

import hashlib
import json
from dataclasses import dataclass
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator

TokenId = Annotated[int, Field(ge=0, lt=2**31)]
TokenIds = Annotated[list[TokenId], Field(max_length=256)]


class GenerationSettings(BaseModel):
    """A missing EOS override inherits model defaults. An empty list disables EOS."""

    model_config = ConfigDict(strict=True, extra="forbid")
    eos_token_ids: TokenIds | None = None
    stop_token_ids: TokenIds = Field(default_factory=list)
    pad_token_id: TokenId | None = None
    skip_special_tokens: bool = True
    min_new_tokens: int = Field(default=0, ge=0, le=1024)

    @model_validator(mode="after")
    def validate_generation_limits(self):
        if self.min_new_tokens > getattr(self, "steps", 1024):
            raise ValueError("min_new_tokens exceeds the effective generation length")
        return self


@dataclass
class ResolvedGeneration:
    pad: int
    eos: set[int]
    stop: set[int]
    report: dict

    def mask(self, scores, step):
        """Suppress all terminal tokens for the first min_new_tokens decisions."""
        if step < self.report["min_new_tokens"] and (self.eos or self.stop):
            scores = scores.clone()
            scores[:, sorted(self.eos | self.stop)] = -float("inf")
        return scores


def _local_config(root):
    path = root / "generation_config.json"
    if not path.exists():
        return {}, None
    if not path.resolve().is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError("Expected generation_config.json inside the checkpoint")
    with path.open("rb") as stream:
        raw = stream.read(1_048_577)
    if len(raw) > 1_048_576:
        raise ValueError("Oversized generation_config.json")
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError) as error:
        raise ValueError("Invalid generation_config.json") from error
    if not isinstance(data, dict):
        raise TypeError("Expected an object in generation_config.json")
    return data, hashlib.sha256(raw).hexdigest()


def resolve_generation(cp, plan, config, tok, vocab, pad):
    """Read only EOS and pad defaults. Other decoding controls belong to the plan."""
    local, digest = _local_config(cp.root)

    def token(value):
        if type(value) is not int or not 0 <= value < vocab:
            raise ValueError(f"Expected a token ID in [0, {vocab})")
        return value

    def setting(key, override, fallback):
        for source, value in (
            ("plan", override),
            ("generation_config.json", local.get(key)),
            ("model", getattr(config, key, None)),
            ("tokenizer", getattr(tok, key, None)),
            ("fallback", fallback),
        ):
            if value is not None:
                return value, source

    value, eos_source = setting("eos_token_id", plan.eos_token_ids, [])
    values = value if isinstance(value, list) else [value]
    if len(values) > 256:
        raise ValueError("Too many EOS token IDs")
    eos = {token(v) for v in values}
    stop = {token(v) for v in plan.stop_token_ids} - eos
    fallback = pad if pad is not None else min(eos, default=0)
    value, pad_source = setting("pad_token_id", plan.pad_token_id, fallback)
    padding = token(value)
    if plan.min_new_tokens and vocab - len(eos | stop) < 2:
        raise ValueError(
            "Minimum length must leave two tokens for a finite top-two margin"
        )
    return ResolvedGeneration(
        padding,
        eos,
        stop,
        {
            "strategy": "greedy",
            "eos_token_ids": sorted(eos),
            "eos_source": eos_source,
            "stop_token_ids": sorted(stop),
            "pad_token_id": padding,
            "pad_source": pad_source,
            "min_new_tokens": plan.min_new_tokens,
            "max_new_tokens": getattr(plan, "steps", 1),
            "skip_special_tokens": plan.skip_special_tokens,
            "generation_config_sha256": digest,
        },
    )
