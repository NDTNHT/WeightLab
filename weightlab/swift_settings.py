"""Per-call study design and model-derived Swift input validation."""

import json
import os
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Study(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, frozen=True, allow_inf_nan=False
    )
    layer: int | None = Field(default=None, ge=0)
    expert: int | None = Field(default=None, ge=0)
    factor: float | None = Field(default=None, ge=0, lt=1)
    capture_layers: tuple[int, ...] = Field(default=(), max_length=8)
    bypass_layers: tuple[int, ...] = Field(default=(), max_length=8)
    pilot_count: int = Field(default=32, ge=1, le=256)
    rotations: int = Field(default=64, ge=0, le=512)
    confirmation_per_domain: int = Field(default=112, ge=4, le=112, multiple_of=4)
    development_per_domain: int = Field(default=16, ge=4, le=16, multiple_of=4)
    reliability_per_family: int = Field(default=16, ge=4, le=16, multiple_of=4)
    doses: tuple[int, ...] = Field(
        default=(80, 90, 110, 120), min_length=1, max_length=8
    )
    batch_size: int = Field(default=16, ge=1, le=256)
    max_length: int = Field(default=112, ge=1, le=4096)
    pad_to: int | None = Field(default=None, ge=1, le=4096)
    device: str = Field(default="auto", pattern=r"^(auto|cpu|mps|cuda(:[0-9]+)?)$")
    dtype: Literal["auto", "float32", "bfloat16", "float16"] = "auto"
    threads: int | None = Field(default=None, ge=1, le=1024)
    tokenizer: str | None = None
    system: str = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
    user: str = "<|im_start|>user\n"
    assistant: str = "<|im_end|>\n<|im_start|>assistant\n<think></think>"
    terminator: str = Field(default="</think>", min_length=1)

    @model_validator(mode="after")
    def validate_protocol(self):
        if len(set(self.doses)) != len(self.doses) or not all(
            0 <= v <= 400 for v in self.doses
        ):
            raise ValueError("Expected distinct dose percentages from 0 to 400")
        if self.layer is not None and len(set(self.capture_layers) | {self.layer}) > 8:
            raise ValueError("At most eight capture layers including the intervention")
        for indices in (self.capture_layers, self.bypass_layers):
            if any(i < 0 for i in indices) or len(set(indices)) != len(indices):
                raise ValueError("Expected distinct nonnegative layers")
        if self.pad_to and self.pad_to > self.max_length:
            raise ValueError("pad_to exceeds max_length")
        if not self.assistant.endswith(self.terminator):
            raise ValueError("Assistant suffix must end with terminator")
        return self

    def require_intervention(self, backend):
        required = ["layer", "factor"]
        if backend == "qwen4_stream":
            required.append("expert")
        elif self.expert is not None:
            raise ValueError("Residual interventions do not accept an expert")
        missing = [key for key in required if getattr(self, key) is None]
        if missing:
            raise ValueError("Missing intervention parameters: " + ", ".join(missing))

    def observed(self, c, *, reliability=False):
        self.require_intervention("qwen4_stream")
        layers = self.bypass_layers if reliability else self.capture_layers
        if (
            max(self.layer, *layers, -1) >= c.num_hidden_layers
            or self.expert >= c.num_experts
        ):
            raise ValueError("Study layer or expert outside model configuration")
        return set(layers) | {self.layer}

    def wrap(self, prompt, *, cue=True):
        return (self.system if cue else "") + self.user + prompt + self.assistant

    def tokenizer_file(self, root):
        root = Path(root).resolve()
        choices = (
            (self.tokenizer,)
            if self.tokenizer
            else ("tokenizer-compat/tokenizer.json", "tokenizer.json")
        )
        for name in choices:
            path = (root / name).resolve()
            if not path.is_relative_to(root):
                raise ValueError("Tokenizer must be inside checkpoint")
            if path.is_file():
                return path
        raise ValueError("Missing local tokenizer JSON")

    def pad(self, seqs, c, tok):
        padding = getattr(tok, "padding", None) or {}
        pad = next(
            (
                v
                for v in (
                    getattr(c, "pad_token_id", None),
                    padding.get("pad_id"),
                    getattr(c, "eos_token_id", None),
                )
                if v is not None
            ),
            None,
        )
        if isinstance(pad, list) and pad:
            pad = pad[0]
        if type(pad) is not int or not 0 <= pad < c.vocab_size:
            raise ValueError("Expected a valid padding or EOS ID")
        if not seqs or not all(seqs):
            raise ValueError("Empty prompt")
        length = max(self.pad_to or 0, max(map(len, seqs)))
        if length > min(
            self.max_length, getattr(c, "max_position_embeddings", self.max_length)
        ):
            raise ValueError("Prompt exceeds sequence limit")
        if any(
            type(i) is not int or not 0 <= i < c.vocab_size for seq in seqs for i in seq
        ):
            raise ValueError("Prompt token outside vocabulary")
        return [seq + [pad] * (length - len(seq)) for seq in seqs], [
            len(seq) - 1 for seq in seqs
        ]

    def encode(self, tok, prompts):
        end = single_tokens(tok, [self.terminator])[0]
        seqs = [tok.encode(s, add_special_tokens=False).ids for s in prompts]
        if not seqs or any(not seq or seq[-1] != end for seq in seqs):
            raise ValueError("Unexpected prompt terminator")
        return seqs


def resolve(depth, backend, settings=None, *, resolve_device=True):
    if not depth:
        raise ValueError("Empty decoder")
    raw = json.loads(os.environ.get("WEIGHTLAB_OPTIONS", "{}"))
    if not isinstance(raw, dict):
        raise TypeError("Expected JSON object for WEIGHTLAB_OPTIONS")
    runtime = {"device", "dtype", "threads", "batch_size", "max_length", "pad_to"}
    values = {key: raw[key] for key in raw.keys() & runtime}
    if backend != "qwen4_stream":
        values.setdefault("max_length", 1024)
        values.setdefault("batch_size", 1)
    if settings is not None:
        values.update(settings)
    if "rotations" not in values and "confirmation_per_domain" in values:
        values["rotations"] = min(64, 4 * values["confirmation_per_domain"])
    opts = Study.model_validate_json(json.dumps(values, allow_nan=False))
    if settings is not None:
        opts.require_intervention(backend)
    indices = (*opts.capture_layers, *opts.bypass_layers, opts.layer)
    if any(index is not None and index >= depth for index in indices):
        raise ValueError("Study layer outside decoder")
    if resolve_device and opts.device == "auto":
        import torch

        device = "cpu"
        if torch.cuda.is_available():
            device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
        opts = opts.model_copy(update={"device": device})
    return opts


def study_arguments(parser):
    parser.add_argument("--layer", required=True, type=int)
    parser.add_argument("--factor", required=True, type=float)
    parser.add_argument(
        "--expert", type=int, help="Required for streamed router interventions"
    )
    args = parser.parse_args()
    settings = {"layer": args.layer, "factor": args.factor}
    if args.expert is not None:
        settings["expert"] = args.expert
    return args, settings


def single_tokens(tok, symbols="ABCD"):
    pieces = [tok.encode(ch, add_special_tokens=False).ids for ch in symbols]
    if any(len(v) != 1 for v in pieces) or len({v[0] for v in pieces}) != len(pieces):
        raise ValueError("Expected distinct single-token labels or terminator")
    return [v[0] for v in pieces]


def ple_layout(tensors, prefix, expected_parts, shape):
    """Check the storage layout against the actual model embedding."""
    pattern = re.compile(re.escape(prefix) + r"shard_([0-9]+)\.weight")
    parts = sorted(
        (int(match[1]), name) for name in tensors if (match := pattern.fullmatch(name))
    )
    if not parts or (expected_parts is not None and len(parts) != expected_parts):
        raise ValueError("Unexpected PLE shard count")
    keys = []
    rows, width = tensors[parts[0][1]].shape
    if rows <= 0 or width <= 0 or (rows * len(parts), width) != tuple(shape):
        raise ValueError("PLE shards disagree with model embedding")
    for i, (part, key) in enumerate(parts):
        if i != part or tensors[key].shape != (rows, width):
            raise ValueError("Missing or inconsistent PLE shard")
        keys.append(key)
    return keys, rows, width
