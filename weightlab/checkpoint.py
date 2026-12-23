"""Header-only SafeTensors inventory and bounded, read-only selections."""

import hashlib
import json
import math
import os
import re
import stat
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import ml_dtypes
import numpy as np

from .precision import Decode, decode_matrix

MAX_ELEMENTS = 4_000_000
MAX_HEADER = 32 << 20
_DTYPES = {
    "F16": "<f2",
    "F32": "<f4",
    "F64": "<f8",
    "BOOL": "?",
    "BF16": ml_dtypes.bfloat16,
    "F8_E4M3": ml_dtypes.float8_e4m3fn,
    "F8_E5M2": ml_dtypes.float8_e5m2,
    "F8_E8M0": ml_dtypes.float8_e8m0fnu,
    **{f"{kind.upper()}{n * 8}": f"<{kind}{n}" for kind in "iu" for n in (1, 2, 4, 8)},
}


def _unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key}")
        obj[key] = value
    return obj


def _object(data: bytes) -> dict:
    obj = json.loads(data.decode("utf-8"), object_pairs_hook=_unique)
    if not isinstance(obj, dict):
        raise TypeError("Expected a JSON object")
    return obj


def _role(name: str) -> str:
    """Name-based hints only. No orientation assumptions for fused weights."""
    name = name.lower()
    for patterns, role in (
        (("scale_inv", "weight_scale", "zero_point"), "quantization"),
        (("ngram", "n_gram", "n-gram"), "ngram_embedding"),
        (("shared_expert_gate", "shared_experts_gate"), "shared_expert_gate"),
        (("shared_expert",), "shared_expert"),
        ((".experts.", ".routed_experts."), "routed_expert"),
        ((".mlp.gate.", ".router."), "router"),
        (("residual_gate", "resid_gate"), "residual_gate"),
        (
            ("linear_attn.", "linear_attention.", "deltanet", "delta_net"),
            "linear_attention",
        ),
        (("self_attn.", ".attention."), "attention"),
        (("embed_tokens", "embeddings."), "embedding"),
        (("lm_head.",), "lm_head"),
        (("norm.",), "normalization"),
        ((".mlp.",), "mlp"),
    ):
        if any(key in name for key in patterns):
            return role
    return "other"


def _pair(value) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 2
        and all(type(x) is int for x in value)
    )


def _selection(bounds, size: int) -> slice:
    if bounds is None:
        return slice(0, size)
    if not _pair(bounds) or not 0 <= bounds[0] < bounds[1] <= size:
        raise ValueError(f"Expected [start, stop] with 0 <= start < stop <= {size}")
    return slice(*bounds)


def _check_size(spans: tuple[slice, ...]) -> None:
    if not 0 < math.prod(s.stop - s.start for s in spans) <= MAX_ELEMENTS:
        raise ValueError(f"Select 1 to {MAX_ELEMENTS} elements using narrower bounds")


@dataclass(frozen=True, slots=True)
class Tensor:
    file: str
    shape: tuple[int, ...]
    dtype: str
    offset: int
    nbytes: int


def decoder_depth(config, tensors):
    """Resolve the text decoder only. Do not count vision or prediction heads."""
    text = config.get("text_config", config)
    if not isinstance(text, dict):
        raise TypeError("Invalid text decoder configuration")
    declared = [
        text[k]
        for k in ("num_hidden_layers", "n_layer", "num_layers", "n_layers")
        if k in text
    ]
    if any(type(v) is not int or v <= 0 or v != declared[0] for v in declared):
        raise ValueError("Invalid or conflicting decoder depth")
    stacks = _stacks(config, tensors)
    if not stacks:
        if declared:
            return declared[0]
        raise ValueError("No text decoder depth available")
    indices = next(iter(stacks.values()))
    depth = len(indices)
    if min(indices) != 0 or max(indices) != depth - 1:
        raise ValueError("Decoder tensor indices must be contiguous from zero")
    if declared and declared[0] != depth:
        raise ValueError("Configured depth disagrees with decoder tensor indices")
    return depth


def decoder_stack(config, tensors):
    stacks = _stacks(config, tensors)
    if not stacks:
        raise ValueError("Missing decoder block tensors")
    return next(iter(stacks))


def _stacks(config, tensors):
    stacks = {}
    for name in tensors:
        match = _DECODER_TENSOR.match(name)
        if match:
            stacks.setdefault(match[1], set()).add(int(match[2]))
    if "text_config" in config and "model.language_model.layers" in stacks:
        stacks = {"model.language_model.layers": stacks["model.language_model.layers"]}
    if len(stacks) > 1:
        raise ValueError("Ambiguous text decoder stacks")
    return stacks


_DECODER_TENSOR = re.compile(
    r"^(model[.]language_model[.]layers|language_model[.](?:model[.])?layers|model[.]layers|model[.]decoder[.]layers|transformer[.](?:h|blocks|layers)|gpt_neox[.]layers|decoder[.]layers|backbone[.]layers|model[.]blocks|blocks|layers)[.]([0-9]{1,9})[.]"
)


class Checkpoint:
    def __init__(self, root: Path):
        target = Path(root).expanduser()
        if (
            target.is_symlink()
            or getattr(target.lstat(), "st_file_attributes", 0)
            & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise ValueError(
                "Expected a regular checkpoint file or directory, not a link"
            )
        self.path = target.resolve()
        self.single_file = self.path.is_file()
        if self.single_file:
            if self.path.suffix.lower() != ".safetensors":
                raise ValueError("Expected a .safetensors file or checkpoint directory")
            self.root = self.path.parent
        elif self.path.is_dir():
            self.root = self.path
        else:
            raise ValueError("Expected a regular file or checkpoint directory")
        self.tensors: dict[str, Tensor] = {}
        self._files = {}
        digest = hashlib.sha256()
        self._metadata_bytes = {}
        self.config = {} if self.single_file else self._metadata("config.json", digest)
        text = self.config.get("text_config") or self.config
        if not isinstance(text, dict):
            raise TypeError("Invalid text_config")
        quant = (
            self.config.get("quantization_config")
            or text.get("quantization_config")
            or {}
        )
        if not isinstance(quant, dict):
            raise TypeError("Invalid quantization_config")
        self.block = quant.get("weight_block_size")
        mapping = None
        if self.single_file:
            names = [self.path.name]
        elif (self.root / "model.safetensors.index.json").exists():
            index = self._metadata("model.safetensors.index.json", digest)
            mapping = index.get("weight_map")
            if (
                not isinstance(mapping, dict)
                or not mapping
                or not all(isinstance(f, str) for f in mapping.values())
            ):
                raise ValueError("Invalid SafeTensors weight_map")
            names = sorted(set(mapping.values()))
        else:
            names = sorted(p.name for p in self.root.glob("*.safetensors"))
        if not names or len(names) > 4096:
            raise ValueError("Expected 1 to 4096 SafeTensors shards")
        layout = digest.copy()
        budget = 128 << 20
        for name in names:
            if not name.lower().endswith(".safetensors"):
                raise ValueError("Expected a .safetensors filename")
            with self._path(name).open("rb") as stream:
                stamp = self._stamp(stream)
                self._files[name] = stamp
                n = int.from_bytes(stream.read(8), "little")
                if not 0 < n <= min(MAX_HEADER, budget, stamp[0] - 8):
                    raise ValueError(f"Bad or oversized SafeTensors header in {name}")
                budget -= n
                header = stream.read(n)
                if len(header) != n or self._stamp(stream) != stamp:
                    raise ValueError("Checkpoint changed while reading the header")
                digest.update(json.dumps([name, stamp, n]).encode())
                digest.update(header)
                layout.update(json.dumps([name, (stamp[0], 0), n]).encode())
                layout.update(header)
                self._register(name, _object(header), 8 + n, stamp[0], mapping)
        if mapping is not None and len(mapping) != len(self.tensors):
            raise ValueError("Missing tensors listed in weight_map")
        self.identity = digest.hexdigest()
        self.layout_identity = layout.hexdigest()
        dtype_elements = Counter()
        dtype_bytes = Counter()
        for tensor in self.tensors.values():
            dtype_elements[tensor.dtype] += math.prod(tensor.shape)
            dtype_bytes[tensor.dtype] += tensor.nbytes
        try:
            depth = decoder_depth(self.config, self.tensors)
        except (TypeError, ValueError):
            depth = None
        self._summary = {
            "decoder_blocks": depth,
            "identity": self.identity,
            "layout_identity": self.layout_identity,
            "identity_scope": "metadata, shard names, sizes, mtimes and headers only",
            "model_type": text.get("model_type"),
            "architecture": {
                key: text[key]
                for key in (
                    "hidden_size",
                    "num_hidden_layers",
                    "num_experts",
                    "num_experts_per_tok",
                    "moe_intermediate_size",
                    "num_attention_heads",
                    "num_key_value_heads",
                    "shared_expert_intermediate_size",
                    "full_attention_interval",
                )
                if isinstance(text.get(key), int)
            },
            "quant_method": quant.get("quant_method"),
            "weight_block_size": self.block,
            "shards": len(names),
            "tensors": len(self.tensors),
            "stored_elements": sum(dtype_elements.values()),
            "tensor_bytes": sum(dtype_bytes.values()),
            "dtype_elements": dict(dtype_elements),
            "dtype_bytes": dict(dtype_bytes),
            "dtype_counts": dict(Counter(t.dtype for t in self.tensors.values())),
            "inferred_role_counts": dict(Counter(map(_role, self.tensors))),
        }

    def _path(self, name: str) -> Path:
        if not name or any(c in name for c in "/\\:\x00") or name in {".", ".."}:
            raise ValueError("Unsafe checkpoint filename")
        path = self.root / name
        if (
            path.is_symlink()
            or getattr(path.lstat(), "st_file_attributes", 0)
            & stat.FILE_ATTRIBUTE_REPARSE_POINT
            or path.resolve().parent != self.root
            or not path.is_file()
        ):
            raise ValueError(f"Expected regular checkpoint file: {name}")
        return path

    def _metadata(self, name, digest):
        if not (self.root / name).exists():
            return {}
        with self._path(name).open("rb") as stream:
            data = stream.read(MAX_HEADER + 1)
        if len(data) > MAX_HEADER:
            raise ValueError(f"Oversized {name}")
        digest.update(name.encode())
        digest.update(data)
        self._metadata_bytes[name] = hashlib.sha256(data).hexdigest()
        return _object(data)

    def _directory_metadata(self):
        hashes = dict(self._metadata_bytes)
        for name in ("config.json", "model.safetensors.index.json"):
            if name in hashes:
                with self._path(name).open("rb") as stream:
                    if (
                        hashlib.file_digest(stream, "sha256").hexdigest()
                        != hashes[name]
                    ):
                        raise ValueError("Metadata changed. Reopen before hashing.")
            elif (self.root / name).exists():
                raise ValueError("Metadata added. Reopen before hashing.")
        if "model.safetensors.index.json" not in hashes and {
            p.name for p in self.root.glob("*.safetensors")
        } != set(self._files):
            raise ValueError("Shard list changed. Reopen before hashing.")
        return hashes

    def content_digest(self):
        """Hash one file directly or a directory's canonical manifest of file digests."""
        hashes = {} if self.single_file else self._directory_metadata()
        for name, expected in self._files.items():
            with self._path(name).open("rb") as stream:
                if self._stamp(stream) != expected:
                    raise ValueError("Shard changed. Reopen before hashing.")
                hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
                if self._stamp(stream) != expected:
                    raise ValueError("Shard changed while hashing.")
        if self.single_file:
            return {
                "identity": self.identity,
                "content_sha256": hashes[self.path.name],
                "files": 1,
                "scope": "SHA-256 of the selected SafeTensors file bytes",
            }
        manifest = json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode(
            "ascii"
        )
        return {
            "identity": self.identity,
            "content_sha256": hashlib.sha256(manifest).hexdigest(),
            "files": len(hashes),
            "scope": "SHA-256 of compact sorted ASCII JSON mapping configured filenames to file SHA-256 hex digests",
        }

    @staticmethod
    def _stamp(stream):
        st = os.fstat(stream.fileno())
        return st.st_size, st.st_mtime_ns

    def _register(self, file, header, base, size, mapping):
        meta = header.pop("__metadata__", {})
        if not isinstance(meta, dict) or not all(
            isinstance(v, str) for v in meta.values()
        ):
            raise ValueError("Invalid SafeTensors metadata")
        intervals = []
        for name, spec in header.items():
            if name in self.tensors or (
                mapping is not None and mapping.get(name) != file
            ):
                raise ValueError(f"Duplicate tensor or weight_map mismatch: {name}")
            if not isinstance(spec, dict):
                raise TypeError(f"Bad tensor header: {name}")
            shape, dtype, offsets = (
                spec.get(k) for k in ("shape", "dtype", "data_offsets")
            )
            if (
                not isinstance(shape, list)
                or len(shape) > 32
                or not all(type(n) is int and 0 <= n < 2**63 for n in shape)
                or not isinstance(dtype, str)
                or dtype not in _DTYPES
                or not _pair(offsets)
            ):
                raise ValueError(
                    f"Bad shape, unsupported dtype or invalid offsets: {name}"
                )
            first, last = offsets
            if last - first != math.prod(shape) * np.dtype(_DTYPES[dtype]).itemsize:
                raise ValueError(f"Wrong byte length: {name}")
            intervals.append((first, last))
            self.tensors[name] = Tensor(
                file, tuple(shape), dtype, base + first, last - first
            )
        end = 0
        for first, last in sorted(intervals):
            if first != end:
                raise ValueError(f"Overlapping or non-contiguous data in {file}")
            end = last
        if base + end != size:
            raise ValueError(f"Invalid shard length: {file}")

    def summary(self) -> dict:
        return self._summary.copy()

    def inventory(self, query: str = "", offset: int = 0, limit: int = 50) -> dict:
        if offset < 0 or not 1 <= limit <= 100:
            raise ValueError("Expected offset >= 0 and 1 <= limit <= 100")
        query = query.casefold()
        names = sorted(n for n in self.tensors if query in n.casefold())
        items = []
        for name in names[offset : offset + limit]:
            t = self.tensors[name]
            layer = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
            items.append(
                {
                    "name": name,
                    "shape": list(t.shape),
                    "rank": len(t.shape),
                    "elements": math.prod(t.shape),
                    "dtype": t.dtype,
                    "role": _role(name),
                    "layer": int(layer[1]) if layer else None,
                    "file": t.file,
                    "offset": t.offset,
                    "nbytes": t.nbytes,
                }
            )
        end = offset + len(items)
        return {
            "total": len(names),
            "items": items,
            "offset": offset,
            "next_offset": end if end < len(names) else None,
        }

    def _slice(self, t, selection):
        with self._path(t.file).open("rb") as stream:
            if self._stamp(stream) != self._files[t.file]:
                raise ValueError("Checkpoint changed. Reopen before reading.")
            mapped = np.memmap(
                stream, dtype=_DTYPES[t.dtype], mode="r", offset=t.offset, shape=t.shape
            )
            return np.array(mapped[selection], copy=True)

    def region(self, name: str, bounds: list[list[int]] | None = None) -> np.ndarray:
        """Copy stored values without decoding scales or assuming axis semantics.

        Supply one half-open [start, stop] pair per axis, or omit bounds for
        the whole tensor. Singleton axes are preserved. Scalars take [].
        """
        tensor = self.tensors.get(name)
        if tensor is None:
            raise ValueError(f"Unknown tensor: {name}")
        if bounds is None:
            spans = tuple(slice(0, size) for size in tensor.shape)
        else:
            if (
                not isinstance(bounds, list)
                or len(bounds) != len(tensor.shape)
                or not all(_pair(pair) for pair in bounds)
            ):
                raise ValueError("Expected one [start, stop] pair per tensor axis")
            spans = tuple(
                _selection(pair, size) for pair, size in zip(bounds, tensor.shape)
            )
        _check_size(spans)
        return self._slice(tensor, spans)

    def read(
        self,
        name: str,
        expert: int | None = None,
        rows: list[int] | None = None,
        cols: list[int] | None = None,
        raw: bool = False,
        decode: Decode | None = None,
    ) -> np.ndarray:
        """Select a scalar, vector or matrix, optionally within an expert stack."""
        t = self.tensors.get(name)
        if t is None:
            raise ValueError(f"Unknown tensor: {name}")
        prefix = ()
        if len(t.shape) == 3:
            if type(expert) is not int or not 0 <= expert < t.shape[0]:
                raise ValueError("Select one valid expert from axis 0")
            prefix = (expert,)
        elif expert is not None or len(t.shape) > 3:
            raise ValueError("Expert selection requires a rank-3 tensor")
        shape = t.shape[len(prefix) :]
        if (len(shape) < 2 and cols is not None) or (not shape and rows is not None):
            raise ValueError("Bounds supplied for an absent dimension")
        spans = tuple(_selection(b, n) for b, n in zip((rows, cols), shape))
        _check_size(spans)
        if decode is not None and not raw:
            return decode_matrix(
                self, name, self._slice(t, prefix + spans), decode, expert, rows, cols
            )
        if not raw and t.dtype.startswith(("I", "U", "BOOL")):
            raise ValueError(
                "Use decode for unpacked integer weights or raw=True for stored codes"
            )
        values = self._slice(t, prefix + spans)
        if raw:
            return values
        values = values.astype(
            np.float64 if t.dtype == "F64" else np.float32, copy=False
        )
        if t.dtype not in {"F8_E4M3", "F8_E5M2"}:
            return values
        scale = self.tensors.get(name + "_scale_inv")
        if (
            scale is None
            or len(shape) != 2
            or not _pair(self.block)
            or min(self.block) < 1
        ):
            raise ValueError(
                "FP8 needs a matching _scale_inv and weight_block_size or raw=True"
            )
        grid = tuple((n + b - 1) // b for n, b in zip(shape, self.block))
        if scale.shape != t.shape[:-2] + grid or scale.dtype not in {
            "F32",
            "F16",
            "BF16",
            "F8_E8M0",
        }:
            raise ValueError("Invalid inverse-scale grid or precision")
        ids = [np.arange(s.start, s.stop) // b for s, b in zip(spans, self.block)]
        region = tuple(slice(i[0], i[-1] + 1) for i in ids)
        scales = self._slice(scale, prefix + region).astype(np.float32)
        if not np.isfinite(scales).all() or (scales < 0).any():
            raise ValueError("Invalid FP8 scale")
        return values * scales[np.ix_(*(i - i[0] for i in ids))]
