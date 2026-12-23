"""Match a structural signature independently of optional inference packages."""

import os
import sys
from importlib.machinery import PathFinder


def _worker_spec(name):
    extra = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    return PathFinder.find_spec(name, [p for p in extra if p] + sys.path)


from pathlib import Path

from .checkpoint import decoder_depth, decoder_stack


def adapter(cp):
    family = cp.config.get("model_type")
    if not isinstance(family, str) or not family or cp.config.get("is_encoder_decoder"):
        raise ValueError("Expected a local causal LM config.json with model_type")
    depth = decoder_depth(cp.config, cp.tensors)
    stack = decoder_stack(cp.config, cp.tensors)
    text = cp.config.get("text_config", cp.config)
    if cp.config.get("quantization_config") or text.get("quantization_config"):
        raise ValueError("Forward jobs require floating weights without quantization")
    if (
        family == "qwen4_moe"
        and stack == "model.language_model.layers"
        and text.get("ple_layer_ids")
    ):
        ids = text["ple_layer_ids"]
        if not isinstance(ids, list) or any(
            type(i) is not int or not 1 <= i <= depth for i in ids
        ):
            raise ValueError("Invalid PLE block numbers in text_config")
        embedding = cp.tensors.get("model.language_model.embed_tokens.weight")
        head = cp.tensors.get("lm_head.weight")
        if (
            embedding is None
            or head is None
            or len(embedding.shape) != 2
            or embedding.shape != head.shape
            or embedding.shape != (text.get("vocab_size"), text.get("hidden_size"))
        ):
            raise ValueError(
                "Expected matching streamed input embedding and output head shapes"
            )
        for i in ids:
            prefix = f"{stack}.{i - 1}.ple.ple_embedding.ngram_embedding.shard_"
            if not any(
                k.startswith(prefix) and k.endswith(".weight") and len(t.shape) == 2
                for k, t in cp.tensors.items()
            ):
                raise ValueError(f"Missing matrix shards for PLE block {i - 1}")
        return "qwen4_stream", stack, depth
    if family in {"bert", "roberta", "vit", "clip", "wav2vec2", "albert", "distilbert"}:
        raise ValueError("Forward studies require a causal language model")
    if not any(
        k.startswith(stack + ".")
        and len(t.shape) >= 2
        and t.dtype in {"BF16", "F16", "F32", "F64"}
        for k, t in cp.tensors.items()
    ):
        raise ValueError("Missing floating-point decoder matrices")
    return "transformers", stack, depth


def runtime_requirements(cp, backend):
    """Cheap preflight only. Worker validates actual imports, tokenizer and loading."""
    missing = []
    for package in ("torch", "transformers", "tokenizers"):
        if _worker_spec(package) is None:
            missing.append(package)
    if backend == "qwen4_stream" and "transformers" not in missing:
        roots = _worker_spec("transformers").submodule_search_locations or ()
        if not any(
            (Path(root) / "models/qwen4_moe/modeling_qwen4_moe.py").is_file()
            for root in roots
        ):
            missing.append("Transformers with Qwen4 MoE support")
    if getattr(cp, "single_file", False):
        missing.append("checkpoint directory with config.json and tokenizer")
        return missing
    if (cp.root / "adapter_config.json").exists():
        missing.append("standalone checkpoint without adapter redirects")
    choices = (
        ("tokenizer.json", "tokenizer-compat/tokenizer.json")
        if backend == "qwen4_stream"
        else (
            "tokenizer.json",
            "vocab.json",
            "vocab.txt",
            "tokenizer.model",
            "spiece.model",
            "sentencepiece.bpe.model",
        )
    )
    if not any(
        (cp.root / name).is_file()
        and (cp.root / name).resolve().is_relative_to(cp.root)
        for name in choices
    ):
        missing.append("local tokenizer files")
    return missing


def evaluate_study(root, output, kind, **settings):
    from .checkpoint import Checkpoint
    from .swift_settings import resolve

    cp = Checkpoint(root)
    if output.exists() or output.resolve().is_relative_to(cp.root):
        raise ValueError("Choose a fresh output outside the checkpoint")
    backend, _, depth = adapter(cp)
    opts = resolve(depth, backend, settings)
    if backend == "transformers":
        from .model_runtime import Runtime
        from .model_studies import evaluate

        result = evaluate(Runtime(cp, opts), kind, output)
    else:
        if kind == "contextual":
            from .swift_prefill import evaluate
        elif kind == "confirm":
            from .confirm_gpu import evaluate
        elif kind == "reliability":
            from .reliability_gpu import evaluate
        else:
            raise ValueError("Unknown study")
        result = evaluate(root, output, options=opts)
    if Checkpoint(root).identity != cp.identity:
        raise ValueError("Checkpoint changed during study")
    return result
