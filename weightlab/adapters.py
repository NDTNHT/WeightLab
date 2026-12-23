"""Decide eligibility from local checkpoint metadata without importing torch."""

from .checkpoint import decoder_depth, decoder_stack


def adapter(cp):
    depth = decoder_depth(cp.config, cp.tensors)
    stack = decoder_stack(cp.config, cp.tensors)
    text = cp.config.get("text_config", cp.config)
    family = cp.config.get("model_type")
    if not family or cp.config.get("is_encoder_decoder"):
        raise ValueError("Expected a local causal LM config with model_type")
    if cp.config.get("quantization_config") or text.get("quantization_config"):
        raise ValueError(
            "Quantized checkpoints support inspection. Forward jobs require floating weights."
        )
    if (
        family == "qwen4_moe"
        and stack == "model.language_model.layers"
        and text.get("ple_layer_ids")
    ):
        return "qwen4_stream", stack, depth
    if family in {"bert", "roberta", "vit", "clip", "wav2vec2", "albert", "distilbert"}:
        raise ValueError("Forward studies require a causal language model")
    if (
        not any(
            t.file in {"model.safetensors", "model-00001-of-00001.safetensors"}
            for t in cp.tensors.values()
        )
        and not (cp.root / "model.safetensors.index.json").is_file()
    ):
        raise ValueError("Expected model.safetensors or its local shard index")
    return "transformers", stack, depth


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
