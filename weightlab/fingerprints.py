"""Stable identities for the effective inference path and selected tensor bytes."""

import hashlib
import json
import os

import tokenizers
import torch
import transformers


def digest(data):
    return hashlib.sha256(
        json.dumps(
            data, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def tensor_hash(x):
    data = x.detach().cpu().contiguous()
    h = hashlib.sha256(json.dumps([str(data.dtype), list(data.shape)]).encode())
    h.update(data.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def describe(dec):
    plan = dec.plan
    swift = dec.backend == "qwen4_stream"
    tok = dec.tok if swift else getattr(dec.tok, "backend_tokenizer", None)
    vocab = tok.to_str() if tok is not None else dec.tok.get_vocab()
    dtype = (
        (
            dec.shards.dtype
            or dec.shards.get("model.language_model.embed_tokens.weight").dtype
        )
        if swift
        else dec.hf.model.dtype
    )
    cfg = {
        "version": 1,
        "checkpoint": dec.cp.identity,
        "backend": dec.backend,
        "device": str(dec.device),
        "hardware": torch.cuda.get_device_name(dec.device)
        if dec.device.type == "cuda"
        else torch.backends.cpu.get_cpu_capability(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "tokenizers": tokenizers.__version__,
        "cuda": torch.version.cuda,
        "threads": torch.get_num_threads(),
        "dtype": str(dtype),
        "seed": plan.seed,
        "precision": torch.get_float32_matmul_precision(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "cublas": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "attention": "eager",
        "recurrent_blocks": sorted(
            i for i, c in dec.components.items() if "recurrent_state" in c
        ),
        "expert_execution": plan.expert_execution,
        "tokenizer_sha256": digest(vocab),
        "width": dec.width,
        "batch_size": getattr(plan, "batch_size", 2),
        "batch_sizes": getattr(plan, "batch_sizes", None),
        "evaluation": getattr(plan, "evaluation", "invariance"),
        "steps": getattr(plan, "steps", 1),
        "generation": dec.generation.report,
    }
    return {
        "execution_config": cfg,
        "execution_fingerprint": digest(cfg),
        "intervention_fingerprint": digest(
            [
                [s.model_dump() for s in dec.sites],
                [w.model_dump() for w in plan.weights],
                [c.model_dump() for c in getattr(plan, "candidates", [])],
            ]
        ),
    }
