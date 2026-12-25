"""Optional end-to-end checks against a resident Qwen4 model with unsharded PLE."""

import json

import pytest

from weightlab.checkpoint import Checkpoint

RECIPIENT = "(7 * 2) - 1 + 5"
DONOR = "(6 * 5) - 4 + 7"


@pytest.fixture(scope="module")
def swift(tmp_path_factory):
    torch = pytest.importorskip("torch")
    m = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    from safetensors.torch import save_file
    from tokenizers import Tokenizer, models, pre_tokenizers

    root = tmp_path_factory.mktemp("swift")
    vocab = ["[PAD]", "[EOS]", "[UNK]", *"0123456789()*-+ABCDEFGHIJKLMNOP"]
    tok = Tokenizer(
        models.WordLevel(dict(zip(vocab, range(len(vocab)))), unk_token="[UNK]")
    )
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(root / "tokenizer.json"))
    cfg = m.Qwen4MoeTextConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        num_hidden_layers=10,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        moe_intermediate_size=12,
        shared_expert_intermediate_size=12,
        num_experts_per_tok=2,
        num_experts=4,
        pad_token_id=0,
        eos_token_id=1,
        hc_count=3,
        hc_lowrank=8,
        ple_layer_ids=[1],
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=16,
        make_ngram_vocab_size_divisible_by=16,
        split_ngram_parts=2,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "mrope_section": [2, 1, 1],
        },
        indexer_head_dim=8,
        indexer_n_heads=2,
    )
    config = {"model_type": "qwen4_moe", "text_config": cfg.to_dict()}
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(13)
        model = m.Qwen4MoeTextModel(cfg).eval()
        head = torch.randn(len(vocab), cfg.hidden_size)
    weights = {"lm_head.weight": head}
    for key, value in model.state_dict().items():
        name = f"model.language_model.{key}"
        if name.endswith(".ngram_embedding.weight"):
            for i, part in enumerate(value.chunk(cfg.split_ngram_parts)):
                weights[f"{name[:-6]}shard_{i}.weight"] = part.clone()
        else:
            weights[name] = value
    save_file(weights, str(root / "model.safetensors"))
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv("WEIGHTLAB_OPTIONS", json.dumps({"device": "cpu", "threads": 1}))
            yield Checkpoint(root), tok, model, head
    finally:
        torch.set_num_threads(threads)


def test_fixed_projections_and_physical_batches(swift, tmp_path):
    from weightlab.intervention_engine import evaluate
    from weightlab.intervention_plan import InvariancePlan

    plan = InvariancePlan(
        prompt=RECIPIENT,
        neighbor=DONOR,
        suffix="5",
        batch_sizes=[1, 2, 3],
        expert_execution="fixed_64",
        atol=1e-4,
    )
    rows = []
    summary = evaluate(swift[0], tmp_path / "job", plan.operation, plan, rows.append)
    assert summary["execution_config"]["expert_execution"] == "fixed_64"
    assert rows[0]["checks"]["batch_size_1_vs_3"]["passed"]


def test_expert_rows_affect_fingerprints(swift, tmp_path):
    from weightlab.intervention_engine import evaluate
    from weightlab.intervention_plan import GenerationPlan

    def run(size, expected=None):
        plan = GenerationPlan(
            prompt=RECIPIENT,
            evaluation="next_token",
            expert_execution=f"fixed_{size}",
            expected_baseline_fingerprint=expected,
        )
        return evaluate(
            swift[0], tmp_path / "job", plan.operation, plan, lambda row: None
        )

    small = run(32)
    large = run(128)
    assert small["execution_config"]["expert_execution"] == "fixed_32"
    assert small["execution_fingerprint"] != large["execution_fingerprint"]
    with pytest.raises(ValueError, match="Incompatible baseline"):
        run(128, small["baseline_fingerprint"])


def test_streamed_logits_against_native(swift):
    import torch

    from weightlab.swift_prefill import m, setup

    cp, tok, model, head = swift
    with torch.inference_mode():
        shards, cfg, _ = setup(cp)
        ids = torch.tensor([tok.encode(prompt).ids for prompt in (RECIPIENT, DONOR)])
        rope = m.Qwen4MoeTextRotaryEmbedding(cfg)
        hidden = shards.initial(ids)
        for i in range(cfg.num_hidden_layers):
            hidden, _, _ = shards.forward(
                shards.layer(cfg, i), rope, hidden, ids, False
            )
        scores = shards.head(cfg, list(range(cfg.vocab_size)))(hidden)
        reference = model(ids, use_cache=False).last_hidden_state @ head.T
        torch.testing.assert_close(scores, reference, rtol=1e-5, atol=1e-6)


def native_greedy(swift, prompt, component=None):
    import torch

    _, tok, model, head = swift
    ids = tok.encode(prompt).ids
    generated = []
    margins = []
    with torch.inference_mode():
        for _ in range(2):
            inputs = [ids + generated]
            if component:
                other = DONOR if prompt == RECIPIENT else RECIPIENT
                inputs.append(tok.encode(other).ids + generated)

            def transplant(module, args, output):
                tensor = output[0] if isinstance(output, tuple) else output
                updated = tensor.clone().reshape(2, -1, tensor.size(-1))
                cols = slice(32, 48) if component == "residual_stream" else slice(None)
                updated[0, 4, cols] = updated[1, 4, cols]
                updated = updated.reshape_as(tensor)
                return (updated, *output[1:]) if isinstance(output, tuple) else updated

            layer = {
                "residual_stream": model.layers[9],
                "routed_expert": model.layers[2].mlp.experts,
                "shared_expert": model.layers[2].mlp.shared_expert,
                "attention": model.layers[3].self_attn,
            }.get(component)
            handle = (
                layer.register_forward_hook(transplant) if layer is not None else None
            )
            try:
                hidden = model(torch.tensor(inputs), use_cache=False).last_hidden_state
            finally:
                if handle is not None:
                    handle.remove()
            logits = hidden[0, -1] @ head.T
            a, b = logits.topk(2).values.tolist()
            margins.append(a - b)
            generated.append(int(logits.argmax()))
            if generated[-1] == model.config.eos_token_id:
                break
    return generated, margins


@pytest.mark.parametrize(
    ("component", "block"),
    [
        ("residual_stream", 9),
        ("attention", 3),
        ("recurrent_state", 1),
        ("routed_expert", 2),
        ("shared_expert", 2),
    ],
)
def test_swift_interventions(swift, component, block, tmp_path):
    from weightlab.intervention_engine import evaluate
    from weightlab.intervention_plan import PatchPlan

    cp, *_ = swift
    args = {
        "operation": "activation_patch_replay",
        "recipient": RECIPIENT,
        "donor": DONOR,
        "block": block,
        "component": component,
        "position": "closing_parenthesis",
        "intervention": "replace",
        "controls": ["identity", "random_norm", "reverse"],
        "evaluation": "full_generation",
        "max_new_tokens": 2,
        "persistent": False,
    }
    if component == "residual_stream":
        args["stream"] = 2
    rows = []
    output = tmp_path / "report"
    before = cp.content_digest()
    evaluate(cp, output, args["operation"], PatchPlan.model_validate(args), rows.append)
    assert not output.exists()
    assert before == Checkpoint(cp.root).content_digest()
    (row,) = rows
    runs = row["runs"]
    assert {
        "baseline",
        "edited",
        "identity",
        "random_norm",
        "reverse",
        "donor",
    } <= runs.keys()
    for name, prompt in (
        ("baseline", RECIPIENT),
        ("donor", DONOR),
        ("identity", RECIPIENT),
    ):
        ids, margins = native_greedy(swift, prompt)
        assert runs[name]["token_ids"] == ids
        assert runs[name]["margins"] == pytest.approx(margins, abs=2e-5)
    assert runs["identity"]["margins"] == runs["baseline"]["margins"]
    edit = runs["edited"]["edits"][0]
    assert edit["block"] == block
    assert edit["delta_l2"] > 0
    assert runs["random_norm"]["edits"][0]["delta_l2"] == pytest.approx(
        edit["delta_l2"], rel=1e-4, abs=1e-8
    )
    if component != "recurrent_state":
        for name, prompt in (("edited", RECIPIENT), ("reverse", DONOR)):
            ids, margins = native_greedy(swift, prompt, component)
            assert runs[name]["token_ids"] == ids
            assert runs[name]["margins"] == pytest.approx(margins, abs=2e-5)
