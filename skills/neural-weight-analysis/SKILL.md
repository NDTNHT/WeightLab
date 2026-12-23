---
name: neural-weight-analysis
description: Use WeightLab MCP to inspect SafeTensors weights and raw bytes, compare checkpoint layers or FP8 and integer quantization, analyze matrix spectra, activations and MoE routing, replay SwiGLU experts, or preview and verify local weight edits.
---

# Raw neural weight analysis

Answer the user's research question at the narrowest scope that supports it. For inspection, leave weights and evidence records unchanged. A preview ends with the budget report. Persist a patch, finding, manifest or outcome set only when the user requests that specific save.

## Establish the selection

When available, call `model_list` and select the intended registered name with `model_select`. Selection is session-wide. Recheck checkpoint identity and `job_catalog` after switching. Use the detected decoder stack, actual layer range and supported options. Generic contextual studies capture block inputs. Only genuine router inputs are suitable for routed functional replay.

For weight measurements, use `checkpoint_summary` and filter `tensor_inventory` by `query`. Confirm the exact name, shape, dtype, file and byte offset. Check the source and identity of each checkpoint. Inferred roles are hints. Verify axis order, fused projection boundaries and expert layout against the model definition when interpreting them.

- For stored bytes, call `inspect_region` with `{"region":{"name":"model.layers.0.mlp.gate.weight","bounds":[[1,2],[2,3]]}}`. Use one zero-based half-open range per axis. This selects row 1, column 2.
- For decoded values, call `matrix_stats` with `{"matrix":{"name":"model.layers.0.mlp.gate.weight","rows":[1,2],"cols":[2,3]}}`. Matrix results and edit indices are slice-relative. Add the slice starts to report original coordinates. Use `expert` only for a verified expert-first rank-three stack.

Replace example names and bounds with inventory results. Keep direct selections within 4,000,000 elements. Preview pagination changes the displayed entries only. Use whole-tensor tools when a slice would change the question.

## Choose a measurement

Read the linked guide for the task at hand. Examples show complete tool arguments.

| Research question | Start with | Guide |
|---|---|---|
| Which stored bits differ? | `inspect_region`, `compare_tensor_storage` | [Storage](references/storage.md) |
| Is the distribution unusual? | `matrix_stats` for a slice, `tensor_statistics` for the whole tensor | [Distributions](references/storage.md) |
| Which layers changed? How do their directions compare? | `compare_layers`, `compare_matrices` | [Checkpoint alignment](references/matrix-analysis.md) |
| How concentrated is the spectrum? | `matrix_spectrum` or `randomized_spectrum` | [Spectral analysis](references/matrix-analysis.md) |
| Where is quantization error largest? | `quantization_error` with an aligned reference | [Quantization](references/quantization.md) |
| What changes in activations, routing or an isolated expert? | `analyze_capture`, `activation_contrast`, `routing_summary`, `expert_replay` | [Functional analysis](references/functional-analysis.md) |
| What would a local edit change? | `propose_patch` with explicit limits and `persist=false` | [Experiments](references/experiments.md) |
| How do saved findings compare? | `search_evidence`, `read_record`, `compare_records` | [Records](references/experiments.md) |
| Do the measurements support a behavioral claim? | Check matched outcomes and available evaluation tools | [Interpretation](references/interpretation.md) |
| Does the choice follow a label, position or semantic answer? | `answer_position_bias`, `decision_boundary_sensitivity` | [Decisions](references/decisions.md) |
| Where do matched representations and margins diverge? | `representation_invariance`, `layerwise_semantic_margin` | [Tracing](references/tracing.md) |
| Does restoring a component or changing expert strength help? | `counterfactual_patch`, `expert_causal_contribution` | [Interventions](references/causal.md) |
| Is an edit unusual among comparable perturbations? | `random_control_distribution` | [Controls](references/controls.md) |
| Does the answer survive removing choice labels? | `semantic_answer_consistency` | [Semantic grading](references/semantic.md) |

The last five rows require --evaluation. For local hidden states, use `capture_representation_invariance` or `capture_layerwise_semantic_margin` with --captures rather than sending arrays. For a requested tracked evaluation use [manifest and outcome records](references/manifests.md): `save_manifest` before evaluation, `save_outcomes` with that exact ID and `export_experiment` with both IDs. These tools require --evaluation. Example JSON is keyed by tool name; pass its value as arguments. Preserve the item-to-answer mapping through each prompt variant, and test proposed mechanisms with matched controls before drawing causal conclusions.

## Report the result

Give the measurement, its scope and the uncertainty that could change the conclusion. Identify the checkpoint, selector, representation, precision and method needed to reproduce it. Distinguish stored bytes, decoded values and mixed-precision overlays. Say which pages or slices were examined and disclose excluded data and approximations. Weight differences alone cannot establish model quality.

If a required tool, reference or observation is unavailable, state which conclusion remains open. Report any independent measurements that still answer part of the question. Keep benchmark evaluation optional and tied to an explicit downstream objective.
