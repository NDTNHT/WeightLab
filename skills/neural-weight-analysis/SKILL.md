---
name: neural-weight-analysis
description: Use WeightLab MCP to inspect SafeTensors weights and raw bytes, compare checkpoint layers or FP8 and integer quantization, analyze matrix spectra, activations and MoE routing, replay SwiGLU experts, or preview and verify local weight edits.
---

# Raw neural weight analysis

Answer the user's research question at the narrowest scope that supports it. For inspection, leave weights and evidence records unchanged. A preview ends with the budget report. Persist a patch, finding, manifest or outcome set only when the user requests that specific save.

## Establish the selection

Pass the absolute local `target_path` on each checkpoint, record or experiment request. Use the path that answers the user's question. A directory includes its shards and available metadata. A single `.safetensors` file isolates its tensors from neighboring files. Use `reference_path` for a second checkpoint and `captures_path` for saved observations, both at the top level. Paths apply only to that call. To switch inputs, change the path on the next call. Standalone metrics can use supplied observations directly.

For weight measurements, use `checkpoint_summary` and filter `tensor_inventory` by `query`. Confirm the exact name, shape, dtype, file and byte offset. Check the source and identity of each checkpoint. Inferred roles are hints. Verify axis order, fused projection boundaries and expert layout against the model definition when interpreting them.

- For stored bytes, call `inspect_region` with `{"target_path":"/data/demo-model","region":{"name":"model.layers.0.mlp.gate.weight","bounds":[[1,2],[2,3]]}}`. Use one zero-based half-open range per axis. This selects row 1, column 2.
- For decoded values, call `matrix_stats` with `{"target_path":"/data/demo-model","matrix":{"name":"model.layers.0.mlp.gate.weight","rows":[1,2],"cols":[2,3]}}`. Matrix results and edit indices are slice-relative. Add the slice starts to report original coordinates. Use `expert` only for a verified expert-first rank-three stack.

Replace example paths, names and bounds with inventory results. Keep direct selections within 4,000,000 elements. Preview pagination changes the displayed entries only. Use whole-tensor tools when a slice would change the question.

## Choose a measurement

Read the linked guide for the task at hand. For examples that omit paths, add the relevant top-level paths before calling a tool. If examples are keyed by tool name, use its inner object as the arguments.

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

For local hidden states, call `capture_representation_invariance` or `capture_layerwise_semantic_margin` with `captures_path`. For a requested tracked evaluation, follow [manifest and outcome records](references/manifests.md). Use the same `target_path` for `save_manifest`, `save_outcomes` and `export_experiment`. Preserve the item-to-answer mapping through each prompt variant and test proposed mechanisms with matched controls.

## Check runtime requirements

Call `job_catalog` for the intended target. Choose parameters from the actual tensor layout and the experimental question. Specify intervention indices, scaling factors and observation layers explicitly. Use `block_replay` with a `plan` or `job_start` with `kind` and `options`. Poll `job_status` by `job_id`. Jobs may write reports and captures. Use them only for requested experiments. Generic contextual studies capture block inputs. Only genuine router inputs are suitable for routed functional replay.

For generation, check `execution_invariance_test` with `batch_sizes: [1,2,4]` at a fixed width. Streamed Qwen4 supports `expert_execution: "fixed_N"` for 1 to 4096 rows per routed projection, for example `fixed_32`, `fixed_64` or `fixed_128`. The default is `native`. Keep generation settings and ordered prompts fixed and pass the previous `baseline_fingerprint` as `expected_baseline_fingerprint` on a repeat. Inspect `progress_detail` and page through `result.rows`. For independent zeroing trials use `generate_with_interventions` with a plan such as `{"prompt":"two","evaluation":"next_token","candidates":[{"name":"remove","weights":[{"block":0,"tensor":"mlp.c_proj.weight","bounds":[[0,4],[0,8]],"operation":"delete"}]}]}` after verifying the tensor and bounds. Review both the baseline and edited answers.

When `supported` is false, inspect `unsupported_reason` and `missing_requirements`. Continue with independent format-only measurements. Do not infer a failed hypothesis from an unavailable experiment.

## Report the result

Give the measurement, its scope and the uncertainty that could change the conclusion. Identify the checkpoint, selector, representation, precision and method needed to reproduce it. Distinguish stored bytes, decoded values and mixed-precision overlays. Say which pages or slices were examined and disclose excluded data and approximations. Weight differences alone cannot establish model quality.

If a required tool, reference or observation is unavailable, state which conclusion remains open. Report any independent measurements that still answer part of the question. Keep benchmark evaluation optional and tied to an explicit downstream objective.
