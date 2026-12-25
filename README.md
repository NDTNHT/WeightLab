# WeightLab

[![CI and release](https://github.com/NDTNHT/WeightLab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/NDTNHT/WeightLab/actions/workflows/ci.yml)

WeightLab gives AI agents a way to inspect raw [SafeTensors](https://huggingface.co/docs/safetensors/) weights, compare checkpoints and preview edits. Start it once and pass a local directory or individual SafeTensors file on each request. Inspection runs locally on CPU through a [Model Context Protocol](https://modelcontextprotocol.io/) (MCP) server. The companion [agent skill](skills/neural-weight-analysis/SKILL.md) explains how to choose a measurement and interpret the result.

You can trace a single parameter to its bytes on disk, find the blocks with the largest quantization error, or ask how a change to one expert affects its output on supplied inputs. **Checkpoint files stay read-only.** A saved edit is a recipe that WeightLab can replay against the original weights.

[Quick start](#quick-start) · [Connect Codex](#connect-codex) · [Preview an edit](#preview-an-edit) · [Use your own checkpoint](#use-your-own-checkpoint) · [Tool guide](#tool-guide) · [Run experiments](#run-experiments-over-mcp)

## Quick start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and use Python 3.11 or newer. The demo generates four synthetic mixture-of-experts (MoE) tensors. It needs no model download, GPU, PyTorch installation or MCP client.

```sh
git clone https://github.com/NDTNHT/WeightLab.git
cd WeightLab
uv sync --locked
uv run --locked python -m weightlab.demo demo-model --report
```

The last command creates a **new** directory and prints a JSON report. If `demo-model` already exists, reuse it for the steps below or choose a fresh directory for another report.

Look for `model.layers.0.mlp.gate.weight`, the 3 × 4 router matrix. The report connects a single stored value to the spectrum of the whole matrix.

| Measurement | Expected result |
| --- | --- |
| F32 value at row 1, column 2, counting from zero | `-1.6434813737869263` |
| Four bytes in storage order | `99 5d d2 bf` |
| Singular values, largest first | `2.28659`, `1.76238`, `0.51778` |
| Components needed to reach 95% of squared singular-value energy | 2 of 3 |

The first two components account for most of the matrix's energy. Whether a rank-two approximation would preserve routing decisions depends on the inputs and the margins between router scores.

## Connect Codex

Run **one** of the following blocks from the repository root with the [Codex CLI](https://developers.openai.com/codex/cli/) installed. Codex starts WeightLab over standard input and output (stdio). The server needs no checkpoint at startup. If upgrading an existing connection, replace its launch arguments once with the ones below. You can then change targets on any request without reconnecting.

**Windows PowerShell**

```powershell
$python = (Resolve-Path ".venv/Scripts/python.exe").Path
codex mcp add weightlab -- "$python" -I -B -m weightlab.server
codex mcp get weightlab
```

**Linux or macOS**

```sh
codex mcp add weightlab -- "$PWD/.venv/bin/python" -I -B -m weightlab.server
codex mcp get weightlab
```

Open a fresh Codex session and try this prompt.

> Use WeightLab on the absolute path of the demo-model directory in this workspace. Find `model.layers.0.mlp.gate.weight`. Read row 1, column 2 using zero-based indices. Report the shard, byte offset, dtype, hex bytes and value. Then compute the singular values of the full matrix. Save nothing.

To reproduce the byte lookup directly, pass these arguments to `inspect_region`. Replace `/data/demo-model` in the examples with your absolute path. Each range includes its start and excludes its end.

```json
{
  "target_path": "/data/demo-model",
  "region": {
    "name": "model.layers.0.mlp.gate.weight",
    "bounds": [[1, 2], [2, 3]]
  }
}
```

The first preview entry should contain `"hex_bytes": "995dd2bf"`. The file offset comes from the shard header and can vary between files.

<details>
<summary>Optional · Install the neural-weight-analysis skill</summary>

The server provides the tools. The skill adds instructions for choosing selectors, checking alignment and reporting uncertainty. Copy the [entire skill directory](skills/neural-weight-analysis), including its reference guides, into your personal skills folder. These commands preserve an existing installation.

**Windows PowerShell**

```powershell
$skills = Join-Path $HOME ".agents/skills"
$dest = Join-Path $skills "neural-weight-analysis"
New-Item -ItemType Directory -Force -Path $skills | Out-Null
if (Test-Path -LiteralPath $dest) { throw "Skill already exists" }
Copy-Item -LiteralPath "skills/neural-weight-analysis" -Destination $dest -Recurse
```

**Linux or macOS**

```sh
mkdir -p "$HOME/.agents/skills"
dest="$HOME/.agents/skills/neural-weight-analysis"
if [ -e "$dest" ] || [ -L "$dest" ]; then
  echo "Skill already exists"
else
  cp -R skills/neural-weight-analysis "$dest"
fi
```

Start a new session and invoke `$neural-weight-analysis` by name.

</details>

### Refresh WeightLab after an update

Let active jobs finish and save any results you need before restarting the MCP server. Job IDs and nonpersistent results belong to the connection that started them.

After updating the checkout or installed package, reconnect the WeightLab server in your MCP client. If Codex still shows an older tool list, restart Codex. Check that the server command uses the Python environment containing the updated package.

This version exposes **50 tools**. Look for `activation_patch_replay`, `generate_with_interventions` and `execution_invariance_test`. To verify support for [configurable expert rows](#choose-the-expert-row-count), inspect the input schema for `plan.expert_execution` on any of the three tools. Its description should mention `fixed_N`.

## Preview an edit

What happens if you reduce the second row of expert 0's gate projection by 2% and round the changed weights to FP16? Send this request to `propose_patch` on the demo.

```json
{
  "target_path": "/data/demo-model",
  "matrix": {
    "name": "model.layers.0.mlp.experts.gate_proj.weight",
    "expert": 0
  },
  "edit": {"operation": "row", "index": 1, "factor": 0.98},
  "precision": "fp16",
  "hypothesis": "Measure the effect of FP16 rounding on a 2% reduction in gate row 1.",
  "limits": {"relative_norm": 0.05, "max_abs": 0.1, "changed": 4},
  "persist": false
}
```

The demo changes **4 weights**. The largest absolute change is about `0.006685`. The Frobenius norm of the change is about **0.80%** of the original 6 × 4 projection's norm. The 2% factor applies to one row, while the relative norm covers the entire selected matrix.

WeightLab checks all three limits after rounding. A successful preview returns `"patch": null` and creates no record. If you want to save the experiment, repeat the request with `"persist": true`. Pass the returned ID to `verify_patch`, then add it as `patch` to the exact target selector for comparison or replay. Omit the ID to read the clean weights.

A recipe requires the original files. WeightLab does not export a merged checkpoint, change an inference server or train a model. See [experiments and records](skills/neural-weight-analysis/references/experiments.md) for supported edits, rounding and verification.

## Use your own checkpoint

Pass `target_path` at the top level of each weight or record request. These three calls can run in one session, in any order.

| Tool | Arguments |
| --- | --- |
| `checkpoint_summary` | `{"target_path":"/data/model-a"}` |
| `tensor_inventory` | `{"target_path":"/data/other/encoder.safetensors","limit":10}` |
| `compare_layers` | `{"target_path":"/data/model-a","reference_path":"/data/original","query":"mlp","by_layer":true,"limit":1}` |

A directory uses `model.safetensors.index.json` when present and otherwise discovers `*.safetensors`. A file selects just that file, ignoring adjacent metadata and other weights. Use a directory for whole-checkpoint comparisons and for forward jobs that need local configuration and tokenizer data. WeightLab reads headers first and maps weights on demand. Raw inspection, matrix analysis, patch recipes and records work without architecture code, a tokenizer or `config.json`. Some encoded values require explicit decoding information.

The agent can supply `reference_path` for paired comparisons and `captures_path` for saved observations. Neither carries over to the next request. Use `source` inside a tensor selector to distinguish the base and reference within a call.

For another stdio client, use the virtual environment's Python executable as the command.

```json
{
  "mcpServers": {
    "weightlab": {
      "command": "/absolute/path/WeightLab/.venv/bin/python",
      "args": ["-I", "-B", "-m", "weightlab.server"]
    }
  }
}
```

**Access and privacy.** Connect only trusted clients. Agents can choose local weights and captures accessible to the server account, launch compute jobs and read saved records. Tool results may reach the agent provider. Use OS permissions to restrict access. The optional `--db FILE` and `--jobs-dir DIR` arguments control where SQLite records and job artifacts are written. Choose private locations outside the inputs. Inspection and edit previews leave the database untouched.

### Compare two checkpoints

1. Call `checkpoint_summary` and `tensor_inventory` for each source. Verify model revision, vocabulary, axis order and expert order. Matching shapes alone cannot establish correspondence.
2. Run `compare_layers` with the paths and filters above. Follow `next_offset` and review skipped tensors before ranking layers across the checkpoint.
3. Use `compare_matrices` for a closer look. Set `"source":"reference"` **inside the reference selector**. Both selectors otherwise read from the base. Supply the same input rows to measure output drift.
4. For a known pre-quantization reference, use `quantization_error` to rank blocks by RMSE. Supply `block_size` if the checkpoint omits it. Record the grid and check for other changes such as fine-tuning or adapter merges.

<details>
<summary>Supported formats, precision and size limits</summary>

- **Stored values.** `inspect_region` works across arbitrary axes. `compare_tensor_storage` requires equal shapes and stored dtypes. Inspect scale tensors separately. Equal FP8 bytes can decode to different values.
- **Decoded values.** FP16, BF16, FP32 and FP64 work directly. FP8 E4M3FN and E5M2 use matching `_scale_inv` grids and `weight_block_size` or an explicit decoding rule. Unpacked 8-, 16- and 32-bit integers require `decode` with a verified scale and zero point. Bulk layer comparisons skip integers. Booleans and 64-bit integers support raw inspection only. GGUF and packed low-bit reconstruction are unsupported.
- **Edits.** Input decoding and output precision are independent. Explicit precision computes the edit in FP64 and rounds changed coordinates only. INT4 simulates unpacked codes. Check `rounded_back` for changes erased by rounding.
- **Selections.** Direct selections allow up to 4,000,000 elements. Paging changes the preview size only. Use `expert` for expert-first rank-three stacks. Matrix indices are relative to the selected slice.
- **Large matrices.** Exact SVD requires a short axis of at most 2,048 and a long axis of at most 65,536 within the selection limit. Use `randomized_spectrum` for approximate leading components and `tensor_statistics` for streamed distributions. Above 65,536 finite values, interior percentiles use a seeded sample.
- **Identity.** The fast checkpoint identity covers metadata, file information and headers. `checkpoint_digest` reads the full checkpoint for a content hash.

</details>

## Tool guide

All 50 tools are discoverable before opening any weights. Support for a particular operation depends on its inputs. Each guide includes request examples and checks for interpreting the results.

| Question | Start with | Guide |
| --- | --- | --- |
| Which bytes differ, and where? | `inspect_region`, `compare_tensor_storage`, `tensor_statistics` | [Storage](skills/neural-weight-analysis/references/storage.md) |
| Which layers or directions changed? | `compare_layers`, `compare_matrices`, `matrix_spectrum` | [Matrix analysis](skills/neural-weight-analysis/references/matrix-analysis.md) |
| Where is quantization error largest? | `quantization_error` | [Quantization](skills/neural-weight-analysis/references/quantization.md) |
| Did activations, routing or an expert's output change? | `analyze_capture`, `routing_summary`, `expert_replay` | [Functional analysis](skills/neural-weight-analysis/references/functional-analysis.md) |
| Can I reproduce a proposed change? | `propose_patch`, `verify_patch`, `compare_records` | [Experiments](skills/neural-weight-analysis/references/experiments.md) |
| Does a temporary edit change the answer? | `execution_invariance_test`, `activation_patch_replay`, `generate_with_interventions` | [Interventions](#generate-and-test-interventions) |
| Does a change improve outcomes? | `paired_evaluation` | [Interpretation](skills/neural-weight-analysis/references/interpretation.md) |

### From weights to behavior

To measure activation drift, use matched observations from the same module and token positions. The optional [PyTorch helpers](weightlab/runtime.py) capture outputs from an existing eager inference process. `activation_contrast` accepts paired observed and reference rows. `behavioral_contrast` requires success and failure labels. For routing, supply full normalized probabilities before top-k selection.

Weight differences alone cannot establish model quality. For `behavioral_contrast`, `paired_evaluation`, `expert_interaction` and `rank_candidates`, supply externally collected outcomes. Join results by unique item ID before passing score arrays in identical order. Reserve untouched examples for a final check after selecting a candidate.

### Behavioral diagnostics

The array-based diagnostics can operate on supplied observations alone. To analyze saved decoder traces, include `target_path` and `captures_path` on the call. Use `tensor_inventory` with `"source":"captures"` to identify exact names.

For live interventions, [patch_trial and expert_trial](skills/neural-weight-analysis/references/causal.md) collect matched rows inside a trusted PyTorch process. The MCP tools analyze those rows. A patch trial runs seven forwards, including an unrelated donor, an identity check and a reverse patch. An expert trial runs four forwards and requires verified routing for each item.

| Question | Tool | Example |
| --- | --- | --- |
| Does the choice follow a label, position or semantic answer? | `answer_position_bias`, `decision_boundary_sensitivity` | [Decisions](skills/neural-weight-analysis/references/decisions.md) |
| Where do matched representations and margins diverge? | `representation_invariance`, `layerwise_semantic_margin` | [Tracing](skills/neural-weight-analysis/references/tracing.md) |
| Does restoring a component or changing expert strength help? | `counterfactual_patch`, `expert_causal_contribution` | [Interventions](skills/neural-weight-analysis/references/causal.md) |
| Is an edit unusual among comparable perturbations? | `random_control_distribution` | [Controls](skills/neural-weight-analysis/references/controls.md) |
| Can I trace without sending hidden states in JSON? | `capture_representation_invariance`, `capture_layerwise_semantic_margin` with `captures_path` | [Tracing](skills/neural-weight-analysis/references/tracing.md) |
| Which evaluation produced these grades? | `save_manifest`, `save_outcomes`, `export_experiment` | [Experiment records](skills/neural-weight-analysis/references/manifests.md) |
| Does the answer survive removing choice labels? | `semantic_answer_consistency` | [Semantic grading](skills/neural-weight-analysis/references/semantic.md) |

Define the margin as the correct semantic candidate score minus the highest competing score. Map labels back to answers separately for each presentation. Keep the tokenizer, sequence scoring and normalization consistent. Compare matched questions, then confirm any selected intervention on new questions. Intermediate readouts are diagnostic. Check calibration separately.

To track a paired evaluation, save the plan before running it. Keep the returned `manifest_id` with the external results. Save one baseline and one edited correctness flag per planned item, then export the report using both record IDs. The two save tools write to the configured SQLite database. Export returns JSON to the client without writing a file. Use `paired_evaluation` instead for an unsaved analysis.

For custom trials, run model forwards and temporary hooks in your trusted inference process. For the built-in experiments below, WeightLab runs a local worker with remote model code disabled. It leaves checkpoint files unchanged. Obtain program results from an independent isolated verifier.

## Run experiments over MCP

Call `job_catalog` with the intended `target_path` before launching an experiment. Check each operation's requirements against that target. Supply intervention choices explicitly, including layer or block, expert when applicable, and scaling factor. Use the reported tensor names, dimensions and layer range. The catalog can check local prerequisites, while the worker verifies actual model loading and execution.

If an operation lacks a required input or runtime, check `supported` before interpreting a result. For example, a forward request on an isolated file may return a response like this.

```json
{
  "supported": false,
  "unsupported_reason": "Forward execution needs a checkpoint directory.",
  "missing_requirements": ["config.json", "local tokenizer"]
}
```

Continue with inspection or other supported measurements on the same connection. A missing runtime is not a negative experimental outcome.

- **Component probes.** `router`, `scan` and `functional` use compatible MoE tensor layouts. Derive routing fan-out from the checkpoint or supply a verified `top_k` where supported. Check expert order and actual routing exposure.
- **Forward execution.** Use a local floating-point causal LM directory with its configuration and tokenizer. Install compatible PyTorch and Transformers dependencies for the worker. WeightLab identifies adapters from model structure and metadata. The generic Transformers adapter loads the full model on one device with local files only and remote code disabled. Reserve memory for activations and logits. The Swift streamed adapter handles compatible Qwen4 MoE layouts with per-layer embeddings. It checks shard shapes and streams decoder blocks. Both adapters require suitable tokenization for the requested probe.
- **Study design.** `contextual` measures paired edits and records intermediate inputs. `confirm` screens interventions before held-out testing. `reliability` examines answer permutations, calibration and prediction consistency. Generic studies edit decoder residual updates. The streamed adapter edits router rows. Only real router inputs are suitable for `functional` replay via `capture_job_id`.
- **Lifecycle.** Keep the session open. Poll `job_status` with the returned `job_id`, use `job_list` to inspect recent work and `job_cancel` to stop a run. Reports and captures can persist on disk. Discard incomplete artifacts from cancelled or failed jobs.

### Generate and test interventions

| Goal | MCP tool | Where to look in a completed job |
| --- | --- | --- |
| Test whether copying an activation changes the answer | `activation_patch_replay` | Compare the edited run with the baseline and controls in `result.rows`. |
| Generate answers or [screen weight edits](#compare-temporary-deletions) | `generate_with_interventions` | Inspect `result.rows[].runs` and, for candidates, `result.summary.candidate_metrics`. |
| Check sensitivity to batch size, row order or neighboring prompts | `execution_invariance_test` | Inspect `result.rows[0].checks` for numerical differences. |

Replace the example paths with local checkpoint directories. Each JSON block below contains the arguments for the named tool. Use the returned `job_id` to [follow the run](#track-progress-and-read-results).

#### Choose the expert row count

All three tools default to `"expert_execution": "native"`. For **streamed Qwen4 MoE** checkpoints, set `plan.expert_execution` to `"fixed_N"` with any integer from **1 to 4096** in place of `N`. Examples include `fixed_32`, `fixed_64`, `fixed_96` and `fixed_128`.

| Plan field | What it controls |
| --- | --- |
| `expert_execution` | Rows per routed expert projection. With `fixed_96`, 120 tokens routed to one expert run in two calls of 96 rows each. The second call has 24 real rows and 72 padding rows. Padding is discarded. |
| `batch_size` | Number of prompt rows per physical batch for generation and patch replay. |
| `batch_sizes` | Physical batch sizes to compare in an invariance test. |

Larger expert row counts can increase memory use and padding work. Other operations can still introduce small numerical differences. Changing the row count also changes the execution fingerprint.

#### Test physical batch sizes

Call `execution_invariance_test` with a neighbor that tokenizes differently from the primary prompt. This example holds the expert row count at 96 and compares the same prompt at batch sizes 1, 2 and 4.

```json
{
  "target_path": "/data/qwen4",
  "plan": {
    "prompt": "(7 * 2) - 1 + 5",
    "neighbor": "(6 * 5) - 4 + 7",
    "suffix": " 5",
    "expert_execution": "fixed_96",
    "batch_sizes": [1, 2, 4],
    "atol": 0.000001
  }
}
```

The default `batch_sizes` is `[1, 2]`. Supply 2–8 distinct sizes from 1 through 32, including 1. The test holds sequence width constant and fills additional rows with the neighbor. Compare `batch_size_1_vs_2` and `batch_size_1_vs_4` in `result.rows[0].checks`. Inspect the first divergent block and maximum absolute hidden-state and logit differences. Tolerances default to zero. Choose them before running the study.

The remaining checks use two rows and cover order, neighboring prompts, an independently tokenized suffix, identity, isolation of the untouched row and restoration. By default the test suppresses the last prompt position at block 0. An edit with zero measured effect cannot establish isolation.

#### Patch activations

Call `activation_patch_replay` with the following arguments on a compatible floating-point Qwen4 MoE checkpoint. Block, stream and token indices start at zero.

```json
{
  "target_path": "/data/qwen4",
  "plan": {
    "operation": "activation_patch_replay",
    "recipient": "(7 * 2) - 1 + 5",
    "donor": "(6 * 5) - 4 + 7",
    "block": 9,
    "stream": 2,
    "component": "residual_stream",
    "position": "closing_parenthesis",
    "intervention": "replace",
    "controls": ["identity", "random_norm", "reverse"],
    "evaluation": "full_generation",
    "persistent": false
  }
}
```

The engine replays the complete prefix at each greedy step with fixed right padding. It uses raw prompts without adding chat templates or special tokens. The default limit is 32 generated tokens or EOS. Set `evaluation` to `next_token` for one step. Reserve width for the longest prompt plus all but the last generated token. Increase `WEIGHTLAB_OPTIONS.max_length` within model limits when necessary. Streamed inference reloads blocks for each forward and can be expensive.

Use a token index, a negative offset from the end, `last`, or `closing_parenthesis` (token containing the final closing parenthesis). Override `donor_position` for unaligned prompts. Select one residual stream or omit `stream` for the full block output. Attention selects the attention module output. Streamed Qwen4 also supports the aggregate routed expert output, shared expert before gating, and post-update recurrent state before the query read in linear attention. Recurrent experiments use the sequential FP32 kernel in every condition.

For multiple sites, put site objects in `interventions` and omit top-level site fields. Each site can replace, suppress to zero or interpolate with `strength` from 0 to 1. Optional `basis` rows span the subspace for the edit. Identity copies the current activation, random_norm uses a seeded random direction scaled to the measured edit norm before dtype rounding, and reverse swaps recipient and donor. For multiple pairs use `dataset` containing recipient and donor objects.

#### Generate with edits and stop IDs

Call `generate_with_interventions` with a single `prompt`, a list of `prompts`, or a `dataset` of objects containing a prompt and optional donor. Omit edits for a baseline alone.

This GPT-2 example combines activation suppression and a temporary weight change. After the first token, a newline (token 198 in the standard GPT-2 tokenizer) can end generation alongside EOS. Verify token IDs and block-relative tensor names against your checkpoint.

```json
{
  "target_path": "/data/gpt2",
  "plan": {
    "prompts": [
      "two plus five",
      "six plus one"
    ],
    "batch_size": 2,
    "max_new_tokens": 8,
    "interventions": [
      {
        "block": 0,
        "component": "attention",
        "intervention": "suppress"
      }
    ],
    "weights": [
      {
        "block": 1,
        "tensor": "mlp.c_proj.weight",
        "operation": "scale",
        "value": 0.9
      }
    ],
    "min_new_tokens": 1,
    "stop_token_ids": [198]
  }
}
```

- Greedy decoding resolves EOS and padding IDs from explicit plan settings, local `generation_config.json`, model configuration and tokenizer defaults, in that order. The plan uses `eos_token_ids` and `pad_token_id`. Sampling settings are ignored.
- Use `eos_token_ids: []` to disable inherited EOS. Add terminal IDs with `stop_token_ids`. If an ID belongs to both sets, EOS takes precedence. `min_new_tokens` masks both sets during the first steps, and margins reflect that mask.
- Inspect `finish_reason` for `eos`, `stop` or `length`. Raw `token_ids` include the terminal ID. A custom stop is omitted from decoded text. Set `skip_special_tokens` to false to retain special tokens during decoding.

#### Compare temporary deletions

Use `generate_with_interventions` to evaluate up to 16 uniquely named candidates with 1–8 weight edits each. Omit top-level `weights` and `interventions` in this mode. Each prompt batch runs once unedited. Every candidate starts from the same weights.

The example compares zeroing a slice of a GPT-2 projection with scaling the same slice by 1 as an identity control. Bounds are half-open. For `delete`, omit `value`. WeightLab restores the selected values after the forward pass and leaves checkpoint files and tensor shapes intact.

```json
{
  "target_path": "/data/gpt2",
  "plan": {
    "prompts": [
      "two",
      "five"
    ],
    "batch_size": 2,
    "max_new_tokens": 3,
    "candidates": [
      {
        "name": "ablate",
        "weights": [
          {
            "block": 0,
            "tensor": "mlp.c_proj.weight",
            "bounds": [[0, 4], [0, 8]],
            "operation": "delete"
          }
        ]
      },
      {
        "name": "identity",
        "weights": [
          {
            "block": 0,
            "tensor": "mlp.c_proj.weight",
            "bounds": [[0, 4], [0, 8]],
            "operation": "scale",
            "value": 1
          }
        ]
      }
    ]
  }
}
```

For each row, compare `runs.baseline` with `runs["candidate:ablate"]` and `runs["candidate:identity"]`. The candidate's `first_changed_token` is a zero-based index or `null` for identical token sequences. In `result.summary.candidate_metrics`, check `changed_rows` and `changed_first_tokens`. An identity control should leave both at zero. Grade answer quality separately.

#### Track progress and read results

1. Poll `job_status` with the returned `job_id`. During execution, `progress_detail` reports the mode, row offset, physical batch size, one-based token and block counters, and candidate name when applicable.
2. Once the job completes, read `result.summary` and `result.rows`. Pass `result.next_offset` as the next request's `offset` until it is `null`. The `limit` defaults to 1 and accepts 1–32 rows per call.
3. For generation and patch replay, inspect text, token IDs, top-one minus runner-up logit margins and first-step edits. The decision count includes all runs.

Nonpersistent results stay in the server session, subject to eviction after 32 jobs or 64 MiB. Limits are 8 MiB per plan, 2 MiB per row or page and 32 MiB per job. Setting `persistent` to true writes `answers.jsonl` and `report.json` including the plan. These files can contain prompts and answers. Discard incomplete files after cancellation or failure.

#### Reproduce a run

Check `result.summary.execution_config` for the effective settings, including `expert_execution`. Keep the following fields from `result.summary` with your results.

| Field | What it identifies |
| --- | --- |
| `execution_fingerprint` | Execution settings and checkpoint identity. Use `checkpoint_digest` to verify full weight contents separately. |
| `baseline_fingerprint` | Execution fingerprint and ordered recipient token IDs for generation or patch replay. |
| `intervention_fingerprint` | Requested edit definitions, including candidate groups. |

For a repeat generation or patch run, copy the previous `baseline_fingerprint` into `plan.expected_baseline_fingerprint`. WeightLab rejects a mismatch before decoding and recomputes the baseline on a match. When comparing different expert row counts, establish a fresh baseline for each size.

First-step edit records include `before_sha256` and `after_sha256` over the selected tensor's dtype, shape and bytes. Donor-based edits also include `source_sha256`.

### Replay a decoder block

Check the inclusive block range in `job_catalog`. For a compatible target, send an identity control to `block_replay` with these arguments.

```json
{"target_path":"/data/causal-lm","plan":{"block":0,"operation":"residual","scope":"last","value":1,"count":4}}
```

This starts a background job. A residual value of zero bypasses the update. For a parameter edit, supply a verified block-relative name, an operation (`scale`, `add` or `set`), a value and optional half-open bounds. Both adapters restore temporary edits and leave checkpoint files unchanged. Inspect paired A–D scores and downstream differences in the report.

### Probe a routed component

For a checkpoint with a router at layer 0 and a known fan-out, this example calls `job_start` to test a 10% reduction of expert 0's router row on four raw embedding rows.

```json
{"target_path":"/data/routed","kind":"router","options":{"layer":0,"expert":0,"factor":0.9,"start":0,"count":4}}
```

The router probe measures how a change affects expert selection. A row with no baseline exposure may have little visible effect. A scan compares routed projections across layers with support for packed, separate and Mixtral-style weights. Check the packing order, layer coverage and selection counts before ranking candidates. Neither raw embedding probe measures task accuracy.

To replay a routed mixture on real inputs, capture the router's actual inputs after mixing and normalization. Use matching item order across layers. Save `router_input.<layer>` matrices in a private directory. Verify replayed sets against the original runtime. Captures can contain sensitive prompt information.

```python
from safetensors.numpy import save_file
from weightlab.functional import capture_router_inputs

arrays = capture_router_inputs(verified_router_modules, forward, rows=positions)
capture_dir.mkdir(exist_ok=False)
save_file(arrays, str(capture_dir / "inputs.safetensors"))
```

Routed replay measures the isolated routed branch. Shared experts, adapters, routing corrections and residual paths can affect full-model behavior. Report the limitations alongside any measured shift.

## Development

See [Contributing](CONTRIBUTING.md) for the test suite, packaging commands and instructions for reporting bugs with synthetic data.

## License

WeightLab is distributed under the [MIT License](LICENSE).
