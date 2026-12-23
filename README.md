# WeightLab

[![CI and release](https://github.com/NDTNHT/WeightLab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/NDTNHT/WeightLab/actions/workflows/ci.yml)

WeightLab gives AI agents a way to inspect raw [SafeTensors](https://huggingface.co/docs/safetensors/) weights, compare checkpoints and preview edits. It runs locally on CPU as a [Model Context Protocol](https://modelcontextprotocol.io/) (MCP) server. The companion [agent skill](skills/neural-weight-analysis/SKILL.md) explains how to choose a measurement and interpret the result.

You can trace a single parameter to its bytes on disk, find the blocks with the largest quantization error, or ask how a change to one expert affects its output on supplied inputs. **Checkpoint files stay read-only.** A saved edit is a recipe that WeightLab can replay against the original weights.

[Quick start](#quick-start) · [Connect Codex](#connect-codex) · [Preview an edit](#preview-an-edit) · [Use your own checkpoint](#use-your-own-checkpoint) · [Tool guide](#tool-guide)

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

Run **one** of the following blocks from the repository root with the [Codex CLI](https://developers.openai.com/codex/cli/) installed. Codex starts the server over standard input and output (stdio). Absolute paths let it work from other directories.

**Windows PowerShell**

```powershell
$python = (Resolve-Path ".venv/Scripts/python.exe").Path
$model = (Resolve-Path "demo-model").Path
codex mcp add weightlab -- "$python" -I -B -m weightlab.server --checkpoint "$model"
codex mcp get weightlab
```

**Linux or macOS**

```sh
codex mcp add weightlab -- "$PWD/.venv/bin/python" -I -B -m weightlab.server --checkpoint "$PWD/demo-model"
codex mcp get weightlab
```

Open a fresh Codex session and try this prompt.

> Use WeightLab to find `model.layers.0.mlp.gate.weight`. Read row 1, column 2 using zero-based indices. Report the shard, byte offset, dtype, hex bytes and value. Then compute the singular values of the full matrix. Save nothing.

To reproduce the byte lookup directly, pass these arguments to `inspect_region`. Each range includes its start and excludes its end.

```json
{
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

## Preview an edit

What happens if you reduce the second row of expert 0's gate projection by 2% and round the changed weights to FP16? Send this request to `propose_patch` on the demo.

```json
{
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

Replace the demo path with a trusted local **directory** containing SafeTensors files. WeightLab reads `model.safetensors.index.json` when present and otherwise discovers `*.safetensors` in that directory. It reads headers first and memory-maps weights on demand without importing model code.

For another stdio MCP client, use the virtual environment's Python executable as the command. This example configures a quantized checkpoint and its higher-precision reference. Replace all paths with absolute paths on your machine.

```json
{
  "mcpServers": {
    "weightlab": {
      "command": "/absolute/path/WeightLab/.venv/bin/python",
      "args": [
        "-I", "-B", "-m", "weightlab.server",
        "--checkpoint", "/models/quantized",
        "--reference", "/models/original"
      ]
    }
  }
}
```

| Server argument | Purpose |
| --- | --- |
| `--checkpoint DIR` | Required base checkpoint for inspection and edits |
| `--reference DIR` | Second checkpoint for aligned comparisons |
| `--captures DIR` | Named SafeTensors observations from an external inference run |
| `--db FILE` | SQLite records, defaulting to `~/.weightlab/experiments.sqlite3` |
| `--evaluation` | Enable 17 additional tools for evaluation, tracing and experiment records (41 total) |

**Privacy.** A connected agent can request weights and captures. Its provider may receive tool results. Choose a trusted client and keep the database outside all checkpoint and capture directories. Inspection and previews leave the database untouched.

### Compare two checkpoints

1. Call `checkpoint_summary` and `tensor_inventory` for each source. Verify model revision, vocabulary, axis order and expert order. Matching shapes alone cannot establish correspondence.
2. Run `compare_layers` with `{"query":"mlp","by_layer":true,"limit":1}`. Follow `next_offset` and review skipped tensors before ranking layers across the checkpoint.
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

The default server exposes 24 tools. Each guide includes request examples and checks for interpreting the results.

| Question | Start with | Guide |
| --- | --- | --- |
| Which bytes differ, and where? | `inspect_region`, `compare_tensor_storage`, `tensor_statistics` | [Storage](skills/neural-weight-analysis/references/storage.md) |
| Which layers or directions changed? | `compare_layers`, `compare_matrices`, `matrix_spectrum` | [Matrix analysis](skills/neural-weight-analysis/references/matrix-analysis.md) |
| Where is quantization error largest? | `quantization_error` | [Quantization](skills/neural-weight-analysis/references/quantization.md) |
| Did activations, routing or an expert's output change? | `analyze_capture`, `routing_summary`, `expert_replay` | [Functional analysis](skills/neural-weight-analysis/references/functional-analysis.md) |
| Can I reproduce a proposed change? | `propose_patch`, `verify_patch`, `compare_records` | [Experiments](skills/neural-weight-analysis/references/experiments.md) |
| Does a change improve outcomes? | `paired_evaluation` with `--evaluation` | [Interpretation](skills/neural-weight-analysis/references/interpretation.md) |

### From weights to behavior

To measure activation drift, use matched observations from the same module and token positions. The optional [PyTorch helpers](weightlab/runtime.py) capture outputs from an existing eager inference process. `activation_contrast` accepts paired observed and reference rows. `behavioral_contrast` requires success and failure labels. For routing, supply full normalized probabilities before top-k selection.

Weight differences alone cannot establish model quality. Alongside the diagnostics below, `--evaluation` enables `behavioral_contrast`, `paired_evaluation`, `expert_interaction` and `rank_candidates`. Run and grade examples externally. Join results by unique item ID before passing score arrays in identical order. Reserve untouched examples for a final check after selecting a candidate.

### Behavioral diagnostics (`--evaluation`)

The evaluation flag enables 17 additional tools (41 total). Use the inner object under each tool name in the examples as its MCP arguments.

For the demo, start the evaluation server with `python -m weightlab.server --checkpoint demo-model --evaluation` in the project environment. In an existing MCP configuration append `--evaluation` to the server arguments and restart the connection. Add `--captures DIR` to analyze saved decoder traces.

For live interventions, [patch_trial and expert_trial](skills/neural-weight-analysis/references/causal.md) collect matched rows inside a trusted PyTorch process. The MCP tools analyze those rows. A patch trial runs seven forwards, including an unrelated donor, an identity check and a reverse patch. An expert trial runs four forwards and requires verified routing for each item.

| Question | Tool | Example |
| --- | --- | --- |
| Does the choice follow a label, position or semantic answer? | `answer_position_bias`, `decision_boundary_sensitivity` | [Decisions](skills/neural-weight-analysis/references/decisions.md) |
| Where do matched representations and margins diverge? | `representation_invariance`, `layerwise_semantic_margin` | [Tracing](skills/neural-weight-analysis/references/tracing.md) |
| Does restoring a component or changing expert strength help? | `counterfactual_patch`, `expert_causal_contribution` | [Interventions](skills/neural-weight-analysis/references/causal.md) |
| Is an edit unusual among comparable perturbations? | `random_control_distribution` | [Controls](skills/neural-weight-analysis/references/controls.md) |
| Can I trace without sending hidden states in JSON? | `capture_representation_invariance`, `capture_layerwise_semantic_margin` with `--captures` | [Tracing](skills/neural-weight-analysis/references/tracing.md) |
| Which evaluation produced these grades? | `save_manifest`, `save_outcomes`, `export_experiment` | [Experiment records](skills/neural-weight-analysis/references/manifests.md) |
| Does the answer survive removing choice labels? | `semantic_answer_consistency` | [Semantic grading](skills/neural-weight-analysis/references/semantic.md) |

Use a fixed scoring rule: correct semantic candidate score minus the highest competing score. Map labels back to answers separately for each presentation. Keep the tokenizer, sequence scoring and normalization consistent. Compare matched questions, then confirm any selected intervention on new questions. An intermediate readout is a diagnostic, not a calibrated prediction.

To track a paired evaluation, save the plan before running it. Keep the returned `manifest_id` with the external results. Save one baseline and one edited correctness flag per planned item, then export the report using both record IDs. The two save tools write to the configured SQLite database; export returns JSON to the client without writing a file. Use `paired_evaluation` instead for an unsaved analysis.

Run model forwards and temporary hooks in your trusted inference process. WeightLab does not load arbitrary model code, run submitted programs or modify the checkpoint. Obtain program results from an independent isolated verifier.

## Development

See [Contributing](CONTRIBUTING.md) for the test suite, packaging commands and instructions for reporting bugs with synthetic data.

## License

WeightLab is distributed under the [MIT License](LICENSE).

## Work with multiple models

Register local directories once at server startup. For example, use the following command with your own paths.

```sh
weightlab --model small=/models/gpt2 --model large=/models/llama --model routed=/models/mixtral --jobs-dir /private/jobs --inference-jobs
```

Call `model_list()`, then `model_select(name="large", reference="small")`. Check `checkpoint_summary` and `job_catalog` after switching. The selection applies to the entire stdio session. Only the active model and its optional reference and captures need their headers loaded. A switch requires all current jobs to finish or be cancelled. Each alias has separate job history and evidence storage. Clients can select registered names only.

The first name starts active. An optional `--checkpoint PATH` becomes the initial name `default`. Use `--model-captures NAME=PATH` for per-model captures. Omitting the reference restores the operator's `--reference` if supplied. A single `--checkpoint` still works without a registry.

## Run experiments over MCP

Use private database and job paths outside all registered inputs. Jobs require `--jobs-dir`. Inference also requires `--inference-jobs` (alias `--gpu-jobs`). Behavioral analysis via `--evaluation` is independent.

* Use `router`, `scan` and `functional` for compatible MoE checkpoints. The first routed layer and token windows follow the actual weights. Routing fan-out comes from the text configuration. For an isolated router you can also pass `top_k`. Dense models can use matrix analysis and supported forward jobs.
* For local causal LMs install PyTorch and Transformers with built-in support for your model. Supply config, tokenizer and standalone floating-point model.safetensors or indexed shards. The generic worker loads the full model on one device with local files only and remote code disabled. Leave memory for activations and logit tensors. The catalog checks metadata. The worker verifies actual loading, block calls and four distinct single-token answer labels. Quantized models remain available for compatible inspection tools.
* The generic `contextual` pilot scales the selected decoder residual update and records final-token block inputs. `confirm` screens factors before held-out testing. `reliability` checks answer permutations, calibration, one-token predictions and residual interventions. These jobs also work via `weightlab-contextual`, `weightlab-confirm` and `weightlab-reliability` with a checkpoint and fresh output directory. The streamed Qwen4 MoE adapter uses router edits and supports reusing contextual router inputs in `functional` via `capture_job_id`. Generic block inputs cannot serve as router inputs.
* Set the operator environment variable `WEIGHTLAB_OPTIONS` to JSON such as `{"device":"cpu","threads":4,"batch_size":2,"dtype":"float32"}`. Automatic device selection prefers CUDA then CPU. Study defaults select the middle layer, expert zero where applicable, and first, middle and last layers for observation. See the catalog for per-job overrides.
* Keep the connection open. Poll `job_status` with the returned job ID, use `job_list` for recent jobs or `job_cancel` to stop one. Full reports and captures stay on disk. Discard incomplete artifacts from failed or cancelled runs.

### Replay a decoder block

Check the stack path, inclusive block range and options in `job_catalog`. Start with an identity control using these `job_start` arguments.

```json
{"kind":"block_replay","options":{"block":0,"operation":"residual","scope":"last","value":1,"count":4}}
```

Set value to zero to bypass the update. The default scope covers all real tokens. For a weight edit, supply a block-relative parameter name from inventory, for example `{"block":0,"tensor":"mlp.down_proj.weight","operation":"scale","bounds":[[0,1],[0,16]],"value":0.9}` on a matching Llama layer. Operations include scale, add and set. Use BF16, F16 or F32, at most 4,000,000 selected elements, half-open bounds, finite values between -4 and 4 and 1–256 prompts (default 32).

The generic adapter compares two complete forwards. The streamed adapter shares the prefix. Both restore temporary edits, leave checkpoint files unchanged and report downstream block differences and paired A–D scores in report.json.

The following Swift sections describe the historical experiment settings. To reproduce its layer selections on a compatible model include `{"layer":13,"expert":27,"capture_layers":[8,13,35],"bypass_layers":[13,26,35,38]}` in the study configuration.

## Swift reliability

Run `weightlab-reliability CHECKPOINT NEW_DIRECTORY` in the offline CUDA environment described below. The protocol fixes six families of single-digit problems before scoring. Only the first two (32 items) fit temperature by minimum four-way negative log likelihood. All reported accuracy comparisons use the remaining four families (64 items). Every item is evaluated in all four cyclic orders; the pooled prediction averages probabilities after undoing the permutation. Repeated orders are not independent examples. Five equal-width confidence bins and multiclass Brier scores concern only the four labels.

Canonical prompts also get a multiline variant and a version omitting the effort-off system cue. The assistant prefix closes thinking in all variants; this tests prompt cues, not extended reasoning. Direct probes omit options and greedily generate one unrestricted vocabulary token; trimmed non-digits count as misses. No claim is made about continuation tokens.

The layer readout reuses the final head at every depth and is diagnostic, not a causal attribution. Separate interventions replace only the final valid position after one block with its input and run the remaining blocks normally. Other comparisons use block 13 router row 27 at 90%, either globally, by retaining only its final-position state, or as a second pass when baseline A–D confidence is below 0.70. These use no answer keys. A sham continuation must match exactly. Interpret paired statistics as exploratory given multiple comparisons and repeated templates. No changes are saved to the checkpoint.

## Swift confirmation

Run `weightlab-confirm CHECKPOINT NEW_DIRECTORY` with the same trusted offline CUDA setup as the pilot. The 64-item development split checks sham equality, screens row 27 at 80/90/110/120%, selects the most accurate edit (first in listed order on ties), and ranks other 90% edits by absolute difference in changed top-eight set counts, then baseline hits and row ID. Controls and factors are frozen before the second pass. A BF16 projection with FP32 softmax and CUDA top-k must reproduce dispatched sets on every valid token at blocks 8, 13 and 35, plus edited block 13.

The prespecified comparison is row 27 at 90% vs baseline on 448 disjoint items. Answer positions are balanced within domain. The first 64 receive a cyclic option shift in a separate pass through the same batch pipeline. These repeats are not independent items. Routing counts include rotations. Accuracy, paired repairs and regressions use only originals. Exact two-sided McNemar p-values assume independent pairs; shared templates and repeated chemical facts limit this interpretation. Other comparisons are exploratory. This tests forced-choice arithmetic, ordering, Python expressions and periodic-table knowledge, not free generation.

## Contextual Swift pilot

Run `weightlab-contextual CHECKPOINT run-context` in an offline CUDA environment with BF16 PyTorch, Tokenizers and Transformers with Qwen4 MoE support. The streamed adapter checks the Qwen4 MoE layout and PLE shards. It streams decoder blocks and gathers PLE rows without loading the standalone adapter or pickle caches. Choose a new output outside the model.

The 32 fixed arithmetic prompts balance answer positions. Blocks 0–12 are shared. From block 13 onward, baseline, sham, row 27 scaled to 90% and two controls use identical batches. Controls match absolute edit magnitude before BF16 rounding, preferring similar valid-token selection counts then row norms without using grades. The report compares actual top-eight sets with FP64 replay and scores A–D next-token logits, not generated answers. Check sham agreement and exposure first. Use --count 32 for replay of the private final-token captures. This is a small synthetic pilot, not a benchmark.

## Replay a routed mixture

Run `weightlab-functional CHECKPOINT run-functional --layers 8 13 35 --expert 27 --start 512 --count 256 --factor 0.9`. For an independent window use a new output path and --start 768. These inputs are raw embedding rows, not prompts. Expert numbers are local to each layer.

For captured inputs, add `--captures DIRECTORY --start 0` and set --count to the number of rows (1–256). In a trusted inference process, save the actual inputs to each router in SafeTensors matrices named `router_input.8`, `router_input.13` and `router_input.35` (items by hidden width, identical item order). Capture the router inputs after any mixing and normalization, not residuals or logits. Retain prompt IDs and checkpoint provenance privately; tensor names and shapes alone cannot authenticate these. Compare baseline routing with the reference runtime before interpreting differences.

For a trusted PyTorch model in eval mode, use the optional input hook below. Supply a single uncached forward, the actual router projections (one positional input call each) and unique flattened batch/token indices in item order. Use a fresh private capture directory outside the checkpoint. Verify the report's `baseline_top_k` against the original runtime before using intervention results. Captures may contain sensitive prompt information.

```python
from safetensors.numpy import save_file
from weightlab.functional import capture_router_inputs

routers = {i: layers[i].mlp.gate for i in (8, 13, 35)}  # verify module paths first
arrays = capture_router_inputs(routers, forward, rows=positions)
capture_dir.mkdir(exist_ok=False)
save_file(arrays, str(capture_dir / "inputs.safetensors"))
```

The JSON report measures the FP64 routed branch only. It assumes SiLU and softmax routing, with top-k normalization following the model configuration and lower IDs winning ties. Shared experts, adapters, routing corrections and residuals are omitted. Relative shift is the Frobenius norm of the output change divided by baseline norm (null for zero baseline). Per-input L2 changes follow input order. Eight controls by default match absolute router weight change, preferring similar baseline selection counts then row norms; check actual exposure before comparing. These descriptive comparisons are not significance tests or language-model evaluations.

## Scan main-language experts

`weightlab-scan CHECKPOINT run-scan --start 0 --count 256 --factor 0.9` reads every routed projection, one expert at a time (about 60 GiB of reads for Swift-Qwen4). Use a new directory outside the model. Supports packed gate/up with separate down, individual gate/up/down and Mixtral w1/w3/w2 projections, including sparse layers interleaved with dense layers. Verify packing before interpreting the halves. No MTP or shared experts are included.

Each router independently receives two consecutive windows of raw embedding rows (default IDs 0–255 and 256–511). The scan scales each logit separately in FP64, breaking ties by lower index. The ten candidates in report.json are ranked only by first-window top-k set changes, then layer and expert ID. The second window is a descriptive check, not independent task validation. Negative logits can move into the set. No contextual forward pass, adapters or routing corrections are applied.

- layers.csv: entropy in bits over all top-k slots, distinct experts selected, sums of changes across individual interventions, weight and norm statistics.
- experts.csv: selections, set and winner changes, full Frobenius norms and closest same-layer peer by cosine of hidden-coordinate L2 profiles (over intermediate channels; blank for undefined). This ignores sign and channel ordering; high similarity does not establish equivalent functions or safe pruning.

## Offline router experiments

Use a new output path outside the checkpoint. Example for matching Swift-Qwen4 tensor names:

```sh
weightlab-run CHECKPOINT run-router --router model.language_model.layers.0.mlp.gate.weight --embedding model.language_model.embed_tokens.weight --tokens 0 1 2 3 4 5 6 7 8 9
```

The example uses the main language model. The similarly named `mtp.layers.0.mlp.gate.weight` belongs to the auxiliary multi-token predictor. Check `baseline_selections` before interpreting an unchanged routing set: a row may never have been selected.

This is a component probe, not text inference. It feeds selected raw embedding rows directly into a bias-free router, with no tokenizer, attention, normalization, adapters or routing corrections. It scales expert 0 by 0.9 and compares eight distinct seeded random row interventions matched by weight-change L2 norm (not activation shift). Controls may reverse a smaller row. Change --expert, --factor, --top-k, --seed and --controls as needed. Scores are raw logits; ties favor smaller indices. Grades measure top-k set preservation relative to baseline, never task accuracy. Each run writes report.json, records.sqlite and captures/router.safetensors. Keep these local: captures include embedding vectors.
