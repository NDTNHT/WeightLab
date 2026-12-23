# WeightLab

Inspect a neural network parameter down to the bytes in its SafeTensors shard, then measure how the surrounding matrix differs from a reference. WeightLab runs on CPU as a local [Model Context Protocol](https://modelcontextprotocol.io/) server. The [agent skill](skills/neural-weight-analysis/SKILL.md) explains how to choose a measurement and interpret its limits.

WeightLab memory-maps checkpoint files read-only. It never imports model code. You can preview a budgeted mixed-precision edit without saving anything. Saving an experiment writes a recipe to SQLite and leaves the checkpoint unchanged.

## Try the demo

From a checkout with [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer, run the following commands in a terminal. The demo creates four synthetic tensors in a fresh directory. It requires no model download, GPU or MCP client.

```sh
uv sync --locked
uv run --locked python -m weightlab.demo demo-model --report
```

The report shows one router weight and the spectrum and distribution of its entire 3 × 4 matrix. Check these values against your output.

| Measurement | Expected result |
|---|---|
| F32 at zero-based row 1, column 2 | −1.6434813737869263 |
| Little-endian bytes | `99 5d d2 bf` |
| Matrix mean | −0.51330549 |
| Frobenius norm | 2.93301441 |

Choose a different output directory to regenerate the demo. This fixture demonstrates measurement only. It cannot generate text or establish model quality.

## Connect an MCP client

On Linux or macOS, register the demo server with Codex from the repository root.

```sh
codex mcp add weightlab -- "$PWD/.venv/bin/weightlab" --checkpoint "$PWD/demo-model"
```

Optionally copy the [skill directory](skills/neural-weight-analysis) to `~/.agents/skills/neural-weight-analysis` if that destination is unused.

On Windows, use PowerShell. To connect Codex, run the following from the repository root. Replace the demo directory with an absolute SafeTensors directory for real work. These commands register a server and copy a skill into your user profile. The copy refuses to overwrite an existing skill.

```powershell
$exe = (Resolve-Path .venv/Scripts/weightlab.exe).Path
$model = (Resolve-Path demo-model).Path
codex mcp add weightlab -- $exe --checkpoint $model
$skills = Join-Path $HOME ".agents/skills"
New-Item -ItemType Directory -Force -Path $skills | Out-Null
$dest = Join-Path $skills "neural-weight-analysis"
if (Test-Path $dest) { throw "Skill already exists" }
Copy-Item -LiteralPath skills/neural-weight-analysis -Destination $dest -Recurse
```

Open a fresh session and try this prompt.

> Use $neural-weight-analysis to locate model.layers.0.mlp.gate.weight. Inspect the stored value at row 1, column 2 and report the file offset, raw bytes and dtype. Summarize the full matrix and its spectrum.

For any stdio MCP client, configure the absolute path to `.venv/Scripts/weightlab.exe` on Windows or `.venv/bin/weightlab` on Unix as the command. Pass `["--checkpoint", "/absolute/model"]` as arguments. Optional flags are `--reference DIR` for aligned higher precision weights, `--captures DIR` for named observation tensors, and `--db FILE` for SQLite evidence (default `~/.weightlab/experiments.sqlite3`). Choose trusted input directories and a private database outside them. The server waits for MCP messages on stdin.

## Default tools

The 24 default tools support raw storage, numerical and functional analysis, plus reversible experiments. Graded evaluation is an [optional extension](#optional-evaluation).

| Task | MCP calls | Interpretation |
|---|---|---|
| Locate weights | checkpoint_summary, checkpoint_digest, tensor_inventory, tensor_preview | Header inventory and up to 64 values or stored bytes |
| Inspect arbitrary axes | inspect_region, compare_tensor_storage | Exact bytes, coordinates, storage digests, extrema, nonfinite counts and bitwise differences |
| Compare weights | matrix_stats, matrix_spectrum, compare_matrices | Slice statistics, exact thin SVD, principal angles and optional shared-input drift |
| Intervene locally | expert_replay | Bias-free SwiGLU replay, optional donor feature, scaling and matched random control |
| Analyze observations | activation_summary, activation_contrast, routing_summary, analyze_capture | Matched feature differences, router margins, co-selection and drift |
| Test a change | propose_patch, verify_patch | Budgeted mixed-precision overlay and replay verification |
| Retain evidence | save_evidence, search_evidence, read_record, compare_records | Searchable, checkpoint-scoped local records, including failures |
| Scan a whole tensor | tensor_statistics | Finite counts, moments, extrema, histograms and percentiles |
| Screen a checkpoint | compare_layers, quantization_error | Layer aggregates and worst aligned blocks |
| Estimate leading components | randomized_spectrum | Seeded streamed SVD and residual energy |

### Large checkpoints

- `tensor_statistics` scans finite values in bounded tiles. Histograms cover the full finite population. Interior percentiles use the empirical inverse CDF through 65,536 finite values. Larger populations use 65,536 draws with replacement and PCG64 seed 0. The reported 95% bound applies to CDF probability. Minima and maxima remain exact.
- With `--reference`, call `compare_layers` with `{"query":"mlp","by_layer":true,"limit":1}` to scan all matching tensors in one layer. Follow `next_offset`. The default pages by tensor and aggregates only the current page. Check exclusions and auxiliary tensors. Verify vocabulary, axis and expert order. Sampled alignment diagnostics can miss permutations.
- `quantization_error` ranks blocks by RMSE. Use the pre-quantization checkpoint as the reference to isolate rounding error. See the [FP8 guide](skills/neural-weight-analysis/references/quantization.md).
- `randomized_spectrum` estimates leading values in repeated passes. Repeat with different seeds and check cutoff gaps before interpreting subspace rotation. See [matrix analysis](skills/neural-weight-analysis/references/matrix-analysis.md).
- `checkpoint_digest` reads all configured files for a content hash independent of directory and timestamps. The fast checkpoint identity uses metadata and headers. It cannot detect every payload change.

### Privacy and persistence

A connected MCP client can read selected weights and captures. Its provider may receive tool results. Use trusted clients and private input directories. Inspection and previews leave an absent database absent. Only explicit saves create records. Use `compare_records` with 2–8 distinct IDs, baseline first. See [experiment guidance](skills/neural-weight-analysis/references/experiments.md).

### Inspect exact storage

Pass this to `inspect_region` on the demo to select one element of a two-dimensional tensor.

```json
{"region":{"name":"model.layers.0.mlp.gate.weight","bounds":[[1,2],[2,3]]}}
```

The result includes absolute coordinates, the zero-based byte offset within the shard, little-endian hex, unscaled value and SHA-256 of the selected bytes in row-major order. Integers outside the JSON safe range use decimal strings. Finite extrema and counts cover the whole selection. The preview returns up to 64 entries per call. Use next_offset as offset to page it.

Use one half-open range per axis for any rank, including convolution kernels and stacks with arbitrary axis meanings. Omit bounds for a small whole tensor. Scalars also accept an empty bounds list. Narrow the bounds for large tensors before paging.

To compare two regions without assuming an architecture, pass this to `compare_tensor_storage`.

```json
{
  "left":{"name":"model.layers.0.mlp.gate.weight","bounds":[[0,1],[0,4]]},
  "right":{"name":"model.layers.0.mlp.gate.weight","bounds":[[1,2],[0,4]]}
}
```

The tool counts differing bytes and elements, including signed zero and NaN payloads. Shapes and stored dtypes must match. To compare checkpoints add `"source":"reference"` to one region and configure `--reference`. Compare scale tensors separately. For comparisons across precisions use decoded matrices.

### Select a decoded matrix

F64 reads preserve double precision. For F64 inputs, choose an explicit edit precision to preserve untouched values. For matched activation contrasts, use `groups` for correlated rows and `trials` for planned comparisons. See the [capture guide](skills/neural-weight-analysis/references/functional-analysis.md).

Use exact names from the inventory. Ranges are zero-based and stop before the second index. A selector can be reused across calls. For example, pass this to matrix_stats on the demo.

```json
{"matrix":{"name":"model.layers.0.mlp.experts.gate_proj.weight","expert":0,"rows":[0,6]}}
```

A Qwen4 checkpoint may have `model.language_model.layers.0.mlp.experts.gate_up_proj` shaped [256,1024,2048]. Select expert 0 and rows [0,512] or [512,1024] for its two halves. Verify the gate/up order in the implementation. The corresponding down projection may be [256,2048,512]. Separately named rank-two expert tensors take no expert argument. Distinguish MTP and backbone prefixes.

The reader uses the weight map when present, otherwise all SafeTensors files in the directory. Auxiliary tensors, scales, adapters and embeddings count toward stored elements. Inferred roles are hints. Selections are limited to 4 million elements. SVD requires a short axis up to 2048 and long axis up to 65536. FP8 E4M3/E5M2 decoding multiplies by a matching `_scale_inv` block grid using configured weight_block_size. Unpacked integer weights require an explicit decoding rule for numerical analysis. GGUF and packed low-bit reconstruction are unsupported. To measure quantization error use an aligned higher precision reference with source set to reference. Compare corresponding rows under the same inputs.

### Choose input and edit precision

Input decoding and edit rounding are independent. For example, pass the following to `propose_patch` to decode unsigned weights and preview an FP16 change. Replace the example name and quantization parameters with those of your model.

```json
{
  "matrix":{"name":"layer.weight","decode":{"scale":0.025,"zero_point":128}},
  "edit":{"operation":"row","index":1,"factor":0.98},
  "precision":"fp16",
  "hypothesis":"Measure row sensitivity after FP16 rounding",
  "persist":false
}
```

| Input | How to read it |
|---|---|
| FP16, BF16, FP32, FP64 | Automatic |
| FP8 E4M3FN or E5M2 | Automatic with the configured inverse scale grid, or specify `decode` explicitly. Use scale 1 for known unscaled values. |
| Signed and unsigned 8, 16 or 32 bit integers | Set `decode` to compute `(code - zero_point) * scale`. For plain integers use `{"scale":1}`. |
| 64-bit integers, booleans | Raw inspection only |

A scale can be a positive number or a floating tensor name. For block scales use `{"scale":"layer.scales","block_size":[128,128]}`. The grid must cover the full matrix, with a leading expert axis for stacks. Use `[1, full_column_count]` for per-row scales. The zero point is a single integer, default 0. Check the model's conventions before choosing scales.

Matrix selectors accept `decode` for preview, statistics, comparisons, spectra, replay and edits. Whole-tensor `tensor_statistics` and `randomized_spectrum` take `decode` at the top level. For `quantization_error`, use separate `decode` and `reference_decode` arguments. Bulk `compare_layers` still skips integer storage.

| Output precision for `propose_patch` | Rounding |
|---|---|
| `fp64`, `fp32`, `fp16`, `bf16` | Cast edited coordinates to the requested format |
| `fp8`, `fp8_e4m3`, `fp8_e5m2` | Scaled E4M3FN (also `fp8`) or E5M2 |
| `int4`, `int8`, `uint8`, `int16`, `int32` | Round to nearest with ties to even. INT4 simulates codes from -8 to 7 without packing. |

Explicit precision uses FP64 arithmetic before rounding. Only coordinates whose proposed values differ are rounded. FP8 and integer edits use a single output `scale` across those coordinates, automatically fitted unless supplied. Set a top-level `zero_point` such as 128 for signed values in UINT8. Overflow fails the preview. Check `rounded_back` for edits erased by rounding and `changed` for actual changes. Budgets apply to the decoded result after rounding. Saved recipes retain the scale and encoding hash. The replayed matrix contains decoded values in FP64.

Omitting precision keeps legacy FP32 behavior for automatic reads. Explicit `decode` defaults to an FP64 edit. These settings simulate weight storage precision in an overlay. They do not change inference arithmetic or write model files.

### Preview and replay a patch

```json
{
  "matrix":{"name":"model.layers.0.mlp.experts.gate_proj.weight","expert":0},
  "edit":{"operation":"row","index":1,"factor":0.98},
  "hypothesis":"Measure sensitivity to a small decrease in the second gate channel",
  "limits":{"relative_norm":0.05,"max_abs":0.1,"changed":4},
  "persist":false
}
```

Use scale, row, column, weight (index and column), singular (descending index), or rank_one (add factor times the outer product of left and right). With persist enabled add the returned patch ID to the identical target selector for comparison or replay. Omit it for the clean matrix. No global patch state exists. The checkpoint identity uses headers, config, sizes and timestamps. Patch verification also checks selected raw bytes and decoded before/after digests. A different SVD backend may cause an exact replay mismatch. Recipes require the original files. There is no merged checkpoint export.

## Record observations

Use `save_evidence` with level, question and results. A storage or numerical report can stand alone. Include the selector and representation in results. Settings, dataset and patch ID are optional. The database groups records by base checkpoint identity. Keep both identities in cross-checkpoint reports.

## Optional activation capture

Use the optional [PyTorch helpers](weightlab/runtime.py) in an existing trusted eager inference process with WeightLab, SafeTensors and PyTorch installed. Pick a tensor-valued module returning [batch, sequence, hidden]. The helper captures the pre-intervention output at one token per call. Choose the correct module boundary for expert inputs. Tuple outputs, flattened routed batches and fused inference kernels need model-specific adapters.

```python
import torch
from weightlab.runtime import observe, save_captures

model.eval()
with torch.inference_mode():
    with observe(module, token=-1) as clean:
        model(**clean_batch, use_cache=False)
    with observe(module, token=-1) as noisy:
        baseline = model(**noisy_batch, use_cache=False)
    with observe(module, token=-1, feature=1, donor=clean[0]):
        patched = model(**noisy_batch, use_cache=False)
save_captures("run-001", clean=clean, noisy=noisy)
```

Use aligned batches and a module called once for this example. Reset recurrent state between runs. Start the server with `--captures run-001` and pass `{"analysis":"activation","observed":{"name":"noisy"},"reference":{"name":"clean"}}` to analyze_capture. Contrast requires multiple matched success/failure rows. Routing requires full normalized probabilities. Compare changes at successive observation points to trace downstream drift.

## Optional evaluation

Start the server with `--evaluation` to add `behavioral_contrast`, `paired_evaluation`, `expert_interaction` and `rank_candidates`. Existing clients using these calls need this flag. The default `activation_contrast` accepts observed and reference arrays without success labels. Reasoning improvement is one possible downstream application. The core has no target benchmark or preferred direction of change.

For paired_evaluation supply e.g. `{"baseline":[false,true],"edited":[true,true],"split":"development","trials":1}`. Grade identical item IDs independently with matched budgets before supplying booleans. Track IDs, dataset versions, seeds, grading, controls and split separation externally. Use calibration/development for candidate selection, then test a frozen candidate once on untouched examples and regression domains. The tools cannot detect leaked items or certify grading. The database stores caller-supplied evidence labels.

Full-model inference, automatic grading, training, cache management and permanent checkpoint exports are outside this release.

## Development

See [Contributing](CONTRIBUTING.md) for test commands, packaging and safe bug reports.
