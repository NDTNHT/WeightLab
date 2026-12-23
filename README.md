# WeightLab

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
| `--evaluation` | Enable four additional tools for externally graded outcomes |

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

Weight differences alone cannot establish model quality. With `--evaluation`, WeightLab adds `behavioral_contrast`, `paired_evaluation`, `expert_interaction` and `rank_candidates`. Run and grade examples externally. Join results by unique item ID before passing score arrays in identical order. Reserve untouched examples for a final check after selecting a candidate.

## Development

See [Contributing](CONTRIBUTING.md) for the test suite, packaging commands and instructions for reporting bugs with synthetic data.

## License

WeightLab is distributed under the [MIT License](LICENSE).
