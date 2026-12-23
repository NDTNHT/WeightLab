# Quantization

Use `checkpoint_summary` to establish the quantization method and block dimensions. Inspect both the payload and the scale grid in `tensor_inventory`. For supported F8_E4M3 and F8_E5M2 blocks, WeightLab multiplies stored values by the matching `_scale_inv` scale. The grid must cover the last two axes with ceiling division, retaining any expert prefix. Verify the checkpoint convention before interpreting decoded values.

For an example with 128 × 128 blocks, row 129, column 5 maps to scale row 1, column 0. Issue these two `inspect_region` calls separately.

```json
{"target_path":"/data/base","region":{"name":"proj.weight","bounds":[[129,130],[5,6]]}}
```

```json
{"target_path":"/data/base","region":{"name":"proj.weight_scale_inv","bounds":[[1,2],[0,1]]}}
```

For the decoded result call `tensor_preview` with `{"target_path":"/data/base","matrix":{"name":"proj.weight","rows":[129,130],"cols":[5,6]},"raw":false}`. Inspect block edges and any zero or anomalous scales. Equal payload bytes can decode differently when scales change.

## Localize error

Use `quantization_error` with a quantized `target_path` and a verified higher-precision `reference_path`.

```json
{"target_path":"/data/base","reference_path":"/data/original","name":"model.layers.0.mlp.experts.gate_proj.weight","reference_name":"model.layers.0.mlp.experts.gate_proj.weight","expert":0,"top":10}
```

Omit `expert` for a rank-two tensor. Prefer the configured block dimensions. If specifying `block_size`, state the grid used for analysis and distinguish it from the actual encoding grid. Check whether the two checkpoints share the same pre-quantization weights. Fine-tuning, adapter merges, permutations and different source revisions can all contribute to the observed error.

Report overall error alongside the worst blocks and their coordinates. Compare absolute and relative error with reference magnitude and block size, especially on partial edges. A near-zero reference can exaggerate a relative error. Validate output effects separately using representative inputs.

Without an aligned reference, report observable properties such as scale variation and stored zeros. Original rounding error cannot be recovered from the quantized payload alone. If the scale convention is unsupported, keep measurements in stored units. For unpacked 8/16/32-bit signed or unsigned inputs, supply an explicit `decode` with the verified scale and scalar zero point. Boolean and 64-bit integer storage remain raw-only. Packed low-bit reconstruction and GGUF require other tooling.

Use `{"name":"w","decode":{"scale":0.05,"zero_point":128}}` as a matrix selector when the checkpoint uses that affine convention. The decoded result is (code - zero_point) times scale. A named scale grid requires the full tensor layout, for example `{"scale":"w.scales","block_size":[128,128]}`. Explicit FP8 decoding replaces automatic inverse scales. Use scale 1 only for known unscaled values. For whole-tensor statistics, randomized spectrum and quantization error, pass `decode` outside the selector. Add `reference_decode` for a quantized reference in quantization error. Layer screening skips integers.
