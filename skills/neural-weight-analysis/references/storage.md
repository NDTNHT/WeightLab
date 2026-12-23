# Storage and distributions

## Locate a value

Use `checkpoint_summary` with `{}` for the base or `{"source":"reference"}` for the configured second checkpoint. The checkpoint identity includes metadata such as headers and timestamps. Use selected byte digests or direct comparisons for claims about content.

Call `tensor_inventory` with `{"query":"mlp.gate.weight","source":"base","offset":0,"limit":25}`. Substring searches can return multiple layers. Follow `next_offset` and match the exact tensor name. Inventory offsets point to the tensor start.

Call `inspect_region` for an arbitrary-rank selection. For example, read the first three entries of one convolution kernel with these arguments.

```json
{"region":{"name":"conv.weight","bounds":[[2,3],[0,1],[0,3],[0,3]]},"offset":0,"count":3}
```

The selected kernel contains nine elements. The preview is row-major. Use the returned `next_offset` to continue with the same region, up to 64 entries per call. The digest and finite counts cover the full selection. For a scalar use `"bounds":[]`. Report absolute coordinates, shard, zero-based file byte offset, stored dtype and little-endian hex. Keep large decimal integer strings exact. Sliced rows can be discontiguous in the file.

## Compare storage

Call `compare_tensor_storage` on matching shapes and stored dtypes.

```json
{"left":{"name":"model.layers.0.mlp.gate.weight","bounds":[[0,1],[0,4]]},"right":{"name":"model.layers.0.mlp.gate.weight","source":"reference","bounds":[[0,1],[0,4]]}}
```

Count changed bytes separately from changed elements. Signed zeros and distinct NaN payloads can differ bitwise. Compare scale tensors separately for FP8. Equal bytes at these coordinates establish storage identity only within this region. For different dtypes use [decoded comparisons](matrix-analysis.md).

## Measure a distribution

For a whole tensor call `tensor_statistics`, for example with these arguments.

```json
{"name":"model.layers.0.mlp.gate.weight","source":"base","raw":false,"bins":32,"percentiles":[1,5,50,95,99]}
```

Choose `raw=true` for unscaled storage, including integer payloads. Report finite and nonfinite counts before summarizing finite data. State how percentiles were estimated and any sample size or error bound the tool reports. Inspect histogram edges before comparing counts across tensors. Equal bin numbers can span different ranges.

For a decoded matrix or vector use `matrix_stats`. Inspect nonfinite values before SVD, replay or edits. Compare a suspected outlier with tensors of the same role, scale, shape and precision in neighboring layers. A large row norm alone does not identify a damaged neuron. A tail percentile can hide rare extremes, so check extrema and their original coordinates when relevant.
