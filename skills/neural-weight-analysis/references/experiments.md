# Experiments and records

For versioned plans, matched correctness grades and JSON export, see [Track a paired evaluation](manifests.md).

## Preview only

Use a finite, clean base matrix. Check its selected shape and index origin. Express the intended intervention, hypothesis and explicit limits in `propose_patch`. These example limits illustrate the demo and do not set universal safety thresholds.

```json
{"target_path":"/data/base","matrix":{"name":"model.layers.0.mlp.experts.gate_proj.weight","expert":0},"edit":{"operation":"row","index":1,"factor":0.98},"hypothesis":"Measure sensitivity to reducing the second gate channel by 2%","limits":{"relative_norm":0.05,"max_abs":0.1,"changed":4},"persist":false}
```

Report relative Frobenius change, largest absolute change and changed-element count. A rejected budget is a result. Never silently relax it. A successful preview returns `patch: null`. **Stop here for preview-only requests.** No ID exists for replay, comparison or verification. Do not save to work around that limitation.

The scale, row, column, weight and singular operations multiply by `factor`. Use `index` for row, column or descending singular component, and `index` plus `column` for a single weight. For `rank_one` supply `left` and `right` to add a scaled outer product. Indices refer to the selected slice. Near-tied singular vectors can produce backend-dependent edits.

## Saved experiment

Only when a saved experiment is requested, issue the same proposal with `persist=true`. Reuse the returned target exactly, including bounds, expert and source, and add the returned `patch` ID to the candidate selector. Use the clean target as `reference` in `compare_matrices`. Compare under aligned inputs if requested and available.

Call `verify_patch` with the original `target_path` and the returned ID in its `patch` argument. Check storage, original and overlay matches. On errors or mismatch, report the failed check and stop relying on that overlay. Check the source files, selector and numerical backend. Omit `patch` for clean reads. Saving records a recipe for a separate mixed-precision overlay and leaves checkpoint files untouched. Do not claim that an inference server runs the edit.

## Evidence

Save findings only on request. For example, after confirming the measurement, call `save_evidence` with a record shaped like this one. Replace illustrative data with actual results and identities.

```json
{"target_path":"/data/base","level":"storage","question":"What is stored at row 1, column 2?","results":{"checkpoint":"example-identity","selector":{"name":"proj.weight","bounds":[[1,2],[2,3]]},"representation":"stored F32","method":"inspect_region","hex_bytes":"0000803f"},"settings":"Little-endian, zero-based coordinates"}
```

Include both identities for paired comparisons, relevant settings, precision, controls, uncertainties and any failure. Evidence levels are caller labels. Saving a claim does not validate it.

Use `search_evidence` with `{"target_path":"/data/base","query":"proj.weight","limit":5}` to find checkpoint-scoped records. Follow `read_record` pages using `record_id` and returned `next_offset` as the next `offset`. For `compare_records` pass `{"target_path":"/data/base","record_ids":["first-id","second-id"]}` with actual returned IDs. Check selector, units, source, dataset, method and settings before interpreting a delta. Report incompatible records separately.

## Precision

Use top-level `precision` on `propose_patch` to round changed coordinates to fp64, fp32, fp16, bf16, fp8 (E4M3FN), fp8_e4m3, fp8_e5m2, int4, int8, uint8, int16 or int32. INT4 is simulated. Explicit precision computes in FP64. For FP8 and integer edits, record the fitted output scale or supply a fixed `scale` to compare edits on the same grid. Set an integer output `zero_point` if needed. This output grid is independent of the input decoding rule. Check `rounded_back`, `max_rounding_error` and the final change budget. Report simulated precision separately from the decoded array dtype. Preserve the exact input decode selector for verification.
