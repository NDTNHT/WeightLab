# Matched random edits

Supply the decoded weight slice (outputs × inputs), its additive target update and a location identifying the checkpoint, tensor and slice. The tool never reads or writes the model.

```json
{"random_control_distribution":{"evaluation_context":"held-out-v1:mean-margin-gain","location":"demo:block.3.q_proj[:2,:3]","base":[[1,0,0],[0,1,0]],"target_update":[[0.25,0,0],[0,0,0]],"inputs":[[1,0,0],[1,1,1]],"precision":"fp16","count":4,"seed":5,"candidates":16}}
```

Random orthonormal factors preserve the requested update spectrum before rounding. For low rank, some draws restrict rows or columns to avoid rank inflation. WeightLab rounds changed weights at the target precision and shared scale. It requires distinct replacements with the target's **realized** numerical rank and Frobenius norm within `norm_tolerance` (default 2%). Increase precision or candidates if matching fails. Limits: 2–128 controls, 1–64 draws each, 16,384 elements per matrix and 65,536 total control values; smaller jobs may still hit the compute budget.

Optional calibration `inputs` select the closest mean per-row L2 change in linear output among eligible draws. Inspect `activation_abs_error` for each control. Supply `activation_abs_tolerance` in output L2 units to reject the run if any control exceeds that mismatch. This bound requires calibration inputs and becomes part of the experiment ID. Without inputs, the first eligible draw wins.

Set `evaluation_context` to a stable identifier for the dataset revision, split and scoring rule (up to 512 characters). If omitted, the tool cannot distinguish datasets. Save the returned `experiment_id` with the scores. This identifier binds the declared context, location, base and target, calibration inputs, sampling settings and realized controls. It checks replay consistency, not the origin of externally supplied scores.

Verify the base hash, then temporarily substitute each decoded `replacement` separately at the same location, restoring the base between runs. IDs and base hashes use SHA-256 on row-major little-endian FP64 values. Save the request and replacements for exact replay. Evaluate the same held-out items externally and repeat the unchanged request with the saved `experiment_id` (required for comparison), `target_outcome` and `control_outcomes` (every control ID mapped to one higher-is-better score, e.g. mean margin gain). Both tails include ties. The plus-one estimates add one to numerator and denominator. They describe the chosen control distribution and cannot establish a mechanism.
