# Track a paired evaluation

Add the same top-level `target_path` to each record call below. Only save records when explicitly requested. For an unsaved comparison, use `paired_evaluation`. The example grades below are synthetic.

## 1. Save the plan

Call `save_manifest` with these arguments **before** grading:

```json
{
  "manifest": {
    "schema_version": "weightlab.manifest.v1",
    "model_revision": "weights-r8", "tokenizer_revision": "tokens-r3",
    "dataset": "arithmetic", "dataset_revision": "r2", "split": "test",
    "item_ids": ["sum-1", "sum-2"], "seed": 42, "precision": "bf16",
    "grading_rule": "exact integer, grader v1", "trials": 1,
    "intervention": "block 3 expert 7 output scaled by 0.98, runner r4"
  }
}
```

Use either a description of an external `intervention` or a saved `patch` ID, never both. For a patch, the server replays the recipe against the requested target before saving the plan, accepting grades and exporting. Precision here describes inference; edit precision is in the recipe. Use stable revisions, an integer seed from 0 through 2^53−1, and 1–4,096 distinct opaque item IDs (at most 64 characters each). The split is `calibration`, `development` or `test`. Set `trials` to the total number of prespecified comparisons. Use separate plans and untouched items for confirmation after selection.

The returned `manifest_id` binds all declared fields, including item order, to the current checkpoint identity (metadata, filenames, sizes, timestamps and headers). To verify **all file contents**, set `checkpoint_sha256` to the `content_sha256` from `checkpoint_digest`. This opts into an expensive full read on each operation. If relevant, record the `experiment_id` from `random_control_distribution` as `control_experiment_id`. This is a caller-declared reference, not a stored control set or proof of correspondence. Keep the original control request and results separately.

## 2. Save paired outcomes

Keep the exact returned manifest ID with the external run. In the next two requests, replace the bracketed values with the returned IDs. Call `save_outcomes`:

```json
{
  "manifest_id": "<manifest_id>",
  "grades": {
    "sum-2": {"baseline": true, "edited": true},
    "sum-1": {"baseline": false, "edited": true}
  }
}
```

Keys must cover exactly the planned items. Use JSON booleans, not numbers. Pairing uses IDs, not object order. The tool returns an `outcome_id` and the same paired statistics as `paired_evaluation` (here one repair). Identical submissions reuse IDs; different grades create separate records, not overwrites. A matching ID cannot authenticate external grades, model revisions or data provenance.

## 3. Export the chosen result

Call `export_experiment`:

```json
{"manifest_id": "<manifest_id>", "outcome_id": "<outcome_id>"}
```

The read-only response is a `weightlab.report.v1` JSON object with the checkpoint identity, IDs, plan, optional patch recipe, per-item grades and summary. Omit `outcome_id` for just the plan and recipe; no latest run is inferred. Save the response in your client. Do not share private identifiers or recipe details inadvertently. For clients with small response limits, use `read_record` to page through individual records. Use `search_evidence` with the manifest ID to find linked outcomes. Use `compare_records` for evidence or patches, not plans or grade sets.
