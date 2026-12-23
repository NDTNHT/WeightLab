# Interpreting evidence

Choose the strongest conclusion the observations support.

| Observation | Defensible conclusion | Additional evidence needed |
|---|---|---|
| Different storage digests | Selected bytes differ | Decode and compare scale grids to quantify numerical drift |
| A larger norm or changed spectrum | This matrix differs under the chosen metric | Matched inputs to test output drift |
| Different activations on matched rows | The measured features differ in this sample | Controlled interventions to isolate an effect |
| A changed isolated expert output | This intervention changes the local computation on these inputs | Full-model evaluation to assess downstream behavior |
| A positive development-set delta | The candidate warrants confirmation | Frozen candidate on untouched examples and regression domains |

For an open investigation, define a comparison population and potential confounders before selecting extremes. Check an apparent anomaly against neighboring layers with matching roles and precision. Keep results from exploratory searches separate from confirmation. When a selection, sample or page is incomplete, report the coverage and avoid generalizing to the whole checkpoint.

## Optional downstream evaluation

Use only when the user asks for a behavioral objective and the server exposes the evaluation tools via `--evaluation`. WeightLab consumes externally graded outcomes. It does not run full-model inference or grade answers.

For `paired_evaluation`, align identical item IDs in identical order and use matched decoding budgets, seeds and grading criteria. Track dataset versions and exclusions. Use independent examples as units. The following small example shows the call shape only.

```json
{"baseline":[false,true],"edited":[true,true],"split":"development","trials":1}
```

Supply the total prespecified comparison count for `trials`. Report gains, regressions, paired accuracy change, uncertainty and assumptions. A correction for a fixed grid cannot repair adaptive test reuse. Use `rank_candidates` on calibration or development splits, then evaluate a frozen candidate once on untouched items. Inspect domain regressions separately. With `expert_interaction` align all four conditions on the same examples and report the interaction on the measured accuracy scale.

If independence, alignment or held-out status cannot be established, label the result exploratory. An observed accuracy gain does not establish a specific internal mechanism.
