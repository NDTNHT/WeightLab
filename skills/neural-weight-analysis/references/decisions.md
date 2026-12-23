# Decisions and answer permutations

Pass the value under each tool name as MCP arguments. Supply higher-is-better scores, e.g. logits for single-token candidates. Keep the same score units across variants. Each array is in physical display order, not alphabetical order.

```json
{"answer_position_bias":{"questions":[{"item":"sum","correct":"four","variants":[
  {"answers":["three","four"],"labels":["A","D"],"scores":[0,1]},
  {"answers":["three","four"],"labels":["D","A"],"scores":[1,0]},
  {"answers":["four","three"],"labels":["A","D"],"scores":[0,1]},
  {"answers":["four","three"],"labels":["D","A"],"scores":[1,0]},
  {"answers":["four","three"],"labels":["1","2"],"scores":[0.05,0],"system":"digits"}
]}]}}
```

The `label_vs_last` counts use only decisive trials where the given label is not last. A missing label has no such evidence. Do not sum across labels: one trial can contribute to several comparisons.

Within each contrast, `margin_last_minus_nonlast` measures the signed shift for pairs where the correct answer moves into or out of last position, always subtracting its non-last margin from its last margin. Check `correct_last_pairs` for coverage. Moving an answer at fixed display labels also changes its label. Compare with moving labeled options together to check that confound.

Both system contrasts hold semantic answer order fixed. `system_change` also holds the displayed labels fixed. `system_and_label_change` covers changes to both the system and the labels (including label order). The digits example above contributes two mixed pairs and no system-only pairs. Do not attribute a mixed shift to the system alone.

The first four choices all follow D, but only two follow the last position. Compare relabel-only pairs with pairs that move labeled options together: holding answer order fixed cannot distinguish a semantic preference from a position preference. If there are no matched pairs, stability is null. Reorder-only pairs measure absolute correct-margin distortion at fixed labels. Use the same system name for permutations of one alphabet. Counterbalance all three factors across items. Descriptive rates weight presentations and pair contrasts weight pairs, not independent questions. Ties are non-wins for strict accuracy and excluded from choice rates. Uncertainty means the top two scores differ by at most uncertainty_gap.

Use 2–32 options, 2–64 variants per item, at most 1,024 distinct items and 4,096 presentations, 16 systems and 128 labels. Scores and margins are finite and bounded by 1e30 in magnitude.

```json
{"decision_boundary_sensitivity":{"pairs":[{"item":"sum","baseline":-0.05,"edited":0.5},{"item":"order","baseline":1.2,"edited":0.05}],"threshold":0.1,"split":"development"}}
```

Within each baseline group, `edited_counts` splits outcomes into the same four categories after the edit. Check transitions from high to low confidence even when correctness stays the same.

Use one pair per independent question (up to 4,096), not one per token or rotation. The signed margin is correct minus best alternative. Zero is not a win. Low confidence means absolute baseline margin at most threshold, not a calibrated probability. Here one answer is repaired but the other loses 1.15 despite remaining correct. Inspect worst declines, quantiles and subgroup counts; empty distributions are null. Set trials to the total number of prespecified comparisons for adjusted paired accuracy statistics, not for descriptive margin quantiles.
