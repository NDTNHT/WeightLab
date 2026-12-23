# Matched decoder traces

Use one pair per unique question, at the same decision point before the answer. Align both state tensors as [increasing blocks, item IDs, features], up to two million values per condition. Margin = correct semantic score minus best alternative. All deltas are variant minus clean.

## Representation invariance

Supply **final** semantic margins in item order after undoing any label permutation. Run separately for rotations, irrelevant clauses, length-matched neutral clauses, variable renaming, numerical substitutions and logical rewrites. Verify equivalent meaning and update ground truth when numbers change.

```json
{"representation_invariance":{"blocks":[8],"item_ids":["q1","q2","q3"],"clean":[[[1,0],[1,0],[1,0]]],"variant":[[[1,0],[0,1],[-1,0]]],"clean_margins":[1,1,1],"variant_margins":[1,0,-1],"transformation":"variable renaming"}}
```

Here greater cosine distance predicts a lower margin in the sample (r = −1). Both tools report per-block Pearson correlations across questions for cosine distance and L2 drift. Cosine excludes zero vectors; correlations are null for fewer than three valid pairs or constant inputs. Different representations can preserve meaning. Check associations on held-out items.

## Layerwise semantic margin

Both drift analyses return `*_loo_r2` for each block. Each fit leaves one question out and predicts its margin delta from drift. A positive value beats the training-fold mean in squared error. A negative value does worse. Fewer than four independent pairs, a constant outcome or insufficient predictor variation in any fold gives null. Layer selection still needs a separate validation set.

Supply residuals **before** final normalization. Match the model's rmsnorm or layernorm, epsilon (default 1e-5), norm_weight, norm_bias and head_bias (defaults: unit gain, zero biases). Use 2–32 single-token candidate output rows. Each order lists semantic IDs in head-row order for each question.

```json
{"layerwise_semantic_margin":{"blocks":[4,9],"item_ids":["q"],"clean":[[[3,1]],[[3,1]]],"variant":[[[1,3]],[[3,1]]],"head":[[1,0],[0,1]],"correct":["red"],"clean_order":[["red","blue"]],"variant_order":[["blue","red"]],"normalization":"rmsnorm"}}
```

Red keeps its lead at block 4 despite a label swap, then loses it at 9. A tie is not a lead. Correlations here use **same-block** lens deltas. A widening gap suggests an interval to test, not a causal block: intermediate states may be poorly calibrated for the final head.

`clean_leads` and `variant_leads` track gains and losses within each condition since the previous sampled block. `lost_lead` and `gained_lead` compare clean to variant at the current block. A transition between sampled blocks cannot identify which intervening block caused it.

## Read traces from SafeTensors

Start the server with `--evaluation --captures DIR`. Find tensor names with `tensor_inventory` (`source: "captures"`). Supply exact names, not paths. Both tools remain listed in evaluation mode without a capture directory, but calls then fail. They read whole named tensors without returning raw states or modifying files.

For example, store the two residual arrays and candidate head from the layerwise example as floating-point tensors named `trace.clean`, `trace.variant` and `trace.head`. Pass the inner object of each example to the corresponding tool:

```jsonc
{"capture_representation_invariance":{"blocks":[4,9],"item_ids":["q"],"clean":"trace.clean","variant":"trace.variant","clean_margins":[1],"variant_margins":[-1],"transformation":"rotation"}}
```

```jsonc
{"capture_layerwise_semantic_margin":{"blocks":[4,9],"item_ids":["q"],"clean":"trace.clean","variant":"trace.variant","head":"trace.head","correct":["red"],"clean_order":[["red","blue"]],"variant_order":[["blue","red"]],"normalization":"rmsnorm"}}
```

The first example has a final margin change of −2; the second loses the lead at block 9. Block and item IDs **label all rows in storage order**, not a subset. Confirm alignment externally. Supply margins, mappings and optional affine vectors inline as above.

Use F16, BF16, F32 or F64 tensors with finite values of magnitude at most 1e30. Both states must have equal shape [1–256 blocks, 1–1024 items, 1–32768 features] and at most 2,000,000 values each. The head must have 2–32 rows and the same width. For larger runs, export smaller block groups with identical item order; differences from the previous layer reset on each call.

Save the request with the report. `capture_checkpoint` identifies the configured capture inventory (metadata, not all contents). Per-role `provenance` includes tensor name, shard, shape, stored dtype and SHA-256 over row-major stored tensor bytes before conversion to FP64.
