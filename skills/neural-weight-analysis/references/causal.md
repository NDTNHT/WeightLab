# Controlled activation interventions

Run inference locally, not inside MCP. Use fresh, deterministic eval-mode forwards with caches disabled and no concurrent use. Score the correct semantic answer minus its strongest rival after remapping labels; ties count as unsuccessful. Join runs by item ID before submitting up to 4096 rows. Examples are synthetic.

## Donor patch

Use `patch_trial` to collect one complete row with seven local forwards. The clean and noisy callbacks each return the margin for the same semantic answer. The third callback runs an unrelated prompt matched for format and position. Only its activation is used.

```python
from weightlab.runtime import patch_trial
from weightlab.causal import counterfactual_patch

row = patch_trial(
    block,
    "q1",
    clean_forward,
    noisy_forward,
    unrelated_forward,
    token=-1,
    donor_token=-1,
    control_token=-1,
    features=[0, 2],
)
report = counterfactual_patch("block.9 residual", [row], "development")
```

For a whole residual or a full pre-selection router probability vector, omit `features`. Replacing only part of a probability vector may invalidate its sum. For an exposed recurrent state use `call` to select the step and `output_index` for the state in a plain tuple. Reset recurrent state before every forward.

For explicit attention outputs set `head=3, head_axis=2` on [batch, tokens, heads, width] or `head_axis=1` on [batch, heads, tokens, width]. For an activation subspace pass a floating PyTorch matrix as `basis` instead of `features`. Its rows must be orthonormal to absolute tolerance 1e-5, with at most 128 rows and 1,048,576 entries. For recipient x, donor d and row basis Q, the patch computes `x + ((d - x) @ Q.T) @ Q` in FP32 (FP64 for FP64 activations), then restores the activation dtype. Use a basis defined independently of evaluation items.

Compare `restored_only_by_patch` with `restored_only_by_control` on eligible failures. Their difference divided by eligible count gives `net_restoration_rate`. Check `restored_with_identity_flip` before attributing a repair to the donor. The all-item deltas also include initially correct recipients.

### Individual passes

In your trusted PyTorch process, supply zero-argument callbacks that return full-model margins:

```python
from weightlab.runtime import intervention_run

clean, donor = intervention_run(block, clean_forward)
baseline, original = intervention_run(block, noisy_forward)
patched, _ = intervention_run(block, noisy_forward, donor=donor, features=[0, 2])
identity, _ = intervention_run(block, noisy_forward, donor=original, features=[0, 2])
reverse, _ = intervention_run(block, clean_forward, donor=original, features=[0, 2])
```

Repeat the patch with an unrelated matched donor for control. Align batch, module, call and semantic token (not necessarily absolute position). The hook clones patched outputs and removes itself on exit. Select a zero-based call, token (default last), optional plain tuple output_index and hidden features. Omit features for whole residuals or normalized router distributions. Use an exposed pre-mixing head slice, not arbitrary coordinates after projection. Fused internals require an external adapter.

```json
{"counterfactual_patch":{"target":"block.9 residual","split":"development","rows":[{"item":"q1","baseline":-0.4,"donor":0.6,"patched":0.3,"control":-0.2,"identity":-0.4,"reverse":-0.1}]}}
```

Restoration requires baseline ≤ 0 and donor > 0. Gap recovery divides summed patch gains by summed donor gaps on those pairs only; it is unclipped and null for negligible gaps. Check optional identity drift and reverse losses before interpreting recovery. A donor can leak the answer.

## Expert output

```python
from weightlab.runtime import expert_trial, intervention_run

_, replacement = intervention_run(expert, matched_forward, token=control_row)
row = expert_trial(
    expert,
    "q1",
    noisy_forward,
    selected=True,
    token=dispatch_row,
    replacement=replacement,
    condition="distractor",
)
```

For a verified unselected item pass `selected=False` and omit the replacement. The helper repeats the unchanged callback four times to measure drift. Keep weak and strong factors fixed across rows and pass the same values to the analyzer. Defaults are 0 and 1.5.

Reuse an item ID across conditions only for the same matched question. `matched_conditions` pairs conditions alphabetically, shows routing overlap and measures baseline minus each intervention on jointly routed questions. A positive-to-negative change under weakening means the intact expert helped in the first condition and hurt in the second. Zero effects do not count as sign reversals. A pair with no jointly routed items has an empty effects object.

Hook an individual expert before mixing. For [N,H] outputs, token indexes a verified dispatch row, not a prompt position. Run intervention_run separately with factor=0, factor=1.5 and donor set to a matched replacement (factor=1). Record actual factors and selection at that site. For unselected items run unchanged controls; never silently substitute another dispatch row.

```json
{"expert_causal_contribution":{"expert":"layer.8.expert.2","split":"development","rows":[{"item":"q1","condition":"clean","selected":true,"baseline":0.8,"weakened":-0.1,"strengthened":1.0,"control":0.2},{"item":"q1","condition":"distractor","selected":true,"baseline":-0.1,"weakened":0.2,"strengthened":-0.3,"control":0.1}]}}
```

Compare routed effects separately from selection rates across up to 32 conditions. Positive baseline minus weakened suggests helpful output. Check unselected drift, replacement quality and changed routing. Validate on held-out items before generalizing.
