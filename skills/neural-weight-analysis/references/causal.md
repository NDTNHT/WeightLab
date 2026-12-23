# Controlled activation interventions

Run inference locally, not inside MCP. Use fresh, deterministic eval-mode forwards with caches disabled and no concurrent use. Score the correct semantic answer minus its strongest rival after remapping labels; ties count as unsuccessful. Join runs by item ID before submitting up to 4096 rows. Examples are synthetic.

## Donor patch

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

Hook an individual expert before mixing. For [N,H] outputs, token indexes a verified dispatch row, not a prompt position. Run intervention_run separately with factor=0, factor=1.5 and donor set to a matched replacement (factor=1). Record actual factors and selection at that site. For unselected items run unchanged controls; never silently substitute another dispatch row.

```json
{"expert_causal_contribution":{"expert":"layer.8.expert.2","split":"development","rows":[{"item":"q1","condition":"clean","selected":true,"baseline":0.8,"weakened":-0.1,"strengthened":1.0,"control":0.2},{"item":"q1","condition":"distractor","selected":true,"baseline":-0.1,"weakened":0.2,"strengthened":-0.3,"control":0.1}]}}
```

Compare routed effects separately from selection rates across up to 32 conditions. Positive baseline minus weakened suggests helpful output. Check unselected drift, replacement quality and changed routing. Validate on held-out items before generalizing.
