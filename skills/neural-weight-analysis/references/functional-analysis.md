# Functional analysis

## Captures and matched rows

For named observations, call `tensor_inventory` with `{"target_path":"/data/base","captures_path":"/data/traces","source":"captures","query":"noisy"}`. Include both paths on the analysis request. Use `analyze_capture` to keep data local. Inside a capture selector supply its name and optional slice, leaving `source` at the default. Capture arguments already select the capture source.

```json
{"target_path":"/data/base","captures_path":"/data/traces","analysis":"contrast","observed":{"name":"noisy"},"reference":{"name":"clean"}}
```

For inline observations use `activation_summary` for a distribution or `activation_contrast` for observed minus reference. For instance, these two matched pairs illustrate the argument structure.

```json
{"observed":[[1,2],[3,4]],"reference":[[1,1],[2,4]]}
```

Match prompt IDs, token positions, feature order, module boundary and model state. Shape checks cannot establish row identity. Aggregate correlated tokens within independent prompts or documents before interpreting uncertainty. Keep small samples descriptive. Feature-wise simultaneous intervals within one call do not cover an adaptive search across many layers or runs. Differences associated with successes and failures can reflect difficulty or length. Check [interpretation](interpretation.md) before making behavioral claims.

## Router observations

Call `routing_summary` with full, normalized pre-truncation probabilities and the actual routing `k`.

```json
{"probabilities":[[0.5,0.3,0.2],[0.2,0.6,0.2]],"reference":[[0.5,0.2,0.3],[0.2,0.6,0.2]],"k":2}
```

For named probabilities use `analyze_capture` with `{"target_path":"/data/base","captures_path":"/data/traces","analysis":"routing","observed":{"name":"router"},"k":2}`. Check expert order and tie-breaking. WeightLab favors lower IDs at ties. Small selection margins can change the top-k set with little probability drift. Check for model-specific routing biases, capacity rules or grouped selection before equating these results to actual dispatch. Router weight rows alone are insufficient to estimate traffic.

## Isolated expert replay

Use `expert_replay` only for verified bias-free SwiGLU with gate/up shaped [intermediate, hidden] and down shaped [hidden, intermediate]. Confirm gate/up order for fused projections. Select corresponding intermediate rows in gate/up and columns in down. An isolated subset excludes the remaining channels.

```json
{"target_path":"/data/base","gate":{"name":"model.layers.0.mlp.experts.gate_proj.weight","expert":0},"up":{"name":"model.layers.0.mlp.experts.up_proj.weight","expert":0},"down":{"name":"model.layers.0.mlp.experts.down_proj.weight","expert":0},"inputs":[[1,0,0,0],[0,1,0,0]],"neuron":1,"factor":0}
```

This ablates one channel on two synthetic input rows. Use real aligned expert inputs for real observations. A donor supplied in `other_inputs` replaces the selected feature before scaling. Report baseline, edited output drift and the matched random control when available. A single seeded direction is a sanity check. Replay excludes routing, residual paths and later layers, so it cannot establish a full-model quality change.

For contrast calls, pass one string in `groups` per matched row to average differences within each prompt or document. Each group receives equal weight. Set `trials` to the number of planned contrasts. The correction covers all features times trials. Intervals are withheld below 30 independent units. Larger samples still require defensible independence and distributional assumptions.
