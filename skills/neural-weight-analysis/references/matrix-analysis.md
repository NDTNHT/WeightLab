# Checkpoint alignment and matrix geometry

## Screen for changes

Confirm both checkpoint identities with `checkpoint_summary`. Use `compare_layers` with `{"target_path":"/data/base","reference_path":"/data/original","query":"mlp","offset":0,"limit":25}` to screen same-name tensors against the reference selected by `reference_path`. Follow pagination for the requested scope. Track coverage, skipped tensors and shape mismatches. A page ranking only covers that page. For combined relative Frobenius error, divide the square root of summed squared distances by the square root of summed squared reference norms. Averaging per-tensor ratios gives different weighting.

## Check correspondence

Check the model revisions and tensor meanings before attributing an error to a specific neuron. Matching shapes can hide permuted vocabulary IDs, experts, attention heads or MLP channels. Verify fused gate/up order, transposition, conditioning inputs and any coordinate transformation. A consistent hidden-unit permutation across adjacent projections can preserve the function.

Treat automated alignment diagnostics as screening evidence. If correspondence is uncertain, describe differences in stored order or spectral geometry and leave semantic attribution open. Avoid reordering rows solely to minimize a measured error.

For aligned matrices call `compare_matrices`. The argument `reference` is the denominator for relative error. The nested `source` selects the file set. Omitting it selects the base even inside the reference argument.

```json
{"target_path":"/data/base","reference_path":"/data/original","reference":{"name":"model.layers.0.mlp.gate.weight","source":"reference"},"candidate":{"name":"model.layers.0.mlp.gate.weight","source":"base"},"k":2,"inputs":[[1,0,0,0],[0,1,0,0]]}
```

Omit `inputs` for geometry alone. The example probes two columns of a four-input matrix. For functional claims use representative aligned inputs with one row per observation and width equal to the selected columns. Compare output drift on the same rows. Relative error and cosine similarity can be undefined at zero norm. Use absolute error in that case. A high cosine can coexist with a large change in magnitude.

## Choose a spectrum

- For exact thin SVD, use `matrix_spectrum` with `{"target_path":"/data/base","matrix":{"name":"model.layers.0.mlp.experts.gate_proj.weight","expert":0},"k":2}`. The short axis must be at most 2,048 and long axis at most 65,536, within the direct selection limit. Reducing `k` limits reported components, leaving the full decomposition cost. The same size constraints apply to `compare_matrices`.
- For approximate leading components of a large full matrix, use `randomized_spectrum`. For example, `{"target_path":"/data/base","name":"model.layers.0.self_attn.q_proj.weight","source":"base","k":16,"seed":0,"oversampling":8,"iterations":2}` assumes both dimensions accommodate the requested subspace. Record seed and settings. Inspect approximation diagnostics and repeat with another seed or more iterations if the conclusion depends on small differences. Avoid extrapolating a complete numerical rank or condition number from a truncated spectrum.

For exact spectra, energy uses squared singular values. Stable rank measures total energy divided by leading energy. Effective rank uses entropy of normalized energies. Neither counts the number of useful neurons. Numerical rank depends on the threshold and input precision.

Inspect the gap at the last retained component in both matrices. Near a tie, small perturbations can rotate individual directions dramatically. For example, swapping the diagonal entries of `diag(1.000001, 1)` yields a 90° top-one angle at roughly 0.000001 relative error. Report the ambiguity and compare the complete cluster if possible. Check the actual common subspace dimension. Comparing two full ambient spaces yields zero angles even if weights differ.
