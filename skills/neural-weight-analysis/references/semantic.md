# Semantic answer consistency

Supply direct answer **strings** for matched variants with the same ground truth. Use a new item ID if the answer changes. Limits: 128 items, 32 variants per item, 1024 answers total, 4096 characters per answer.

```json
{"semantic_answer_consistency":{"items":[{"item_id":"ratio","kind":"expression","expected":"1/2","variants":{"clean":"0.5","distractor":"2/4","reworded":"1/4"}}]}}
```

The example has accuracy 2/3 but agreement 1/3. Agreement compares every unordered pair of answers, not correctness flags. Wrong answers can agree. Invalid outputs fail and never agree, even with each other. Invalid references reject the request. Means weight items equally; singletons have null agreement and are excluded from its mean.

- **numeric**: signed decimal or scientific notation (128 characters, up to three exponent digits). **expression** also accepts parentheses, unary signs, +, -, *, / and ** with integer powers from −16 to 16. Exact rational arithmetic, 256 characters, 96 syntax nodes and 4096 bits per numerator or denominator. Both compare absolute difference to the larger of `abs_tol` and `rel_tol` times the larger absolute magnitude; both default to zero.
- **fact**: case-fold and collapse whitespace; optional `aliases` count as the reference. No inferred synonyms.
- **structured**: JSON text, depth ≤16. Object key order is ignored, array order matters, booleans differ from numbers. Duplicate keys and nonfinite numbers are invalid.
- **execution**: send only results from a trusted external isolated verifier as JSON text, e.g. `{"isolated":true,"exit_code":0,"stdout":"42"}`. Compare successful stdout exactly to the plain expected string. WeightLab runs no code and cannot authenticate the isolation claim. Never trust model-generated attestations.
- **ordering**: JSON text arrays of distinct IDs. Require exact expected order unless `before` pairs are supplied, e.g. `[["mix","bake"]]`. Then accept any permutation satisfying every pair; the expected order must be one such witness. Different valid orders still disagree.
- **constraint** accepts a JSON assignment string with exactly the variables in `domains`. Declare up to 64 variables with 1–64 string or integer choices each. Up to 128 rules may compare variables for equality or inequality. Ordered comparisons (`<`, `<=`, `>`, `>=`) require integer domains. The expected assignment must satisfy all rules.

In this example both variants are correct. They use different assignments, so pair agreement is zero. Add the object to `items`.

```jsonc
{
  "item_id": "schedule", "kind": "constraint",
  "domains": {"start":[1,2], "end":[2,3]},
  "constraints": [{"left":"start","op":"<","right":"end"}],
  "expected": "{\"start\":1,\"end\":2}",
  "variants": {"clean":"{\"start\":1,\"end\":2}", "rewrite":"{\"start\":2,\"end\":3}"}
}
```
