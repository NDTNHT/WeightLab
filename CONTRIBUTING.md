# Contributing to WeightLab

Use Python 3.11 or 3.12 and uv. Run these commands from the repository root.

```sh
uv sync --locked
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest -q -rs
uv build
```

The suite creates synthetic checkpoints and temporary databases. It exercises all tools through FastMCP and a real stdio subprocess. If your environment blocks local socket creation, use `uv run --locked pytest -k "not stdio"` for partial coverage. Run the full suite before release. The optional hook test requires PyTorch. CI runs it on Linux with a CPU build.

For a numerical change, include a small deterministic fixture, expected values from an independent calculation and a regression test. Document precision, error tolerance, bounds and failure modes. Update the skill examples when a tool interface changes.

For bug reports, include OS, Python version, dependency versions, the smallest synthetic reproducer and expected versus observed behavior. Remove private paths, credentials, prompts and proprietary tensor names. Keep model shards, captures and evidence databases outside version control. Review the staged diff before publishing.
