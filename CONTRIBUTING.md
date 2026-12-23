# Contributing to WeightLab

Use Python 3.11–3.14 and uv. Run these commands from the repository root.

```sh
uv sync --locked
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest -q -rs
uv build
```

The suite creates synthetic checkpoints and temporary databases. It exercises FastMCP in process and over stdio. For new tools, verify discovery before opening any checkpoint. Test consecutive calls on unrelated targets, including a single SafeTensors file with no model configuration. An unsupported execution request should explain its missing requirements and leave the same tools available for the next call. If your environment blocks local socket creation, use `uv run --locked pytest -k "not stdio"` for partial coverage. Run the full suite before release. The optional hook tests require PyTorch. CI runs both observation and causal intervention tests on Linux with a CPU build. To reproduce in a disposable development environment after syncing, run:

```sh
uv pip install torch==2.10.0+cpu --index-url https://download.pytorch.org/whl/cpu
uv run --no-sync pytest -q -rs
```

Use `--no-sync` for this run because PyTorch is not a core dependency.

For a numerical change, include a small deterministic fixture, expected values from an independent calculation and a regression test. Document precision, error tolerance, bounds and failure modes. Update the skill examples when a tool interface changes.

For bug reports, include OS, Python version, dependency versions, the smallest synthetic reproducer and expected versus observed behavior. Remove private paths, credentials, prompts and proprietary tensor names. Keep model shards, captures and evidence databases outside version control. Review the staged diff before publishing.

## CI and releases

[GitHub Actions](https://github.com/NDTNHT/WeightLab/actions/workflows/ci.yml) checks pushes, pull requests and manual runs. Linux covers Python 3.11–3.14, Windows covers 3.11 and 3.12. The Linux 3.12 job runs the entire suite with CPU PyTorch. No private models, local MCP configuration or GPU credentials are needed. Download test reports for seven days and the verified distributions for fourteen days from the run page.

To release, update the project version in `pyproject.toml`, run `uv lock`, commit both files and wait for green checks on `main`. From that clean commit, substitute the actual version for `X.Y.Z`:

```sh
git tag -a vX.Y.Z -m "WeightLab X.Y.Z"
git push origin refs/tags/vX.Y.Z
```

Only a newly pushed version tag matching the package on a commit in main history can publish. All checks must pass again. The release job downloads the tested wheel and source archive, verifies their SHA-256 checksums, checks that the tag still points at the tested commit, and publishes them with `SHA256SUMS` and generated notes to GitHub Releases. It never publishes to PyPI. Manual runs and ordinary branch pushes cannot release. Do not move a published tag; use a new version for fixes.
