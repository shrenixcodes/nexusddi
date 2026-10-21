# Troubleshooting

Everything in this file was hit for real while building this project, not anticipated
speculatively.

## `pip install` tries to build NumPy from source and fails with "NumPy requires GCC >= 8.4"

**Cause:** NumPy only publishes prebuilt wheels for newer Python versions starting at a certain
NumPy release. If your `pyproject.toml` pins a NumPy range below that (this project originally
pinned `numpy>=1.26,<2.1`), and you're on a newer Python (3.13+), pip can't find a matching
wheel and falls back to building from source -- which then fails on an old or missing
C/C++ toolchain.

**Fix:** widen the pin to a NumPy range that actually has wheels for your Python version
(`numpy>=2.1,<3.0` is what both `backend/pyproject.toml` and `ml/pyproject.toml` use now).
Verify with:

```bash
pip install --only-binary=:all: "numpy>=2.1,<3.0"
```

If that still fails, your Python version is newer than any released NumPy wheel supports yet;
use an older Python (3.11 or 3.12) instead.

## `pip install -e .` fails with "Multiple top-level packages discovered in a flat-layout"

**Cause:** setuptools' automatic package discovery gets confused when a project root has
several sibling directories that each contain an `__init__.py` (for example `ml/`'s
`preprocessing/`, `graphs/`, `models/`, `training/`, `evaluation/`, `explainability/`), and
can't tell which ones you meant to ship as packages.

**Fix:** declare the package list explicitly in `pyproject.toml`:

```toml
[tool.setuptools]
packages = ["preprocessing", "graphs", "models", "training", "evaluation", "explainability"]
```

(`backend/pyproject.toml` has the same fix with `packages = ["app"]`, for the same reason --
`tests/` also has an `__init__.py` and would otherwise be treated as a second top-level
package.)

## `npm run build` fails with `The token '&&' is not a valid statement separator`

**Cause:** this is a PowerShell error, not an npm or Vite error. It happens when npm's
`script-shell` config is set to `powershell.exe` (check with `npm config get script-shell`) --
PowerShell 5.1 doesn't support `&&` as a command separator the way `cmd.exe`, `bash`, or a
Linux container's `/bin/sh` do.

**Fix options:**
- `npm config delete script-shell` to fall back to the platform default (`cmd.exe` on
  Windows, which does support `&&`), or
- run the two steps separately: `npx tsc -b` then `npx vite build` (this is what
  `frontend/Dockerfile` does, since a container's shell may differ from your host's).

This does not affect CI or Docker: GitHub Actions runners and the Linux-based
`node:20-alpine` build stage both use a POSIX shell where `&&` works natively.

## Backend tests skip with "ml data pipeline has not been run"

**Cause:** several backend tests (e.g. predicting on a real known drug pair) need
`ml/data/processed/drug_id_index.json` to exist, which only happens after running
`ml/scripts/prepare_data.py`. They are marked `@requires_data` and skip with an explicit reason
rather than failing or being silently omitted -- this is intentional, not a bug, in CI
environments that don't run the full (network-dependent) data pipeline.

**Fix (optional, for full coverage):** run `python ml/scripts/prepare_data.py` and
`python ml/training/train.py` before running backend tests.

## `docker compose build` fails with "failed to connect to the docker API ... dockerDesktopLinuxEngine"

**Cause:** Docker Desktop's daemon isn't running, even though the `docker` CLI is installed.

**Fix:** start Docker Desktop and wait for it to report "running," then retry. `docker info`
should show a `Server:` section without a connection error. This project's `compose.yaml` was
syntax-validated with `docker compose config` (which doesn't need a running daemon) but not
build-verified end-to-end for exactly this reason during development -- verify a build locally
before relying on the images.

## UniChem or PubChem resolution is slow or returns fewer drugs than expected

**Cause:** both are free public APIs with no SLA; `ml/preprocessing/resolve_structures.py` and
`resolve_names.py` use a small thread pool and short per-request delay to stay well under any
reasonable rate limit, which means resolving ~600 drugs can take a few minutes. Not every
DrugBank ID resolves (withdrawn/merged entries, or ones UniChem hasn't indexed) -- this is
expected and recorded in `structures.provenance.json`, not a failure to fix.

**Fix:** none needed; re-running with `--force` will retry, but some fraction of IDs will
reliably never resolve. Lower `sampling.max_drugs` in `ml/configs/data.yaml` for a faster,
smaller run during development.
