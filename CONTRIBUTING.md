# Contributing to FINN

First off — thank you for taking the time to contribute. FINN is an open
research codebase, and it gets better when people **fork it, improve it, and
contribute their improvements back here**. This document explains how to do that
cleanly, and what we expect in return.

> **TL;DR** — Fork → branch → change → test → open a Pull Request *against this
> repository*. Keep the copyright and license notices intact. Sign off your
> commits. Don't reupload the project as your own.

---

## Table of Contents

- [Our philosophy: contribute, don't re-claim](#our-philosophy-contribute-dont-re-claim)
- [Ways to contribute](#ways-to-contribute)
- [Development setup](#development-setup)
- [Project layout](#project-layout)
- [Coding standards](#coding-standards)
- [Tests](#tests)
- [Commit messages & sign-off (DCO)](#commit-messages--sign-off-dco)
- [Pull request process](#pull-request-process)
- [Licensing of contributions](#licensing-of-contributions)
- [Reporting bugs & requesting features](#reporting-bugs--requesting-features)

---

## Our philosophy: contribute, don't re-claim

This project is licensed under the **GNU Affero General Public License v3.0**
(AGPL-3.0; see [`LICENSE`](LICENSE)). That choice is deliberate:

- ✅ You are **encouraged** to fork, study, modify, and build on this work.
- ✅ You may use it in your own research, courses, and projects.
- ✅ If you improve it, please **open a pull request here** so everyone benefits.
- ⚠️ If you distribute *or host* a modified version, the AGPL requires you to
  **release your source under the AGPL as well** and to **preserve the original
  copyright and attribution** — this includes running it as a network/web
  service (the AGPL closes the "SaaS loophole").
- ❌ You may **not** strip the author's name, relabel the project as your own
  original work, or release a closed-source derivative.

In short: improvements live *here*, in the open, with credit intact. If you used
FINN, say so (see [Citation](#licensing-of-contributions)). Forking with credit
is welcome; copying without credit is not.

## Ways to contribute

You don't have to write code to help:

- 🐛 **Report bugs** — especially numerical/correctness issues (wrong prices,
  unstable training, NaNs). Use the bug report template.
- 📈 **New experiments** — additional models, payoffs, or PDEs (American options,
  jump diffusion, local volatility, more dimensions).
- 🧪 **Tests & benchmarks** — close gaps in coverage, add regression baselines.
- 📚 **Documentation** — clarify the math, fix typos, improve notebook narratives.
- ⚡ **Performance** — faster training, better samplers, vectorized residuals.
- 🔬 **Validation** — compare against new analytical/semi-analytical references.

## Development setup

Requires **Python 3.10–3.12**.

```bash
# 1. Fork on GitHub, then clone YOUR fork
git clone https://github.com/<your-username>/finn-option-pricing.git
cd finn-option-pricing

# 2. Add the upstream remote so you can stay in sync
git remote add upstream https://github.com/Vaibhavkkm/finn-option-pricing.git

# 3. Create an isolated environment
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# 4. Install the package + dev tooling in editable mode
pip install -e ".[dev]"

# 5. Install the pre-commit hooks (auto-format & lint on commit)
pre-commit install
```

Common tasks are wrapped in the [`Makefile`](Makefile):

```bash
make install      # editable install with dev extras
make test         # run the test suite
make lint         # ruff + format check
make format       # auto-format the code
make all          # format, lint, and test
```

## Project layout

```
src/            # Importable package (models, training, analytics, baselines)
notebooks/      # Numbered, runnable experiments (01 → 11)
tests/          # pytest suite (fast, deterministic, no GPU required)
figures/        # Generated plots (reproduced by the notebooks)
results/        # Saved CSVs / metrics
docs/           # Long-form explanation and design notes
```

Each `src/*.py` module is also runnable directly (`python -m src.analytical`)
for a quick smoke test.

## Coding standards

We aim for a senior-engineering bar. New code should:

- Target **Python 3.10+** and use **type hints** on public functions.
- Carry **NumPy-style docstrings** that match the implementation (a docstring
  that lies is a bug).
- Be **deterministic** when a `seed` is provided — seed *both* `numpy` and
  `torch` and document any remaining nondeterminism.
- Avoid duplicated logic — reuse shared helpers (e.g. `src.utils.get_device`,
  `src.utils.set_seed`) instead of copy-pasting.
- Be formatted and linted by **ruff** (config lives in `pyproject.toml`). The
  pre-commit hook does this automatically; CI enforces it.

Mathematical code carries extra responsibility: if you change a PDE residual, a
payoff, a boundary condition, or a Greek, **add or update a test that pins the
result against a trusted reference** (analytical formula, Monte Carlo with a
fixed seed, or finite difference).

## Tests

```bash
make test          # or: pytest -q
```

- Tests must be **fast** (the default suite runs in seconds) and **CPU-only** —
  do not require CUDA/MPS or long training runs in CI.
- Put slow/integration tests behind the `@pytest.mark.slow` marker so they're
  opt-in (`pytest -m slow`).
- Every bug fix should come with a regression test that fails before the fix.

## Commit messages & sign-off (DCO)

We use the [Developer Certificate of Origin](https://developercertificate.org/).
By signing off, you certify that you wrote the contribution (or have the right to
submit it) and agree to license it under the project's license.

Sign off every commit by adding `-s`:

```bash
git commit -s -m "fix: correct vega scaling in greeks()"
```

This appends a `Signed-off-by: Your Name <you@example.com>` trailer. Commits
without a sign-off may be asked to amend.

Please follow [Conventional Commits](https://www.conventionalcommits.org/) for
the subject line:

```
feat:     a new capability
fix:      a bug fix
docs:     documentation only
test:     adding or fixing tests
perf:     a performance improvement
refactor: a non-behavioural code change
chore:    tooling, build, or housekeeping
```

## Pull request process

1. Sync your fork with `upstream/main` before you start.
2. Create a topic branch: `git checkout -b fix/greeks-vega-scaling`.
3. Make focused changes — one logical change per PR.
4. Run `make all` locally; make sure tests and lint pass.
5. Update [`CHANGELOG.md`](CHANGELOG.md) under the **Unreleased** heading.
6. Push to your fork and open a PR **against `Vaibhavkkm/finn-option-pricing:main`**.
7. Fill in the PR template and link any related issue.
8. A maintainer reviews; address feedback by pushing more commits to the branch.

CI must be green before a PR can be merged. Be kind in review — see the
[Code of Conduct](CODE_OF_CONDUCT.md).

## Licensing of contributions

- Contributions are accepted under the project's **AGPL-3.0** license.
- You **retain copyright** to your contribution; you grant the project the right
  to distribute it under the AGPL. Contributors are credited in the Git history
  and may be added to [`AUTHORS.md`](AUTHORS.md).
- Do **not** add code you don't have the right to relicense under the AGPL
  (no copy-pasting from incompatible-licensed sources).

If you use FINN in academic work, please cite it — see
[`CITATION.cff`](CITATION.cff) and the citation block in the [README](README.md).

## Reporting bugs & requesting features

- Search [existing issues](https://github.com/Vaibhavkkm/finn-option-pricing/issues)
  first.
- For **security-sensitive** reports, follow [`SECURITY.md`](SECURITY.md) instead
  of opening a public issue.
- Otherwise, open an issue using the appropriate template and include enough
  detail to reproduce (parameters, seed, environment, expected vs. actual).

Thanks again for contributing. 🚀
