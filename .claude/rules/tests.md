---
paths:
  - "tests/**"
  - "packages/*/tests/**"
  - "conftest.py"
---

# Tests

## What enforces them

Most rules here are tests, so CI tells you when one breaks. Read a test's docstring before changing what it checks.

| Test | Enforces |
|---|---|
| `tests/test_public_api.py` | Each package root lists its public modules and has no other submodule but `_src`; each module's `__all__` is unique and importable; gauss-flows-maps never imports gauss-flows-models; every exported name has a `docs/api` entry and every entry is exported |
| `tests/test_capabilities.py` | `docs/api/capabilities.md` is current; no name is bound to two different objects, or shadows an upstream name |
| `tests/test_docstrings_render.py` | No reStructuredText in docstrings; `Examples:` (plural) with `>>>` or fenced code, so mkdocstrings renders them |
| `tests/test_dependency_rules.py` | geostack's dependency rules (generated; never edit) |
| `packages/*/tests/test_transforms_*.py`, `packages/gauss-flows-maps/tests/test_continuous_affine_coupling.py`, `packages/gauss-flows-models/tests/test_ffjord.py` | Round trips (`x → y → x`), log-dets that cancel between directions and match `slogdet` of the Jacobian, shapes, `jit` and `vmap` |
| `packages/gauss-flows-models/tests/test_survae_base.py`, `packages/gauss-flows-models/tests/test_flows*.py` | The SurVAE flags and `SurVAEFlow`'s exact and lower-bound `log_prob`, the factories and the filters |
| `tests/test_build_docs.py` | The two-tool docs pipeline: inventory parsing, anchor repair, link checking, the inventory port and the absolute nav URL in `docs/myst.yml` |
| `[tool.coverage.report] fail_under = 80` | Coverage of both packages' `src/`, combined over CI's four shards in the `coverage` job (and `uv run poe test-cov`) |
| `--strict-markers` (`addopts`) | Only the registered markers (`docs`, `slow`, `integration`, `validation`) exist |
| ruff (`select = E, F, I, UP, B, SIM, RUF`), ty | Lint (the whole repo, notebook code cells included), format, types on both packages' `src/` and `scripts` (with the `[tool.ty.rules]` suppressions tracked in #19) |

Docstring examples are not collected as doctests: three of them import `gaussx`, and the whole set takes about a minute. `tests/test_docstrings_render.py` checks that they render.

### Test tiers

The tiers, their names and the workflows are the same in every repository of the stack; the rules are in geostack's [testing strategy](https://github.com/jejjohnson/geostack/blob/main/docs/design/testing_strategy.md).

- **Unmarked (unit):** offline, deterministic, at most 5 s. The job summary lists every test over that, and CI fails one that takes over 10 s in a file the pull request changes. The margin is for slow runners and for compilation, which the first test to need a function pays for.
- **`@pytest.mark.docs`:** reads a README, a docs page, a notebook or a skill card. A docs-only pull request runs only these, so CI fails an unmarked test that opens such a file.
- **`@pytest.mark.slow`:** correct but over 5 s (training loops, large-sample convergence checks). Make it smaller first. For a parametrised test, mark only the expensive cases (`pytest.param(64, marks=pytest.mark.slow)`).
- **`@pytest.mark.integration`:** an end-to-end workflow (build a model, fit it, evaluate it), or several stack libraries together.
- **`@pytest.mark.validation`:** compares with a reference outside the repository: published numbers, data, another implementation.

| Event | Tiers |
|---|---|
| Pull request | unit and docs, by what changed |
| Pull request with the `ci:full` label | slow and integration too |
| Push to main, or `gh workflow run ci.yml --ref <branch>` | unit, docs, slow, integration |
| Weekly (`full-tests.yml`) | all, on the lowest and the newest Python |

The unit tier runs in four shards; a `coverage` job combines their data and applies `fail_under` in `pyproject.toml`. A failure on main files an issue labelled `ci-failure`, and the next run that passes the same tests closes it. `uv run --script .github/scripts/ci.py plan origin/main` shows what a branch would run. What differs from other repositories goes in `[tool.geostack.ci]` in `pyproject.toml`; `ci.yml`, `full-tests.yml`, `stack-top.yml` and the `ci*.py` scripts are synced from pypackage_template and are never edited here.

### Tests that assert on random draws

The root `conftest.py` gives every test, in `tests/` and in both packages' `tests/`, the fixed keys `key` (`jr.key(42)`) and `key2` (`jr.key(123)`) and the small datasets `data_2d` and `data_4d` drawn from them.

- **Incidental randomness** (any draw would do): use a fixed key, so a failure reproduces.
- **Sampling behaviour under test** (a Monte Carlo estimate, a statistical property): bound the statistic by its own sampling distribution (a number of standard errors, a test's p-value floor), not by a tolerance tuned on one draw, and say in a comment where the bound comes from.
