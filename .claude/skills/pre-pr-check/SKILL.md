---
name: pre-pr-check
description: Run the repository's full pre-PR verification — ruff lint and format on the whole repo, ty on the package and scripts, the unit and docs tiers with the coverage gate, the capability index, the lockfile and the docs check. Use before committing, pushing or opening a pull request, and after any change to public API, dependencies, docstrings or docs.
---

# Pre-PR check

Run from the repo root once, before the pull request, and fix what fails. While you fix it, re-run only what failed; do not repeat a check that passed on the same files. Report results honestly: what ran, what passed, what was skipped and why.

## Always

```bash
uv run --group lint ruff check .          # entire repo: tests/, scripts/, notebook cells
uv run --group lint ruff format --check .
uv run poe typecheck                            # ty on both packages' src/ and scripts (what CI runs)
uv run poe test-cov                             # the unit tier with the 80 % coverage floor
uv run poe test-docs                            # the tests that read a README, a page or a notebook
```

CI runs the unit tier in four shards and combines their coverage in a `coverage` job; `test-cov` is the same tier unsharded. `uv run poe test` is it without coverage, for quick iterations, and `uv run poe test-extended` runs the slow and integration tests, which CI runs only after the merge or with the `ci:full` label: run the ones your change touches (`uv run pytest --no-cov -m slow packages/gauss-flows-models/tests/test_init_rbig.py`). For a part of the suite, pass `--no-cov` (a subset never reaches the floor): `uv run pytest --no-cov packages/<package>/tests/<file>.py -k <name>` (the workspace-level guards are in the root `tests/`).

## When the public API changed

```bash
uv run poe capabilities
uv run pytest --no-cov tests/test_capabilities.py tests/test_public_api.py
```

…plus the `::: <package>.<module>.<Name>` entry on the matching page in `docs/api/` (a new page also needs a `nav` entry in `mkdocs.yml` and a row in `docs/api/index.md`), and the import and `__all__` in the public module (e.g. `packages/gauss-flows-maps/src/gauss_flows_maps/bijections.py`), which stays sorted. A renamed or removed public name is a breaking change with no deprecation window: mark the commit `!` and list the old and new import paths in the PR body.

## When dependencies changed

`uv lock` and commit `uv.lock`. A runtime dependency needs discussion (`AGENTS.md`, "Boundaries"); an optional one sits behind an extra and an in-function import that names it.

## When docs or docstrings changed

- Docstring examples are not collected as doctests (three of them import `gaussx`, and the whole set takes about a minute); `tests/test_docstrings_render.py` checks that they render, so run the example yourself and check the expected output is what the code prints.
- Docstring maths is Unicode, never `$…$`. When the `eman-style-math` skill is installed, check each changed page: `uv run --with cyclopts --with loguru --with pyyaml python ~/.claude/skills/eman-style-math/scripts/check_math.py <file> --target myst`.
- `uv run poe docs-api` (Zensical, strict) for docstrings and `docs/api/`, and `uv run poe docs-check` (strict validation of both halves, no themed render) for prose and notebooks. Run `uv run poe docs` too when your mystmd is current; an old local mystmd can hang at the theme step, and then local verification stops at `docs-check` while CI's docs job (`docs.yml`) builds and link-checks everything: say in the PR which one you ran.

## Before pushing

- `git status` shows no stray files (`.plans/`, notebook `.py` drafts, `coverage.xml`, `site/`, `public/` are ignored; check nothing else is).
- `uv run poe precommit` runs the git hooks (whitespace, end-of-file, YAML, large files, ruff); fix what it reports in the files you touched.
- Conventional Commits title with a lowercase subject; `!` and a `BREAKING CHANGE:` footer for a breaking change.
- Push only to your feature branch, only when asked.
- No AI attribution in commits or the PR description (no `Co-Authored-By:` trailer for an AI, no "Generated with …" line) unless the maintainer asks.
- The PR description is for a human who did not watch the work: why first, a small before/after table, what stays the same, one or two bullets on testing, one `Closes #N` line per issue.
