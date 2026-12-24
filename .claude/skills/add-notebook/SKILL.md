---
name: add-notebook
description: Add or update an executed example notebook in the docs — an .ipynb under docs/notebooks committed with every cell executed and its outputs saved (no jupytext pair), a toc entry in docs/myst.yml, a unique basename, xref links into the API reference, and ruff on the notebook cells. Use when asked to write, extend, re-run or fix a tutorial / example notebook under docs/notebooks.
---

# Add or update a notebook

The full standard is `.github/instructions/docs-examples.instructions.md`; read it first. This is the checklist.

## 1. Plan it

- One question per notebook; check the existing ones in `docs/notebooks/` and the `toc` in `docs/myst.yml` (grouped by the chapters of `docs/notebooks/tutorials.md`) so you extend rather than duplicate.
- The basename must be unique across `docs/` and `docs/notebooks/` (and `docs/guide/` once it exists): mystmd builds flat URLs from basenames, underscores becoming hyphens (`05_ffjord_2d.ipynb` → `/05-ffjord-2d/`), and a clash gets an unstable `-1` suffix.
- Use the public API the way a user would (`from gauss_flows_models.flows import SurVAEFlow`, `from gauss_flows_maps.bijections import AffineCoupling`); no `_src` names. Notebooks use toy or subsampled data and train for a few seconds, not minutes.

## 2. Write it, execute it, commit the `.ipynb`

Notebooks are committed as executed `.ipynb` files with no jupytext `.py` pair; the `.ipynb` is the single source of truth. mystmd renders the stored outputs and the docs build never re-executes a notebook, so execute it yourself:

```bash
uv run --group docs jupyter nbconvert --to notebook --execute --inplace docs/notebooks/<name>.ipynb --ExecutePreprocessor.timeout=300
```

Every cell must be executed with its outputs saved before you commit: a notebook with an unexecuted cell or a stale output is not done, and a green build does not prove it (the build does not run it). To change one later, edit the `.ipynb` cells (or draft in a scratch `.py` and convert it with `jupytext --to notebook`), then re-execute the whole notebook; never leave a source cell edited without re-running it.

## 3. Content rules

- Figures inline with `plt.show()`: no `savefig`, no committed PNGs, no `matplotlib.use("Agg")`. Keep the notebook under the pre-commit `check-added-large-files` limit (500 kB by default) with few, small figures.
- Link API names with ``[`SurVAEFlow`](xref:api#gauss_flows_models.flows.SurVAEFlow)``, the name's public module path; a missing target fails the strict build.
- Every number quoted in a markdown cell matches what the cells print.
- Maths in markdown cells follows `eman-style-math` (the macros in `docs/myst.yml`, every symbol defined with its shape, one expression per source line, MyST labels on the closing `$$` line); prose follows `eman-prose-tech` (docs register); code cells follow `python-style` (comments above the line, the Unicode equation above each mathematical line).
- Random draws are seeded (`jr.key(0)`) so a re-run reproduces the outputs.
- Code cells are at most 88 characters (ruff lints the `.ipynb` cells).

## 4. Wire it in and verify

- Add `- file: notebooks/<name>.ipynb` to the `toc` of `docs/myst.yml` under the part and chapter it covers in `docs/notebooks/tutorials.md`, with the row's number and a short name as `title:`.
- `uv run --group lint ruff format docs/notebooks/` and `uv run --group lint ruff check .`
- `uv run poe docs-check` (strict validation of both halves, no themed render). Run the full build, `uv run poe docs`, too when your mystmd is current (an old one can hang at the theme step); CI's docs job always runs it. Say in the PR which one you ran.
