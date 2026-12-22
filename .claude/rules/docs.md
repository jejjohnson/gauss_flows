---
paths:
  - "docs/**"
  - "README.md"
  - "mkdocs.yml"
---

# Docs

## Prose and diagrams

- Markdown prose is never hard-wrapped: one line per paragraph or list item in docs, skills and agent instructions; issue bodies follow `report` (one sentence per line); PR text, one line per paragraph. Don't rewrap untouched text in a file you edit.
- Docs, READMEs and release notes written in the maintainer's voice follow `eman-prose-tech` (the docs register): plain words, "we" for the maintainers, parentheses rather than em dashes.
- Pseudocode in design pages, issues and READMEs follows `code-sketch`: a shapes header, the equation above each line, an aligned shape column and a status marker (`today (pkg)`, `proposed (X)`, `user`) on every call into the stack.
- Never draw ASCII box-and-arrow diagrams; use Mermaid (both docs halves render it). Directory trees stay plain text.

## Documentation

The docs are built by **two tools** and deployed as one site (`docs/README.md` has the rationale); `docs.yml` builds them on every PR and push to `main`, and `pages.yml` deploys `public/` to GitHub Pages from `main`.

| Half | Tool | Source | Deployed at |
|---|---|---|---|
| Prose — home, example notebooks, contributing, changelog | mystmd | `docs/*.md`, `docs/notebooks/` (toc in `docs/myst.yml`) | `/` |
| API reference | Zensical + mkdocstrings | `docs/api/` (`docs_dir` in `mkdocs.yml`) | `/reference/` |

`uv run poe docs` runs `scripts/build_docs.py`: it builds the API with `zensical build --strict` (Zensical reads `mkdocs.yml`), serves `site/` on port 8910 so mystmd can read its `objects.inv` (mystmd loads inventories only over http), runs `myst build --html --strict`, rewrites the localhost API URLs to `/reference/`, repairs anchors lowercased by mystmd's `$`-expansion bug, and fails if any internal link in the assembled `public/` site does not resolve. mystmd is a Node CLI (`npm install -g mystmd`), not a uv dependency; an old local mystmd may hang at the theme step, in which case `uv run poe docs-check` still validates both halves. If the theme download is blocked, `docs/README.md` says how to build against a local clone of the theme.

- **Prose is MyST Markdown**, not MkDocs-Material syntax: `:::{note}`, `:::{tab-set}`, `:::{dropdown}` directives, not `!!!` / `===` / `???`.
- **Link to the API** with the `xref:` protocol and the name's public module path: ``[`SurVAEFlow`](xref:api#gauss_flows_models.flows.SurVAEFlow)``, never a `_src` path (mystmd lowercases `$`-abbreviated anchors; see `docs/README.md`). A missing target fails `myst build --strict`.
- **URLs are flat**: a page's URL is its basename, with `_` turned into `-` (`notebooks/05_ffjord_2d.ipynb` → `/05-ffjord-2d/`), so keep basenames unique across `docs/` and `docs/notebooks/`; frontmatter `slug:` is ignored.
- **Site-nav URLs stay absolute** (`site.nav` in `docs/myst.yml`): the theme prefixes root-relative ones with `BASE_URL` a second time (`tests/test_build_docs.py` checks it).
- **API pages** (`docs/api/*.md`) are MkDocs-format pages, built by Zensical (which runs only the plugins it supports and ignores the rest silently; check its plugin list before adding one): prose plus `:::` blocks, `!!!` admonitions, listed in the `nav` of `mkdocs.yml`; docstrings are Google style (`docstring_style: google`) with Unicode maths; maths in the API pages themselves goes through MathJax (`pymdownx.arithmatex`), with the `eman-style-math` macros loaded by `docs/api/javascripts/mathjax.js`.
- **Notebooks** in `docs/notebooks/` are committed as executed `.ipynb` files, with no jupytext `.py` pair; mystmd renders the stored outputs and never re-executes them, so each must be listed in the `docs/myst.yml` toc, and a notebook is re-executed by hand when its code changes (`add-notebook`). Figures render inline with `plt.show()`: no `savefig`, no committed PNGs. Full standards: `.github/instructions/docs-examples.instructions.md`.
- **The tutorials** live in `docs/notebooks/<part>/` (Part 0 is `00_foundations/`) and build on the docs workspace package `gauss-flows-docs` (`docs/pyproject.toml`, import `gauss_flows_docs`): its `notebooks` extra holds everything the notebooks import, and its helpers give every figure one look and store it as a palette PNG (`use_compact_figures()`). The library packages never import it. Each display equation is written once with an `eq-<topic>-<name>` label and referenced elsewhere; `uv run poe equations` collects them into the equation bank `docs/equations.md`, which an agent can read instead of every notebook. `tests/test_equations.py` and `tests/test_tutorial_notebook_sizes.py` enforce both.
