---
name: add-guide-page
description: Add or update a prose page in the MyST half of the docs — a guide page under docs/guide (or a top-level page under docs/) in MyST Markdown with directives, xref links to the API by public module path, a toc entry in docs/myst.yml, a unique basename, a link back from the API page, and the assembled docs build. Use when asked to write or fix a guide, tutorial text, explanation or any non-notebook prose page.
---

# Add or update a guide page

Read "Documentation" in `.claude/rules/docs.md` first; `docs/README.md` explains the two-tool build.

## 1. Where it goes

- A guide to one part of the package: `docs/guide/<topic>.md`. gauss_flows has no `docs/guide/` yet, so the first guide page creates the directory and adds a `Guide` section to the `toc` of `docs/myst.yml` (a `title: Guide` entry with `children:`, between `index.md` and `Examples`), as the `Examples` and `Project` sections are written.
- A project-level page (contributing, changelog): `docs/<name>.md`, under `Project` in the toc.
- An executable walkthrough is a notebook instead (`add-notebook`); an API page under `docs/api/` is MkDocs, not MyST (the `add-bijection`, `add-surjection` and `add-distribution` skills cover its `:::` entries).
- The basename must be unique across `docs/`, `docs/guide/` and `docs/notebooks/`: the page is served at `/<basename>/` (`_` → `-`), and frontmatter `slug:` is ignored.

## 2. Write it in MyST

- Directives, not MkDocs-Material syntax: `:::{note}`, `:::{tip}`, `:::{dropdown} Title`, `::::{tab-set}` / `:::{tab-item}`, `::::{grid}` / `:::{grid-item-card}` (see `docs/index.md`).
- Maths with `$…$` and `$$…$$` in the `eman-style-math` notation ("Maths notation" in `.claude/rules/maths.md`): the kind-named macros (`\vect{x}`, `\gmat{\Sigma}`) that `docs/myst.yml` loads, every symbol defined with its shape before its first use, each expression on one source line, no spacing macros (`\,`, `\quad`).
- Prose in the maintainer's voice (`eman-prose-tech`, docs register), not hard-wrapped: one line per paragraph. Diagrams are Mermaid (a `{mermaid}` directive), never ASCII art.
- Link the API with the `xref:` protocol and the name's public module path: ``[`SurVAEFlow`](xref:api#gauss_flows_models.flows.SurVAEFlow)``. Links to other prose pages are relative paths to their source files (`[Contributing](contributing.md)`).
- Code blocks are illustrative (nothing executes them): run every snippet yourself with `uv run python` and paste real output.

## 3. Wire it in

- The `toc` entry in `docs/myst.yml`.
- If an API page covers the same topic, link the guide from it with the flat URL written relative to the source file in `docs/api/` (`[the guide](../<basename>/)`): Zensical resolves links from the source file and adds one level for the page's directory URL, so it emits `../../<basename>/` from `/reference/<page>/`. Check the rendered link with `uv run poe docs-api`.

## 4. Verify

`uv run poe docs-check` validates both halves strictly without rendering the theme; `uv run poe docs-api` builds the API half alone. `uv run poe docs` assembles both halves and fails on any broken internal link; run it when your mystmd is current (an old one can hang at the theme step), and CI's docs job always runs it. Say in the PR which one you ran.
