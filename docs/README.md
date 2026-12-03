# Documentation build

This project's documentation is built by **two tools**, deployed as one site.

| Half | Tool | Source | Deployed at |
|---|---|---|---|
| Prose — home, contributing, changelog, notebooks | [mystmd](https://mystmd.org) | `docs/*.md`, `docs/notebooks/` | `/` |
| API reference | [Zensical](https://zensical.org) + mkdocstrings | `docs/api/` | `/reference/` |

Build both and assemble them with:

```bash
uv run poe docs          # build + assemble into public/
uv run poe docs-serve    # assemble, then serve public/ locally
uv run poe docs-check    # validate both halves without rendering the theme
```

mystmd is a Node CLI (`npm install -g mystmd`), not a uv dependency. CI installs the current release; an old local mystmd may fail or hang at the book-theme step of `uv run poe docs`, in which case `uv run poe docs-check` still validates the sources.

## Notebooks render from their stored outputs

The notebooks in `docs/notebooks/` are executed by hand and committed with their outputs; mystmd renders those outputs and never re-executes a notebook (the build does not pass `--execute`). Training a flow on every docs build would take minutes, so a notebook is re-run only when its code changes (the `add-notebook` skill).

## The docs workspace

The tutorials in `docs/notebooks/<part>/` import a small helper package that lives in the docs folder itself: `docs/pyproject.toml` defines `gauss-flows-docs` (import `gauss_flows_docs`, a uv workspace member that is never published). Its `notebooks` extra pulls in everything the notebooks need (rbig from GitHub, scipy, scikit-learn, seaborn, watermark, the pinned pipekit-train), and the root `docs` dependency group installs it, so `uv sync --group docs` is still the one install. `gauss_flows_docs.plotting` gives every figure one look and stores it as a palette PNG, and `gauss_flows_docs.environment` prints the version readout.

Every display equation of the tutorials is written once, with an `eq-<topic>-<name>` label, and referenced elsewhere by that label. `uv run poe equations` collects them, with the notation table in `docs/notation.yml`, into the equation bank `docs/equations.md`.

## Why the split

mystmd is much better at prose: real cross-references, first-class notebook
execution, exports to PDF/LaTeX, and MyST's directive syntax. What it does not
have is an autodoc equivalent — there is no mature way to render Python
docstrings into a MyST site today.

MkDocs + mkdocstrings already does that well, and it publishes a
Sphinx-compatible `objects.inv`, which is exactly what mystmd needs to
cross-reference *into* it. So each tool does the half it is good at.

The API half is built by [Zensical](https://zensical.org), the successor to
Material for MkDocs (which reached end of life on 2026-11-05). It reads
`mkdocs.yml` as is and runs mkdocstrings natively, so the config, the API
pages and the inventory are unchanged; only the build command is
`zensical build` instead of `mkdocs build`. Zensical does not run arbitrary
MkDocs plugins or hooks (unsupported ones are silently ignored), so check
<https://zensical.org/docs/compatibility/mkdocs/plugins/> before adding one.

## Site-nav URLs must be absolute

The theme re-renders the site nav from the config it embeds for hydration, and
prepends `BASE_URL` to any nav URL starting with `/`. A nav entry that already
carries the deployment prefix is therefore doubled —
`/gauss_flows/gauss_flows/reference/` — and 404s.

This bites only *after* hydration: the server-rendered HTML is correct, so
`curl` and `verify_links` both see a healthy link. Keep `site.nav` URLs
absolute (mystmd rejects `/reference/` and `reference/` anyway) and never
rewrite them at build time. `nav_base_url_problems` in
`scripts/build_docs.py` fails the build if one becomes root-relative.

The trade-off is that a local preview's nav button points at the deployed
site. In-page `xref:` links are unaffected — the theme does not re-prefix
those, so they are rewritten to `{BASE_URL}/reference/...` as normal.

## If the theme download is blocked

`myst build --html` fetches the site template as a zip from GitHub. Behind a
corporate proxy or a restrictive egress policy that request can fail with a
403 while ordinary git access still works. Clone the template and point at it
locally instead:

```bash
git clone --depth 1 https://github.com/myst-templates/book-theme.git /tmp/book-theme
```

Then set `site.template` in `docs/myst.yml` to `/tmp/book-theme` for that
build. Everything else is unchanged.

Note that the rendered pages still load KaTeX, Font Awesome, and
jupyter-matplotlib stylesheets from CDNs at view time. Without network access
in the *browser*, maths renders doubled — KaTeX ships an accessibility MathML
copy that its stylesheet is responsible for hiding. That is a viewing
artefact, not a build problem.

## Cross-references from prose into the API

In any MyST page, link to an API object with the `xref:` protocol and the name's public module path:

```markdown
[`SurVAEFlow`](xref:api#gauss_flows_models.flows.SurVAEFlow)
[`entropy`](xref:api#gauss_flows_models.info_theory.entropy)
```

A target that does not exist in the inventory fails `myst build --strict`, so broken API links are caught on the pull request rather than in production.

## Known upstream issue: the `$` anchor abbreviation

A Sphinx inventory may record an object's anchor as the literal `$`, meaning "the anchor is the object's own name". mystmd 1.11.0 lowercases the name when it expands that abbreviation, which breaks links into mkdocstrings' case-sensitive anchors. It does not bite here, because every API page documents the name by its public module path (`::: gauss_flows_models.flows.SurVAEFlow`), which mkdocstrings records with an explicit anchor. Link to that path, never to a `_src` path.

Two safety nets in `scripts/build_docs.py` back that up. `restore_anchor_case` repairs lowercased anchors after the build, using the inventory as the source of truth, and `verify_links` checks that every internal link in the assembled site, in either half or crossing between them, resolves to a file and an anchor that exist. Both operate on the static HTML, so anything the theme re-renders on hydration (the site nav above) needs its own check.
