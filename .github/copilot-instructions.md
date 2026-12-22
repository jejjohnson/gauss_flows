# Copilot Instructions

Read [`AGENTS.md`](../AGENTS.md) at the repository root first: it is the single source of truth for every coding agent working here (the module map, "reuse before you write", the contracts, the tests that enforce them, commands, the pre-commit checklist, the two-tool docs, git and PR rules).

Rules that matter only for some files are in `.claude/rules/`; `AGENTS.md` has the table of which file to read before you change what.

The essentials, in case you only read this file:

- A uv workspace of two packages, a JAX library of normalizing flows on FlowJax. `packages/gauss-flows-maps/` (`gauss_flows_maps`, public modules `bijections`, `surjections`, `conditioning`, `sphere`) holds the maps and never imports `packages/gauss-flows-models/` (`gauss_flows_models`, public modules `flows`, `filters`, `distributions`, `inference`, `info_theory`), which holds the flows built from them. All code lives under each package's private `src/<package>/_src/` and is re-exported from its public modules; every public name is imported through its module (`from gauss_flows_maps.bijections import AffineCoupling`). Search [`docs/api/capabilities.md`](../docs/api/capabilities.md) before writing a helper; it also lists the public API of FlowJax and the other libraries gauss_flows builds on.
- Keep the contracts in `.claude/rules/code.md`:
  - **single event**: a transform or distribution method sees one event (`x.shape == self.shape`) and returns a scalar `log_det`; callers and `SurVAEFlow` vmap over batches;
  - **bijections** subclass FlowJax's `AbstractBijection`; `transform_and_log_det` and `inverse_and_log_det` return log-dets that cancel at matching points and equal `slogdet` of the Jacobian;
  - **surjections** subclass `AbstractSurjection` and set `stochastic_forward`, `stochastic_inverse` and `lower_bound`;
  - **base distributions** subclass FlowJax's `AbstractDistribution` and implement `_log_prob` and `_sample` for one event;
  - public docstrings carry a `Shape:` section and an `Examples:` block; every exported name has a `::: <package>.<module>.<Name>` entry in `docs/api/`.

The rules for every project:

- Before committing, from the repo root: `uv run poe test`, `uv run poe test-docs`, `uv run --group lint ruff check .`, `uv run --group lint ruff format --check .`, `uv run poe typecheck`; `uv run poe capabilities` after a public API change. Lint the whole repo, never a subdirectory.
- When you suggest a change, propose the code; when you fix a bug, add the test that reproduces it. Don't nitpick what ruff and the formatter handle.
- House style ("House style" in `.claude/rules/code.md`): the maintainer's `python-style` for Python (comments above the line, a Unicode equation above each mathematical line, descriptive names) with gauss_flows's FlowJax-driven departures, `eman-style-math` for maths (Unicode in code and docstrings, macros in MyST and MkDocs pages), `cyclopts` and `loguru` for new CLIs and scripts, Markdown never hard-wrapped, Mermaid rather than ASCII diagrams.
- Partial test runs need `--no-cov` (the 80 % coverage floor fails a subset).
- Never push or merge to `main` unless told to; never replace an existing PR description, only append to it.
- No AI attribution: no `Co-Authored-By:` trailer for an AI and no "Generated with …" line, unless asked. PR descriptions open with why, then a small before/after table; one `Closes #N` line per issue.
- Step-by-step recipes (add a bijection, surjection, distribution, guide page or notebook; pre-PR check; review) are plain Markdown in `.claude/skills/<name>/SKILL.md`, and the two review checklists in `.claude/agents/`; follow them as written.
- Path-scoped standards live in `.github/instructions/`; code review follows [`CODE_REVIEW.md`](../CODE_REVIEW.md).
