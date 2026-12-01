# Copilot Instructions

Read [`AGENTS.md`](../AGENTS.md) at the repository root first: it is the single source of truth for every coding agent working here (the module map, "reuse before you write", the contracts, the tests that enforce them, commands, the pre-commit checklist, the two-tool docs, git and PR rules).

The essentials, in case you only read this file:

- One package, `src/gauss_flows/`, a JAX library of normalizing flows on FlowJax. All code lives under `src/gauss_flows/_src/` (bijections, surjections and stochastic transforms under `transforms/`, then `distributions/`, `flows/`, `init/`, `inference/`, `info_theory.py`, `nn/`) and is re-exported from `src/gauss_flows/__init__.py`. Search [`docs/api/capabilities.md`](../docs/api/capabilities.md) before writing a helper; it also lists the public API of FlowJax and the other libraries gauss_flows builds on.
- Keep the contracts in `AGENTS.md`:
  - **single event**: a transform or distribution method sees one event (`x.shape == self.shape`) and returns a scalar `log_det`; callers and `SurVAEFlow` vmap over batches;
  - **bijections** subclass FlowJax's `AbstractBijection`; `transform_and_log_det` and `inverse_and_log_det` return log-dets that cancel at matching points and equal `slogdet` of the Jacobian;
  - **surjections** subclass `AbstractSurjection` and set `stochastic_forward`, `stochastic_inverse` and `lower_bound`;
  - **base distributions** subclass FlowJax's `AbstractDistribution` and implement `_log_prob` and `_sample` for one event;
  - public docstrings carry a `Shape:` section and an `Examples:` block; every exported name has a `::: gauss_flows.<Name>` entry in `docs/api/`.

The rules for every project:

- Before committing, from the repo root: `uv run poe test-fast`, `uv run --group lint ruff check .`, `uv run --group lint ruff format --check .`, `uv run poe typecheck`; `uv run poe capabilities` after a public API change. Lint the whole repo, never a subdirectory.
- When you suggest a change, propose the code; when you fix a bug, add the test that reproduces it. Don't nitpick what ruff and the formatter handle.
- House style ("House style" in `AGENTS.md`): the maintainer's `python-style` for Python (comments above the line, a Unicode equation above each mathematical line, descriptive names) with gauss_flows's FlowJax-driven departures, `eman-style-math` for maths (Unicode in code and docstrings, macros in MyST and MkDocs pages), `cyclopts` and `loguru` for new CLIs and scripts, Markdown never hard-wrapped, Mermaid rather than ASCII diagrams.
- Partial test runs need `--no-cov` (the 80 % coverage floor fails a subset).
- Never push or merge to `main` unless told to; never replace an existing PR description, only append to it.
- No AI attribution: no `Co-Authored-By:` trailer for an AI and no "Generated with …" line, unless asked. PR descriptions open with why, then a small before/after table; one `Closes #N` line per issue.
- Step-by-step recipes (add a bijection, surjection, distribution, guide page or notebook; pre-PR check; review) are plain Markdown in `.claude/skills/<name>/SKILL.md`, and the two review checklists in `.claude/agents/`; follow them as written.
- Path-scoped standards live in `.github/instructions/`; code review follows [`CODE_REVIEW.md`](../CODE_REVIEW.md).
