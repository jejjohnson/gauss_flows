---
name: gauss_flows-review
description: Review a change or pull request in this repository against its own rules — CODE_REVIEW.md, the contracts in .claude/rules/code.md (single-event shapes, scalar log-dets that cancel and match the Jacobian, the SurVAE flags, docstrings, exports), reuse of what gauss_flows, FlowJax and the other foundations already provide, and numerical correctness. Use when asked to review a diff, branch or PR in this repo.
---

# Review a change

1. **Get the diff** as `CODE_REVIEW.md` describes, or from the PR. Note which modules, tests and docs it touches.
2. **Reuse** — run the `reuse-reviewer` subagent (`.claude/agents/reuse-reviewer.md`) on the diff: a re-written bijection, bisection inverse, divergence, Gaussian closed form, training loop or layer-accumulation loop is the main way the package drifts from itself.
3. **Numerics** — run the `numerics-reviewer` subagent (`.claude/agents/numerics-reviewer.md`) in parallel with step 2: log-dets and inverses, tail stability, gradients through inverses, dtype, PRNG-key use, `jit` and `vmap` behaviour, test tolerances.
4. **Contracts** — for each module touched, the rules under "The contracts" in `.claude/rules/code.md`:
   - **Single event.** Methods see `x.shape == self.shape` and return a scalar `log_det`; no internal `vmap`, flatten or reshape for a leading batch axis.
   - **Log-dets.** The two directions' log-dets cancel at matching points and each equals `slogdet` of the autodiff Jacobian of its direction; a generative-only layer raises `NotImplementedError` naming what to use instead.
   - **SurVAE flags.** A surjection or stochastic transform sets `stochastic_forward`, `stochastic_inverse` and `lower_bound` correctly, takes `key` second in `forward_and_log_det(x, key, cond=None)`, and returns a scalar likelihood contribution (a bound only when `lower_bound` is true).
   - **Docstrings.** Google style with a one-line summary, the Unicode equation, `Args:`, `Returns:`, `Raises:`, a `Shape:` section and an `Examples:` block (plural); no reStructuredText and no `$…$`.
   - **Exports.** A new public name is exported from its `_src` subpackage `__init__.py` and from its public module (e.g. `packages/gauss-flows-maps/src/gauss_flows_maps/bijections.py`: import and sorted `__all__`), has a `::: <package>.<module>.<Name>` entry on the matching `docs/api/*.md` page, and `uv run poe capabilities` was run.
   - **Constructors.** A PRNG key first when weights are drawn, options keyword-only, `ValueError` messages that name the argument.
5. **Checklist** — the rest of `CODE_REVIEW.md` (tests and tiers, MyST prose, deprecation of renamed public names), skipping what ruff, ty or the tests already enforce.
6. **House style** — the `python-style` review checklist if the skill is installed, otherwise "House style" in `.claude/rules/code.md`: comments above the line with the equation above each mathematical line, descriptive names, maths in the `eman-style-math` notation, no `jax.jit` inside the library, `cyclopts` and `loguru` in new CLIs and scripts.
7. **Verify claims** — for anything you flag as a bug, run it (`uv run python -c "..."`) and report what it printed.

Report in the format `CODE_REVIEW.md` gives (overview, suggestions with priority, file, lines and a concrete change, summary).
