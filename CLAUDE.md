# CLAUDE.md

@AGENTS.md

## Claude Code specifics

- **Personal skills** from [jejagents](https://github.com/jejjohnson/jejagents), when installed in `~/.claude/skills/`, set the house style: `python-style` for any Python, `eman-style-math` for any maths, `code-sketch` for pseudocode, `eman-prose-tech` for prose in the maintainer's voice, `report` and then `gh-issue` to file an issue. Where a skill and the rules here disagree, the rules win.
- **Subagents** (`.claude/agents/`), both read-only, both used by `gauss_flows-review`; run them on any diff that adds code, once, before the pull request:
  - `reuse-reviewer`: does the diff re-implement something gauss_flows, FlowJax, functax or gaussx already provides, or a shared private helper?
  - `numerics-reviewer`: log-det sign, direction and shape, the single-event convention, inverse round trips, the SurVAE flags, numerical stability, PRNG key use and test tolerances.
- **Partial test runs** need `--no-cov` (`addopts` turns coverage on and its 80 % floor fails any subset). CI runs the slow and integration tiers only after the merge or with the `ci:full` label: run the ones your change touches.
- **GitHub.** GraphQL is blocked in Claude sessions, so issues, sub-issue and blocked-by links go through REST (`gh api repos/...`, as `gh-issue`, `link-gh-issues` and `.github/scripts/link-issues.sh` do). When the `gh` CLI is unavailable, use the GitHub MCP tools for the same operations (PRs, issues, review threads, check runs).
- **Commits.** No `Co-Authored-By: Claude` trailer and no "Generated with Claude Code" line, unless the maintainer asks.
