---
name: code-review
description: Review a change or pull request in this repository against CODE_REVIEW.md, the contracts in .claude/rules/code.md, reuse of what the package already provides (docs/api/capabilities.md), and the tests that enforce the rules.
---

# Code review

Read "Reuse before you write" in [`AGENTS.md`](../../../AGENTS.md), "The contracts" in [`.claude/rules/code.md`](../../../.claude/rules/code.md) and "What enforces them" in [`.claude/rules/tests.md`](../../../.claude/rules/tests.md); for every function, class or module the diff adds, search [`docs/api/capabilities.md`](../../../docs/api/capabilities.md) for an existing equivalent; then apply [`CODE_REVIEW.md`](../../../CODE_REVIEW.md) and report in its format.

The full procedure, with the reuse and correctness checklists, is the `gauss_flows-review` recipe in [`.claude/skills/gauss_flows-review/SKILL.md`](../../../.claude/skills/gauss_flows-review/SKILL.md) and the two reviewers in [`.claude/agents/`](../../../.claude/agents/).
