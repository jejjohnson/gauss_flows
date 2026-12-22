---
applyTo: "packages/**/*.py,tests/**/*.py,scripts/**/*.py,conftest.py"
---

# Python Coding Standards

The house style is the maintainer's `python-style` skill; `AGENTS.md` ("House style") carries its essentials and gauss_flows's documented departures from it. This file is the short form for Copilot.

## Modern Python (3.12+)

- `from __future__ import annotations` at the top of every module
- Type hints on **all** public functions, methods, and module-level variables
- Modern union syntax: `X | None` not `Optional[X]`, `X | Y` not `Union[X, Y]`
- Built-in generics: `list[int]`, `dict[str, Any]` not `List[int]`, `Dict[str, Any]`
- `pathlib.Path` over `os.path`
- f-strings for string formatting
- `eqx.Module` for anything that holds arrays (transforms, distributions, flows); frozen `dataclasses` for host-side records
- `Enum` for fixed sets of constants
- Context managers (`with` statements) for resource handling
- Specific exception types (never bare `except:`)
- Proper exception chaining (`raise ... from ...`)
- Early returns / guard clauses to reduce nesting

## Package Preferences

| Purpose | Preferred Package |
|---------|-------------------|
| Logging and script output | `loguru` (never stdlib `logging` or progress `print`s) |
| CLI and script arguments | `cyclopts` (never argparse, click or typer) |
| Array containers | `equinox` (`eqx.Module`) |
| Flows, bijections, base distributions | `flowjax` |
| Configuration | `hydra-core` / `omegaconf` |
| Path handling | `pathlib` (stdlib) |
| HTTP | `httpx` |
| Testing | `pytest` |

## Comments and naming

- Comments go above the line, never beside it; they say *why*, not *what*
- A Unicode equation above each mathematical line (`# x̄ = (1/N) ∑ᵢ xᵢ`), in the `eman-style-math` notation
- Descriptive names (`posterior_precision`, not `Lam`); the symbol lives only in the equation comment
- One operation per line; step headers (`# --- whiten ---`) split a long function into stages
- gauss_flows follows FlowJax's conventions where `python-style`'s JAX rules differ ("JAX and Equinox" in `.claude/rules/code.md`): single-event methods with a scalar `log_det`, a `Shape:` docstring section and shape comments above non-trivial reshapes, the PRNG key first in constructors that draw random weights, plain `ValueError`s naming the argument, and no `jax.jit` inside the library

## Documentation

- Module-level docstrings explaining purpose
- Function/method docstrings for all public APIs (Google style)
- Docstrings open with a one-line summary and the defining equation in Unicode (`σ² = ∑ᵢ (xᵢ − μ)² / N`), never `$…$`; a function that implements a method adds a numbered `Algorithm:` section; `Args:` give each name's meaning and symbol, without the type
- Public classes and functions include a `Shape:` section and an `Examples:` block (plural) with `>>>` lines or a fenced block, and no reStructuredText (`tests/test_docstrings_render.py`); the examples are not collected as doctests, so keep their quoted output true by hand
