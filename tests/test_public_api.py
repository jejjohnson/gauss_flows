"""Guards on the public API surface.

These tests are deliberately about *contracts*, not behaviour: if a symbol is
removed from ``__all__`` or stops being importable from the top level, that is
a breaking change and should fail loudly here.

gauss_flows is a flat facade: every public name is re-exported from the
top-level package and the implementation lives under the private ``_src``
package, so there are no public submodules to list.
"""

from __future__ import annotations

import pkgutil
import re
from pathlib import Path

import pytest

import gauss_flows


ROOT = Path(__file__).resolve().parents[1]
API_DOCS = ROOT / "docs" / "api"


def test_all_is_unique() -> None:
    # The order is ruff's (RUF022, isort-style), so it is not checked here.
    assert len(gauss_flows.__all__) == len(set(gauss_flows.__all__))


@pytest.mark.parametrize("name", gauss_flows.__all__)
def test_every_exported_name_is_importable(name: str) -> None:
    assert hasattr(gauss_flows, name), f"{name} is in __all__ but not defined"


def test_no_public_submodules() -> None:
    """Code goes under ``_src`` and is re-exported from ``gauss_flows``."""
    found = {info.name for info in pkgutil.iter_modules(gauss_flows.__path__)}
    assert found == {"_src"}


@pytest.mark.skipif(not API_DOCS.is_dir(), reason="docs/ is not present")
def test_every_exported_name_has_an_api_entry() -> None:
    """Each name in ``__all__`` has a ``::: gauss_flows.<name>`` in docs/api."""
    text = "\n".join(p.read_text(encoding="utf-8") for p in API_DOCS.glob("*.md"))
    documented = set(re.findall(r"^::: gauss_flows\.(\w+)", text, re.MULTILINE))
    assert set(gauss_flows.__all__) - documented == set(), "missing API entries"
    assert documented - set(gauss_flows.__all__) == set(), "entries not in __all__"
