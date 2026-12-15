"""Guards on the public API surface of the two workspace packages.

These tests are deliberately about *contracts*, not behaviour: if a symbol is
removed from a module's ``__all__`` or stops being importable from it, that is
a breaking change and should fail loudly here.

Each package's root lists its public modules, and every public name is reached
through its module (``gauss_flows_maps.bijections.AffineCoupling``); the
implementation lives under each package's private ``_src``.
"""

from __future__ import annotations

import importlib
import pkgutil
import re
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
API_DOCS = ROOT / "docs" / "api"
PACKAGES = {
    "gauss_flows_maps": {
        "bijections",
        "conditioning",
        "monotone",
        "reparam",
        "sphere",
        "surjections",
    },
    "gauss_flows_models": {
        "distributions",
        "filters",
        "flows",
        "inference",
        "info_theory",
    },
}
MODULES = [f"{pkg}.{mod}" for pkg, mods in PACKAGES.items() for mod in sorted(mods)]


@pytest.mark.parametrize("package", sorted(PACKAGES))
def test_root_lists_its_public_modules(package: str) -> None:
    root = importlib.import_module(package)
    assert set(root.__all__) == PACKAGES[package]


@pytest.mark.parametrize("package", sorted(PACKAGES))
def test_only_public_modules_and_src(package: str) -> None:
    """Code goes under ``_src`` and is re-exported from a public module."""
    root = importlib.import_module(package)
    found = {info.name for info in pkgutil.iter_modules(root.__path__)}
    assert found == PACKAGES[package] | {"_src"}


@pytest.mark.parametrize("module", MODULES)
def test_all_is_unique_and_importable(module: str) -> None:
    # The order is ruff's (RUF022, isort-style), so it is not checked here.
    mod = importlib.import_module(module)
    assert len(mod.__all__) == len(set(mod.__all__))
    missing = [name for name in mod.__all__ if not hasattr(mod, name)]
    assert not missing, f"{module}: in __all__ but not defined: {missing}"


def test_maps_never_imports_models() -> None:
    """gauss-flows-maps sits below gauss-flows-models (Core under GeoML)."""
    src = ROOT / "packages" / "gauss-flows-maps" / "src"
    offenders = [
        str(path.relative_to(ROOT))
        for path in src.rglob("*.py")
        if re.search(r"^\s*(from|import) gauss_flows_models\b", path.read_text(), re.M)
    ]
    assert not offenders


@pytest.mark.docs
@pytest.mark.skipif(not API_DOCS.is_dir(), reason="docs/ is not present")
def test_every_exported_name_has_an_api_entry() -> None:
    """Each public name has a ``::: <package>.<module>.<name>`` in docs/api."""
    text = "\n".join(p.read_text(encoding="utf-8") for p in API_DOCS.glob("*.md"))
    documented = set(
        re.findall(r"^::: (gauss_flows_m\w+\.\w+\.\w+)", text, re.MULTILINE)
    )
    exported = {
        f"{module}.{name}"
        for module in MODULES
        for name in importlib.import_module(module).__all__
    }
    assert exported - documented == set(), "missing API entries"
    assert documented - exported == set(), "entries not exported"
