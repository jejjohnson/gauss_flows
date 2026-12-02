"""Shared fixtures for gauss_flows tests."""

import zlib

import equinox as eqx
import jax
import jax.random as jr
import pytest


@pytest.fixture
def key():
    return jr.key(42)


@pytest.fixture
def key2():
    return jr.key(123)


@pytest.fixture
def data_2d(key):
    """Small 2D Gaussian dataset for testing."""
    return jr.normal(key, (100, 2))


@pytest.fixture
def data_4d(key):
    """Small 4D Gaussian dataset for testing."""
    return jr.normal(key, (100, 4))


@pytest.fixture
def random_gradient_steps():
    """Move a model off its initialisation by plain SGD on a random objective.

    Returns a function ``(model, objective, key, *, steps=10, learning_rate=1e-2)``
    that takes ``steps`` gradient steps of ``objective(model, step_key)``, with a
    fresh key at each step, so a layer that starts as the identity can be tested
    away from it (the round-trip gate B-G3 of jejjohnson/gauss_flows#180).
    """

    def run(model, objective, key, *, steps=10, learning_rate=1e-2):
        for step in range(steps):
            step_key = jr.fold_in(key, step)
            grads = eqx.filter_grad(objective)(model, step_key)
            updates = jax.tree_util.tree_map(lambda g: -learning_rate * g, grads)
            model = eqx.apply_updates(model, updates)
        return model

    return run


# --- CI sharding --------------------------------------------------------------
# ``pytest --shard=i/n`` keeps the tests whose node id hashes to shard ``i`` of
# ``n`` (1-based). CI runs each shard on its own runner, so a PR waits for the
# longest shard rather than for the whole suite. The hash is of the node id, so
# every test lands in exactly one shard and a new test needs no bookkeeping.


def pytest_addoption(parser):
    parser.addoption(
        "--shard",
        default=None,
        help="Run only shard i of n, written i/n (1-based), e.g. --shard=2/4.",
    )


def pytest_collection_modifyitems(config, items):
    spec = config.getoption("--shard")
    if spec is None:
        return
    index, count = (int(part) for part in spec.split("/"))
    if not 1 <= index <= count:
        raise pytest.UsageError(f"--shard={spec}: need 1 <= i <= n.")
    kept, dropped = [], []
    for item in items:
        shard = zlib.crc32(item.nodeid.encode()) % count + 1
        (kept if shard == index else dropped).append(item)
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = kept
