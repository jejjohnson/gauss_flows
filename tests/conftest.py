"""Shared fixtures for gauss_flows tests."""

import zlib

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
