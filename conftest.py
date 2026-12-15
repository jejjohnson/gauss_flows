"""Shared fixtures for gauss_flows tests."""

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
