"""Tests for the loss and the training loop."""

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import optax
import paramax
import pytest
from flowjax.bijections import Affine, Chain
from flowjax.distributions import Normal, Transformed
from flowjax.flows import masked_autoregressive_flow
from gauss_flows_maps.bijections import AffineCoupling, FixedRotation
from gauss_flows_models.distributions import ConditionalDiagGaussian
from gauss_flows_models.flows import (
    FFJORD,
    ClassCondFlow,
    SurVAEFlow,
    gaussianization_flow,
)
from gauss_flows_models.inference import (
    fit_gaussianization_flow,
    negative_log_likelihood,
)


def _affine_flow():
    """A two-dimensional flow with one free affine layer, cheap to compile."""
    return Transformed(Normal(jnp.zeros(2)), Affine(jnp.zeros(2), jnp.ones(2)))


def test_negative_log_likelihood_matches_the_normal_closed_form():
    x = jnp.array([[0.0, 0.0], [1.0, -2.0]])
    # -log N(x; 0, I) = (d/2) log 2π + ½‖x‖², averaged over the batch
    expected = jnp.log(2 * jnp.pi) + 0.25 * (0.0 + 5.0)
    loss = negative_log_likelihood(Normal(jnp.zeros(2)), x)
    assert jnp.allclose(loss, expected)


def test_negative_log_likelihood_unwraps_paramax_leaves():
    # loc = u + 1 with u = 0 must give the same loss as loc = 1
    flow = eqx.tree_at(
        lambda f: f.bijection.loc,
        _affine_flow(),
        paramax.Parameterize(lambda u: u + 1.0, jnp.zeros(2)),
    )
    plain = Transformed(Normal(jnp.zeros(2)), Affine(jnp.ones(2), jnp.ones(2)))
    x = jnp.ones((3, 2))
    expected = negative_log_likelihood(plain, x)
    assert jnp.allclose(negative_log_likelihood(flow, x), expected)


def test_negative_log_likelihood_needs_a_key_for_survae():
    flow = SurVAEFlow(Normal(jnp.zeros(2)), [AffineCoupling(jr.key(0), shape=(2,))])
    with pytest.raises(ValueError, match="key"):
        negative_log_likelihood(flow, jnp.zeros((4, 2)))


def _per_row_loss(flow, x, key, conditions, **kw):
    """The loss rebuilt one row at a time, with the keys the loss draws."""
    keys = jr.split(key, x.shape[0])
    rows = [
        flow.log_prob(x[b], keys[b], **{kw.get("name", "condition"): conditions[b]})
        for b in range(x.shape[0])
    ]
    return -jnp.mean(jnp.stack(rows))


def test_negative_log_likelihood_maps_one_condition_per_row(key):
    base = ConditionalDiagGaussian(jr.key(1), event_shape=(2,), cond_dim=3)
    flow = SurVAEFlow(base, [AffineCoupling(jr.key(2), shape=(2,), cond_dim=3)])
    x = jr.normal(jr.key(3), (5, 2))
    conditions = jr.normal(jr.key(4), (5, 3))
    loss = negative_log_likelihood(flow, x, key=key, condition=conditions)
    assert jnp.allclose(loss, _per_row_loss(flow, x, key, conditions), atol=1e-5)
    # one condition for the whole batch is shared by every row
    shared = negative_log_likelihood(flow, x, key=key, condition=conditions[0])
    expected = _per_row_loss(flow, x, key, jnp.broadcast_to(conditions[0], (5, 3)))
    assert jnp.allclose(shared, expected, atol=1e-5)


def test_negative_log_likelihood_maps_one_label_per_row(key):
    flow = ClassCondFlow(
        jr.key(1),
        n_classes=3,
        event_shape=(2,),
        transforms=[AffineCoupling(jr.key(2), shape=(2,))],
    )
    x = jr.normal(jr.key(3), (4, 2))
    labels = jnp.array([0, 1, 2, 1])
    loss = negative_log_likelihood(flow, x, key=key, condition=labels)
    expected = _per_row_loss(flow, x, key, labels, name="label")
    assert jnp.allclose(loss, expected, atol=1e-5)


def test_fit_rejects_mismatched_condition(key, data_2d):
    with pytest.raises(ValueError, match="condition"):
        fit_gaussianization_flow(key, _affine_flow(), data_2d, condition=jnp.zeros(3))


def test_fit_rejects_an_empty_split(key, data_2d):
    with pytest.raises(ValueError, match="val_prop"):
        fit_gaussianization_flow(key, _affine_flow(), data_2d, val_prop=0.0)


@pytest.mark.slow
def test_fit_returns_the_best_epoch(key):
    # Large steps make the validation loss oscillate, so the last epoch is
    # usually not the best one and the return value is what is checked.
    x = 3.0 + 0.5 * jr.normal(key, (200, 2))
    trained, losses = fit_gaussianization_flow(
        jr.key(1),
        _affine_flow(),
        x,
        optimizer=optax.sgd(0.5),
        max_epochs=12,
        max_patience=12,
        batch_size=50,
        show_progress=False,
    )
    # the same split as the loop: one split of the key, one permutation
    _, split_key = jr.split(jr.key(1))
    x_val = x[jr.permutation(split_key, 200)[180:]]
    best = negative_log_likelihood(trained, x_val)
    assert jnp.allclose(best, min(losses["val"]), rtol=1e-5)
    assert len(losses["train"]) == len(losses["val"]) == 12


@pytest.mark.slow
def test_fit_keeps_a_frozen_leaf_fixed_under_adamw(key, data_2d):
    rotation = jnp.array([[0.6, -0.8], [0.8, 0.6]])
    flow = Transformed(
        Normal(jnp.zeros(2)),
        Chain([FixedRotation(rotation), Affine(jnp.zeros(2), jnp.ones(2))]),
    )
    trained, _ = fit_gaussianization_flow(
        key,
        flow,
        data_2d,
        optimizer=optax.adamw(1e-2, weight_decay=0.1),
        max_epochs=3,
        batch_size=32,
        show_progress=False,
    )
    assert jnp.array_equal(trained.bijection.bijections[0].matrix, rotation)
    moved = trained.bijection.bijections[1].loc
    assert not jnp.allclose(moved, 0.0)


@pytest.mark.slow
def test_fit_gaussianization_flow(key, data_2d):
    flow = gaussianization_flow(key, n_dims=2, n_layers=2, n_components=4)
    trained_flow, losses = fit_gaussianization_flow(
        key,
        flow,
        data_2d,
        max_epochs=3,
        batch_size=32,
        show_progress=False,
    )
    assert len(losses["train"]) == len(losses["val"]) == 3
    assert isinstance(trained_flow, Transformed)
    assert trained_flow.shape == flow.shape


@pytest.mark.slow
def test_fit_survae_flow_without_a_wrapper(key, data_2d):
    flow = SurVAEFlow(Normal(jnp.zeros(2)), [AffineCoupling(jr.key(3), shape=(2,))])
    trained, losses = fit_gaussianization_flow(
        key, flow, data_2d, learning_rate=1e-2, max_epochs=20, show_progress=False
    )
    assert isinstance(trained, SurVAEFlow)
    assert min(losses["val"]) < losses["val"][0]


@pytest.mark.slow
def test_fit_conditional_flow(key):
    cond = jr.normal(key, (256, 1))
    x = cond + 0.1 * jr.normal(jr.key(7), (256, 2))
    flow = masked_autoregressive_flow(
        jr.key(3), base_dist=Normal(jnp.zeros(2)), cond_dim=1
    )
    trained, losses = fit_gaussianization_flow(
        key,
        flow,
        x,
        condition=cond,
        learning_rate=1e-2,
        max_epochs=20,
        show_progress=False,
    )
    assert min(losses["val"]) < losses["val"][0]
    assert trained.cond_shape == (1,)


@pytest.mark.slow
def test_fit_ffjord_leaves_its_trace_key_alone(key, data_2d):
    flow = Transformed(Normal(jnp.zeros(2)), FFJORD(jr.key(2), shape=(2,)))
    trained, _ = fit_gaussianization_flow(
        key, flow, data_2d, max_epochs=2, batch_size=32, show_progress=False
    )
    same = eqx.tree_equal(trained.bijection.trace_key, flow.bijection.trace_key)
    assert bool(same)
