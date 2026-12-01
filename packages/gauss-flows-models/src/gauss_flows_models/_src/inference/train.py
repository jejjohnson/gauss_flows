"""Training utilities for Gaussianization flows.

`fit_gaussianization_flow` stays a thin wrapper over
`flowjax.train.fit_to_data` rather than moving to pipekit-train (audited in
gauss_flows#176). pipekit-train runs a training as a pipekit operator: the
flow would have to be wrapped as an operator and its data as a hashed
dataset, and its Equinox backend brings optax, Grain and Orbax, while one
flow fitted by maximum likelihood with early stopping on a validation split
is exactly what `fit_to_data` already does, with no dependency beyond
flowjax. A pipeline that wants a flow's training recorded and swept can run
pipekit-train over the flow from outside gauss_flows.
"""

from __future__ import annotations

from flowjax.distributions import AbstractDistribution
from flowjax.train.loops import fit_to_data
from jaxtyping import ArrayLike, PRNGKeyArray


def fit_gaussianization_flow(
    key: PRNGKeyArray,
    dist: AbstractDistribution,
    data: ArrayLike,
    *,
    learning_rate: float = 5e-4,
    max_epochs: int = 100,
    max_patience: int = 5,
    batch_size: int = 256,
    val_prop: float = 0.1,
    show_progress: bool = True,
) -> tuple[AbstractDistribution, dict[str, list[float]]]:
    """Fit a Gaussianization flow to data by maximum likelihood.

    Thin wrapper around `flowjax.train.fit_to_data` with sensible
    defaults for Gaussianization flows. Minimises the negative
    log-likelihood with Adam and early stopping on a held-out validation
    split, returning the best-performing parameters.

    Args:
        key: JAX random key.
        dist: A flowjax distribution (e.g. from
            `gauss_flows.gaussianization_flow`).
        data: Training data array of shape ``(n_samples, n_dims)``.
        learning_rate: Adam optimizer learning rate. Defaults to 5e-4.
        max_epochs: Maximum training epochs. Defaults to 100.
        max_patience: Early stopping patience in epochs. Defaults to 5.
        batch_size: Batch size for training. Defaults to 256.
        val_prop: Proportion of data to use for validation. Defaults to 0.1.
        show_progress: Whether to show a progress bar. Defaults to True.

    Returns:
        A tuple ``(trained_dist, losses)`` where ``trained_dist`` is the
        fitted flow and ``losses`` is a dict with ``"train"`` and ``"val"``
        lists of per-epoch losses.

    Examples:
        ```python
        import jax.random as jr
        from gauss_flows_models.flows import gaussianization_flow
        from gauss_flows_models.inference import fit_gaussianization_flow

        data = jr.normal(jr.key(0), (1024, 2))
        flow = gaussianization_flow(jr.key(1), n_dims=2, n_layers=2)
        trained, losses = fit_gaussianization_flow(
            jr.key(2), flow, data, max_epochs=5, show_progress=False
        )
        ```
    """
    return fit_to_data(
        key,
        dist,
        data,
        learning_rate=learning_rate,
        max_epochs=max_epochs,
        max_patience=max_patience,
        batch_size=batch_size,
        val_prop=val_prop,
        show_progress=show_progress,
    )


__all__ = ["fit_gaussianization_flow"]
