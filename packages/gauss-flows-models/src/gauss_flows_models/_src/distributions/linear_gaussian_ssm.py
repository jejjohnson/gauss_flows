"""Linear-Gaussian state-space model as a FlowJax distribution over a series.

`LinearGaussianSSM` scores a whole series y_1:T with gaussx's Kalman filter and
draws one by ancestral sampling; `LinearGaussianSSM.from_sde` builds the
Gaussian process of a gaussx `SDEKernel` at irregular times.
"""

# ruff: noqa: RUF003

from __future__ import annotations

import equinox as eqx
import gaussx_infer
import gaussx_linalg
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
from flowjax.distributions import AbstractDistribution
from jax import Array
from jaxtyping import ArrayLike, PRNGKeyArray


def _psd_sqrt(covariance: Array) -> Array:
    """Symmetric square root of one PSD matrix or of a stack over time.

    gaussx's root clamps negative eigenvalues to zero, so a singular
    covariance (the Q₁ = 0 of `LinearGaussianSSM.from_sde`) gets an exact
    zero root where a Cholesky factor would return ``NaN``.

    Args:
        covariance: A covariance (N, N) or a stack of them (T, N, N).

    Returns:
        Σ^½ with the shape of ``covariance``.
    """

    def _single(matrix: Array) -> Array:
        operator = lx.MatrixLinearOperator(matrix, lx.positive_semidefinite_tag)
        return gaussx_linalg.sqrt(operator).as_matrix()

    if covariance.ndim == 3:
        return jax.vmap(_single)(covariance)
    return _single(covariance)


class LinearGaussianSSM(AbstractDistribution):
    """p(y_1:T) of a linear-Gaussian state-space model; event shape (T, M).

        s_t = A_t s_{t−1} + q_t,   q_t ~ 𝒩(0, Q_t)
        y_t = H_t s_t + v_t,       v_t ~ 𝒩(0, R_t)

    with s_0 ~ 𝒩(m₀, P₀), a state s_t ∈ ℝᴺ, an observation y_t ∈ ℝᴹ and
    t = 1, …, T. The density is log p(y_1:T), the ``log_likelihood`` of
    `gaussx_infer.kalman_filter`. The filter predicts before each update, so row 0
    of an event is y₁, scored against A₁ s₀ rather than against s₀.

    Each of A_t, H_t, Q_t and R_t is either one matrix shared by every step or
    a stack over the T steps (a time-varying model). The matrices are plain
    array leaves, so they train; keeping Q_t, R_t and P₀ positive
    semi-definite is the caller's job (for instance through
    `gauss_flows_maps.reparam.CholeskyFactor`).

    With ``masked=True`` the distribution consumes a boolean observation mask
    of shape (T, M) as its ``condition``, and ``log_prob`` is the exact
    marginal log p(y_obs) over the entries where the mask is true; masked
    entries are never read, so they may hold ``NaN``. A non-``None``
    ``cond_shape`` is how `gauss_flows_models.filters.normalizing_kalman_filter`
    recognises a masked base. Sampling ignores the mask and draws every entry,
    which is the model's imputation of the unobserved ones.

    Args:
        transition: Dynamics A_t, (N, N) or (T, N, N).
        obs_model: Observation operator H_t, (M, N) or (T, M, N).
        process_noise: Process-noise covariance Q_t, (N, N) or (T, N, N).
        obs_noise: Observation-noise covariance R_t, (M, M) or (T, M, M).
        init_mean: Prior mean m₀ of s₀, (N,).
        init_cov: Prior covariance P₀ of s₀, (N, N).
        n_steps: Number of steps T.
        masked: Whether the distribution consumes an observation mask of shape
            (T, M) as its condition. Defaults to ``False``.

    Raises:
        ValueError: If ``n_steps`` is not positive, or if a matrix has the
            wrong rank, a leading time axis other than ``n_steps``, or sizes
            that disagree with N (from ``init_mean``) or M (from
            ``obs_model``).

    Shape:
        - ``log_prob``: (T, M) → scalar, with condition (T, M) when masked
        - ``sample(key, sample_shape)``: (*sample_shape, T, M)

    Examples:
        A damped random walk in four channels, observed with noise:

        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> from gauss_flows_models.distributions import LinearGaussianSSM
        >>> ssm = LinearGaussianSSM(
        ...     transition=0.9 * jnp.eye(4), obs_model=jnp.eye(4),
        ...     process_noise=0.1 * jnp.eye(4), obs_noise=0.1 * jnp.eye(4),
        ...     init_mean=jnp.zeros(4), init_cov=jnp.eye(4), n_steps=8,
        ... )
        >>> y = ssm.sample(jr.key(0), (3,))
        >>> y.shape, ssm.log_prob(y).shape
        ((3, 8, 4), (3,))

        The masked form marginalises the entries where the mask is false:

        >>> masked = LinearGaussianSSM(
        ...     transition=0.9 * jnp.eye(4), obs_model=jnp.eye(4),
        ...     process_noise=0.1 * jnp.eye(4), obs_noise=0.1 * jnp.eye(4),
        ...     init_mean=jnp.zeros(4), init_cov=jnp.eye(4), n_steps=8,
        ...     masked=True,
        ... )
        >>> mask = jr.bernoulli(jr.key(1), 0.7, (8, 4))
        >>> masked.cond_shape, masked.log_prob(y[0], condition=mask).shape
        ((8, 4), ())

    References:
        Särkkä, S. and Svensson, L. (2023). Bayesian Filtering and Smoothing,
        2nd edition. Cambridge University Press.
    """

    transition: Array
    obs_model: Array
    process_noise: Array
    obs_noise: Array
    init_mean: Array
    init_cov: Array
    shape: tuple[int, int] = eqx.field(static=True)
    cond_shape: tuple[int, int] | None = eqx.field(static=True)

    def __init__(
        self,
        transition: ArrayLike,
        obs_model: ArrayLike,
        process_noise: ArrayLike,
        obs_noise: ArrayLike,
        init_mean: ArrayLike,
        init_cov: ArrayLike,
        *,
        n_steps: int,
        masked: bool = False,
    ):
        if n_steps < 1:
            raise ValueError(f"n_steps must be positive; got {n_steps}.")
        init_mean = jnp.asarray(init_mean)
        obs_model = jnp.asarray(obs_model)
        if init_mean.ndim != 1:
            raise ValueError(f"init_mean must have shape (N,); got {init_mean.shape}.")
        if obs_model.ndim not in (2, 3):
            raise ValueError(
                f"obs_model must have shape (M, N) or (T, M, N); got {obs_model.shape}."
            )
        state_size = init_mean.shape[0]
        obs_size = obs_model.shape[-2]

        # Each matrix: its name, its value and the trailing (rows, cols) it needs.
        expected = {
            "transition": (transition, (state_size, state_size)),
            "obs_model": (obs_model, (obs_size, state_size)),
            "process_noise": (process_noise, (state_size, state_size)),
            "obs_noise": (obs_noise, (obs_size, obs_size)),
        }
        matrices = {}
        for name, (value, trailing) in expected.items():
            array = jnp.asarray(value)
            allowed = (trailing, (n_steps, *trailing))
            if array.shape not in allowed:
                raise ValueError(
                    f"{name} must have shape {trailing} (time-invariant) or "
                    f"{(n_steps, *trailing)} (time-varying, n_steps={n_steps}); "
                    f"got {array.shape}."
                )
            matrices[name] = array
        init_cov = jnp.asarray(init_cov)
        if init_cov.shape != (state_size, state_size):
            raise ValueError(
                f"init_cov must have shape {(state_size, state_size)}; got "
                f"{init_cov.shape}."
            )

        self.transition = matrices["transition"]
        self.obs_model = matrices["obs_model"]
        self.process_noise = matrices["process_noise"]
        self.obs_noise = matrices["obs_noise"]
        self.init_mean = init_mean
        self.init_cov = init_cov
        self.shape = (n_steps, obs_size)
        self.cond_shape = (n_steps, obs_size) if masked else None

    def _log_prob(self, x: Array, condition: Array | None = None) -> Array:
        # FlowJax hands the condition over as floats; the filter wants booleans.
        mask = None if condition is None else condition.astype(bool)
        # log p(y_1:T) = ∑_t log 𝒩(y_t; H_t m_t|t−1, H_t P_t|t−1 H_tᵀ + R_t)
        state = gaussx_infer.kalman_filter(
            self.transition,
            self.obs_model,
            self.process_noise,
            self.obs_noise,
            x,
            self.init_mean,
            self.init_cov,
            mask=mask,
        )
        return state.log_likelihood

    def _sample(self, key: PRNGKeyArray, condition: Array | None = None) -> Array:
        n_steps = self.shape[0]

        def _over_time(matrix: Array) -> Array:
            # (rows, cols) or (T, rows, cols) -> (T, rows, cols)
            return jnp.broadcast_to(matrix, (n_steps, *matrix.shape[-2:]))

        # Roots before broadcasting: a time-invariant Q or R is factored once.
        transitions = _over_time(self.transition)
        obs_models = _over_time(self.obs_model)
        process_roots = _over_time(_psd_sqrt(self.process_noise))
        obs_roots = _over_time(_psd_sqrt(self.obs_noise))

        init_key, step_key = jr.split(key)
        # s₀ = m₀ + P₀^½ ε,  ε ~ 𝒩(0, I)
        init_noise = jr.normal(init_key, self.init_mean.shape, self.init_mean.dtype)
        init_state = self.init_mean + _psd_sqrt(self.init_cov) @ init_noise
        step_keys = jr.split(step_key, n_steps)

        def step(previous_state, inputs):
            transition, obs_model, process_root, obs_root, step_key = inputs
            state_key, obs_key = jr.split(step_key)
            state_noise = jr.normal(state_key, previous_state.shape, init_state.dtype)
            # s_t = A_t s_{t−1} + Q_t^½ ε_t
            state = transition @ previous_state + process_root @ state_noise
            obs_noise = jr.normal(obs_key, (obs_model.shape[0],), init_state.dtype)
            # y_t = H_t s_t + R_t^½ ν_t
            observation = obs_model @ state + obs_root @ obs_noise
            return state, observation

        inputs = (transitions, obs_models, process_roots, obs_roots, step_keys)
        _, observations = jax.lax.scan(step, init_state, inputs)  # (T, M)
        return observations

    @classmethod
    def from_sde(
        cls,
        kernel: gaussx_infer.SDEKernel,
        times: ArrayLike,
        obs_noise: ArrayLike,
        *,
        masked: bool = False,
    ) -> LinearGaussianSSM:
        """A Gaussian process at ``times`` from a gaussx SDE kernel; event (T, 1).

            y = f(t_1:T) + v,   f ~ 𝒢𝒫(0, k),   v ~ 𝒩(0, σ_v² I)

        The kernel's continuous-time SDE is discretised over the gaps
        Δ_t = t_t − t_{t−1} by ``kernel.discretise_sequence``, giving (A_t,
        Q_t) for t = 2, …, T. The first observation sees the stationary prior
        directly, so A₁ = I and Q₁ = 0 (the convention `gaussx_infer.kalman_filter`
        gives for observing the prior at the first step), with m₀ = 0,
        P₀ = Σ_∞ from ``kernel.initial_covariance()``, H from
        ``kernel.sde_params().H`` and R = σ_v² I. The result is the Gaussian
        process whose covariance at ``times`` is the kernel matrix, evaluated
        in O(T N³) for a state of size N rather than O(T³).

        Args:
            kernel: A stationary gaussx `SDEKernel`, such as
                ``gaussx_infer.MaternSDE(variance=1.0, lengthscale=5.0, order=1)``.
            times: Observation times t_1:T, sorted increasing, (T,).
            obs_noise: Observation-noise variance σ_v², a scalar.
            masked: Whether the result consumes an observation mask of shape
                (T, 1) as its condition. Defaults to ``False``.

        Returns:
            A `LinearGaussianSSM` with event shape (T, 1).

        Raises:
            ValueError: If ``times`` is not one-dimensional and non-empty, or
                if ``obs_noise`` is not a scalar.

        Shape:
            - ``times``: (T,)
            - Returned event: (T, 1)

        Examples:
            A Matérn-3/2 process at eight irregular times, observed with
            noise variance 0.01:

            >>> import gaussx_infer
            >>> import gaussx_linalg
            >>> import jax.numpy as jnp
            >>> import jax.random as jr
            >>> from gauss_flows_models.distributions import LinearGaussianSSM
            >>> times = jnp.sort(jr.uniform(jr.key(2), (8,)) * 30.0)
            >>> kernel = gaussx_infer.MaternSDE(variance=1.0, lengthscale=5.0, order=1)
            >>> gp = LinearGaussianSSM.from_sde(kernel, times, obs_noise=0.01)
            >>> gp.shape, gp.log_prob(gp.sample(jr.key(3))).shape
            ((8, 1), ())

        References:
            Särkkä, S. and Solin, A. (2019). Applied Stochastic Differential
            Equations. Cambridge University Press.
        """
        times = jnp.asarray(times)
        if times.ndim != 1 or times.shape[0] < 1:
            raise ValueError(
                f"times must have shape (T,) with T ≥ 1; got {times.shape}."
            )
        obs_noise = jnp.asarray(obs_noise)
        if obs_noise.ndim != 0:
            raise ValueError(
                f"obs_noise must be a scalar variance; got shape {obs_noise.shape}."
            )

        # Δ_t = t_t − t_{t−1} for t = 2, …, T
        gaps = jnp.diff(times)  # (T − 1,)
        later_transitions, later_noises = kernel.discretise_sequence(gaps)
        stationary_cov = kernel.initial_covariance()  # (N, N)
        state_size = stationary_cov.shape[0]
        dtype = stationary_cov.dtype
        # A₁ = I and Q₁ = 0: the first observation sees s₀ ~ 𝒩(0, Σ_∞) itself.
        first_transition = jnp.eye(state_size, dtype=dtype)[None]  # (1, N, N)
        first_noise = jnp.zeros((1, state_size, state_size), dtype=dtype)
        transitions = jnp.concatenate([first_transition, later_transitions])
        process_noises = jnp.concatenate([first_noise, later_noises])  # (T, N, N)

        obs_operator = kernel.sde_params().H  # (1, N)
        # R = σ_v² I
        obs_covariance = obs_noise.astype(dtype) * jnp.eye(1, dtype=dtype)
        return cls(
            transitions,
            obs_operator,
            process_noises,
            obs_covariance,
            jnp.zeros(state_size, dtype=dtype),
            stationary_cov,
            n_steps=times.shape[0],
            masked=masked,
        )


__all__ = ["LinearGaussianSSM"]
