# Bijections

A bijection is an exactly invertible map $f:\mathbb{R}^D\!\to\mathbb{R}^D$ paired with the
log-absolute-determinant of its Jacobian. Under the change-of-variables formula a base
density $p_Z$ pushes forward to

$$
\log p_X(x) \;=\; \log p_Z\!\big(f(x)\big) \;+\; \log\left|\det \frac{\partial f}{\partial x}\right|,
$$

so each layer exposes its map and the log-determinant of its Jacobian in **both** directions —
`transform_and_log_det` and `inverse_and_log_det`, each returning `(y, log_det)`. Per the
[FlowJax](https://danielward27.github.io/flowjax/) convention a
[`Transformed`](https://danielward27.github.io/flowjax/) distribution applies `transform` when
**sampling** (base → data) and `inverse` when **evaluating density** (data → base — the $f$ in
the formula above), so a layer's data/latent orientation is set by how it is composed, not by
the method name. Generative-only layers such as `PlanarFlow` / `SylvesterFlow` implement only
`transform_and_log_det`. All layers below subclass
[`flowjax.bijections.AbstractBijection`](https://danielward27.github.io/flowjax/) and follow
the **single-event** convention (`x.shape == self.shape`, scalar `log_det`); batch with
`jax.vmap`.

## Coupling layers

Coupling layers split the input into two halves, leave one half untouched, and transform the
other half with an elementwise bijection whose parameters are predicted by a neural network
from the untouched half. The Jacobian is triangular, so `log_det` is a cheap sum and the
inverse is closed-form — the workhorse of expressive flows.

Every coupling starts as its unconditional self. `GINCoupling` and `ContinuousAffineCoupling` read their shift $\gvect{\beta}$ and scale $\gvect{\gamma}$ from the shared [`AffineModulation`](conditioning.md) of the untouched half (and the condition), whose readout starts at zero weight and bias $(\vect{0}, r_0)$, so $\gvect{\gamma} = \vect{1}$ and $\gvect{\beta} = \vect{0}$ for every input; they take `nn_width`, `nn_depth`, `activation`, `readout_scale` and `scale_map`, or a pre-built `modulation`. The couplings built on FlowJax's `Coupling` (`AffineCoupling`, `RQSplineCoupling`, `CircularRQSplineCoupling`, `DeepSigmoidCoupling`, `MixtureGaussianCDFCoupling`) zero their network's readout with `zero_readout`, and FlowJax adds the network's output to the transformer's initial parameters, so the transformer starts at its initial value for every input: the identity for all of them except `DeepSigmoidCoupling`, whose initial transformer is a fixed sum of sigmoids rather than the identity.

::: gauss_flows_maps.bijections.AffineCoupling

::: gauss_flows_maps.bijections.GINCoupling

::: gauss_flows_maps.bijections.RQSplineCoupling

::: gauss_flows_maps.bijections.CircularRQSplineCoupling

::: gauss_flows_maps.bijections.DeepSigmoidCoupling

::: gauss_flows_maps.bijections.MixtureGaussianCDFCoupling

::: gauss_flows_maps.bijections.ContinuousAffineCoupling

## Marginal (elementwise) transforms

Marginal transforms act independently on each coordinate — the Gaussianization "G" step that
reshapes per-dimension marginals toward a target (usually a standard normal or a uniform).
Because they are diagonal, the Jacobian determinant is the product of per-coordinate
derivatives.

::: gauss_flows_maps.bijections.MixtureGaussianCDF

::: gauss_flows_maps.bijections.MixtureLogisticCDF

::: gauss_flows_maps.bijections.RQSplineMarginal

::: gauss_flows_maps.bijections.CircularRationalQuadraticSpline

::: gauss_flows_maps.bijections.HistogramCDF

::: gauss_flows_maps.bijections.InverseGaussCDF

::: gauss_flows_maps.bijections.Elementwise

`Elementwise` turns an elementwise map of `gauss_flows_maps.reparam` (exp, softplus or sigmoid with bounds) into a bijection, with its log-Jacobian taken from the map's `log_derivative`.

The positive parameters of the layers on this page are stored as leaves of the same maps, `Reparametrised("softplus", lower=floor).parameter(value)`: `ActNorm` and `ActNorm1D` keep `scale` (floor 1e-5), the two GDN layers keep `beta` (floor `beta_floor`) and `gamma` (no floor), `MixtureGaussianCDF` and `MixtureLogisticCDF` keep `scales` (floor 5e-3), and `CircularRationalQuadraticSpline` keeps its free derivatives (floor `min_derivative`). `DeepSigmoidCoupling`'s transformer keeps `base_scale`, `amplitudes` and `slopes` (floor 1e-4). `PlanarFlow` computes its constraint −1 + softplus(w·u) with the map's `forward`.

## Linear & rotation layers

Linear layers mix information across coordinates — the rotation "R" step of RBIG. A rotation
$W$ contributes $\log|\det W|$ (zero for an orthogonal $W$) and, by decorrelating dimensions,
lets the next marginal step make progress.

::: gauss_flows_maps.bijections.HouseholderRotation

::: gauss_flows_maps.bijections.OrthogonalRotation

::: gauss_flows_maps.bijections.FixedRotation

::: gauss_flows_maps.bijections.LULinearPermute

::: gauss_flows_maps.bijections.Invertible1x1Conv

::: gauss_flows_maps.bijections.Orthogonal1x1Conv

::: gauss_flows_maps.bijections.OrthogonalConvExponential

::: gauss_flows_maps.bijections.MatrixExponential

::: gauss_flows_maps.bijections.HaarWavelet

## Normalisation layers

Normalisation layers rescale and recentre activations between flow blocks, stabilising both
training and the conditioning of downstream rotations.

::: gauss_flows_maps.bijections.ActNorm

::: gauss_flows_maps.bijections.ActNorm1D

::: gauss_flows_maps.bijections.BatchNorm

::: gauss_flows_maps.bijections.GeneralizedDivisiveNormalization

::: gauss_flows_maps.bijections.GeneralizedDivisiveNormalization1D

## Periodic layers

Periodic layers operate on angular (circular) coordinates living on $[-\pi, \pi)$, for flows
on the torus or sphere.

::: gauss_flows_maps.bijections.PeriodicShift

::: gauss_flows_maps.bijections.PeriodicWrap

## Reshape layers

::: gauss_flows_maps.bijections.Squeeze

## Classic residual flows

Residual flows apply a low-rank perturbation $x + u\,h(w^\top x + b)$. The determinant follows
from the matrix-determinant lemma, so `log_det` stays cheap despite the full-rank coupling
across coordinates.

::: gauss_flows_maps.bijections.PlanarFlow

::: gauss_flows_maps.bijections.SylvesterFlow

## Continuous (FFJORD) flows

A continuous normalizing flow replaces the discrete layer stack with an ODE
$\dot{x} = v_\theta(t, x)$ integrated over $t\in[0,1]$. The log-density change accumulates the
instantaneous trace of the Jacobian,

$$
\log p_X(x(0)) \;=\; \log p_Z(x(1)) + \int_0^1 \nabla\!\cdot\, v_\theta\big(t, x(t)\big)\,\mathrm{d}t,
$$

estimated exactly (small $D$) or with the Hutchinson trace estimator. The `Diffeq*` networks
parameterise $v_\theta$, the `Time*` nets embed $t$, and `pack_time_control` bundles the time
and optional control signal into the `condition` FlowJax threads through the solver.

::: gauss_flows_models.flows.FFJORD

::: gauss_flows_models.flows.DiffeqMLP

::: gauss_flows_models.flows.DiffeqConcat

::: gauss_flows_maps.bijections.TimeIdentity

::: gauss_flows_maps.bijections.TimeTanh

::: gauss_flows_maps.bijections.TimeFourier

::: gauss_flows_maps.conditioning.pack_time_control

::: gauss_flows_maps.conditioning.unpack_time_control

::: gauss_flows_maps.conditioning.time_control_cond_shape

## Conditional wrappers

`Conditioner` modulates an unconditional bijection $f$ by a context $\vect{c}$ through the shared [`AffineModulation`](conditioning.md), $\vect{y} = \gvect{\gamma}(\vect{c}) \odot f(\vect{x}) + \gvect{\beta}(\vect{c})$ with log-Jacobian $\log |\det \partial f / \partial \vect{x}| + \sum_i \log \gamma_i(\vect{c})$. The modulation's readout starts at zero, so the layer equals $f$ for every context at initialisation and the step-0 likelihood is the unconditional flow's.

::: gauss_flows_maps.conditioning.Conditioner
