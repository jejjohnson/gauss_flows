---
title: Tutorials
short_title: Tutorials
---

Gaussianization is a transformation: an invertible map that sends data to a standard Gaussian, $\vect{z} = f(\vect{x})$ with $\vect{z} \sim \mathcal{N}(\vect{0}, \mat{I})$. These tutorials build that idea from the change of variables up to its applications, one part at a time, and check each step against [`rbig`](https://github.com/jejjohnson/rbig) and `gauss_flows`.

The curriculum is organised along three axes:

1. **What we map with:** one-dimensional marginals, rotations, couplings, ODEs and surjections.
2. **How we fit it:** iteratively and greedily, layer by layer, or end to end by maximum likelihood.
3. **What we do with it:** sampling, density estimation, information-theoretic measures, inverse problems, filtering and fair learning.

The normalizing-flow cousins of Gaussianization (MAF, IAF, NSF, Glow, FFJORD) appear as bridges, not as topics of their own, except where one is the canonical implementation of a Gaussianization idea. Every display equation is written once and collected in the [equation bank](../equations.md), with the notation used throughout.

## Curriculum at a glance

Parts 0 to 3 are written and Part 4 is under way; the rest are planned, and their notebooks will be linked here as they land.

- **[Part 0 · Foundations](00_foundations/foundations.md)**
  - 0.A · Change of variables and the log-determinant: [change of variables](00_foundations/00_change_of_variables.ipynb), [composition](00_foundations/01_composition_logdet.ipynb), [forward and inverse](00_foundations/02_forward_vs_inverse.ipynb)
  - 0.B · [Why a standard Gaussian as the target](00_foundations/03_why_standard_gaussian.ipynb)
  - 0.C · [Density destructors](00_foundations/04_density_destructors.ipynb)
  - 0.D · [Numerical mechanics](00_foundations/05_numerical_mechanics.ipynb)
  - 0.E · [Diagnostics](00_foundations/06_gaussianity_diagnostics.ipynb)
- **[Part 1 · Marginal transforms](01_marginal_transforms/marginal_transforms.md)**
  - 1.A · [Empirical CDF and histograms](01_marginal_transforms/00_ecdf_histograms.ipynb)
  - 1.B · [KDE and Gaussian-mixture CDFs](01_marginal_transforms/01_kde_mixture_cdf.ipynb)
  - 1.C · [Monotone-spline CDFs](01_marginal_transforms/02_spline_cdf.ipynb)
  - 1.D · [The mixture CDF as a learnable bijector](01_marginal_transforms/03_learnable_mixture_cdf.ipynb)
  - 1.E · [Inversion strategies](01_marginal_transforms/04_inversion_strategies.ipynb)
- **[Part 2 · Rotations](02_rotations/rotations.md)**
  - 2.A · [The rotation zoo (PCA, random and ICA)](02_rotations/00_rotation_zoo.ipynb)
  - 2.B · [Householder products and trainable orthogonals](02_rotations/01_householder_orthogonal.ipynb)
  - 2.C · [Fixed rotations and PCA warm starts](02_rotations/02_fixed_pca_warmstart.ipynb)
  - 2.D · [The invertible 1×1 convolution (LU parameterisation)](02_rotations/03_conv1x1_actnorm.ipynb)
  - 2.E · [ActNorm and the per-channel affine](02_rotations/03_conv1x1_actnorm.ipynb)
- **[Part 3 · Iterative Gaussianization (RBIG)](03_iterative_rbig/iterative_rbig.md)**
  - 3.A · [The canonical RBIG loop](03_iterative_rbig/00_rbig_loop.ipynb)
  - 3.B · [Convergence and stopping criteria](03_iterative_rbig/01_convergence_stopping.ipynb)
  - 3.C · [Rotation-choice studies](03_iterative_rbig/02_rotation_choices.ipynb)
  - 3.D · [RBIG as a warm start for parametric flows](04_parametric_flows/01_rbig_as_warm_start.ipynb), and the [warm-start example](03_rbig_warmstart.ipynb) for the start itself and for a coupling flow, which [Part 5](05_coupling/05_coupling_warm_start.ipynb) trains
  - 3.E · [Boundary issues and support extension](03_iterative_rbig/03_boundary_support.ipynb)
- **[Part 4 · Parametric Gaussianization flows](04_parametric_flows/parametric_flows.md)**
  - 4.A · [NLL training of stacked blocks](04_parametric_flows/00_nll_training.ipynb)
  - 4.B · [Diagonal against coupling marginal flows](05_coupling/04_diagonal_vs_coupling.ipynb), in Part 5
  - 4.C · Factory walkthroughs: [`gaussianization_flow`](04_parametric_flows/00_nll_training.ipynb), and [`coupling_gaussianization_flow`](05_coupling/04_diagonal_vs_coupling.ipynb) in Part 5
  - 4.D · [Layer-wise inspection](04_parametric_flows/02_layerwise_inspection.ipynb)
- **[Part 5 · Coupling-based Gaussianization](05_coupling/coupling_flows.md)**
  - 5.A · [The coupling pattern](05_coupling/00_coupling_pattern.ipynb)
  - 5.B · [The transformer menu for couplings](05_coupling/01_bijector_menu.ipynb)
  - 5.C · [Conditioner architectures](05_coupling/02_conditioner_architectures.ipynb)
  - 5.D · [Mask design](05_coupling/03_mask_design.ipynb)
  - 5.E · [RBIG warm start for coupling flows](05_coupling/05_coupling_warm_start.ipynb)
  - 5.F · [Coupling and diagonal equivalence](05_coupling/06_coupling_diagonal_equivalence.ipynb)
  - 5.G · [Depth, gradients and residual maps](05_coupling/07_depth_residual_stability.ipynb)
- **[Part 6 · Continuous-time Gaussianization](06_continuous_time/continuous_time.md)** (a bridge)
  - 6.A · [FFJORD](06_continuous_time/00_ffjord_two_moons.ipynb)
  - 6.B · [The Hutchinson trace estimator](06_continuous_time/01_hutchinson_trace.ipynb)
  - 6.C · [Matrix-exponential and linear neural flows](06_continuous_time/02_matrix_exponential_flow.ipynb)
  - 6.D · [Latent ODEs](06_continuous_time/03_latent_ode_gaussianization.ipynb)
- **[Part 7 · Conditional Gaussianization](07_conditional/conditional.md)**
  - 7.A · [A conditioner zoo for marginals and couplings](07_conditional/00_three_ways_to_condition.ipynb)
  - 7.B · [Conditional density estimation](07_conditional/01_conditional_density.ipynb)
  - 7.C · [The three-pattern conditional flow](07_conditional/00_three_ways_to_condition.ipynb)
  - 7.D · [Conditioning for inverse problems](07_conditional/02_amortised_posterior.ipynb)
- **[Part 8 · SurVAE: surjections and stochastic transforms](08_survae/survae.md)**
  - 8.A · [The bijection, surjection and stochastic taxonomy](08_survae/00_survae_taxonomy.ipynb)
  - 8.B · [Slicing and augmentation surjections](08_survae/01_slicing_and_augmentation.ipynb)
  - 8.C · [Stochastic transforms and the ELBO](08_survae/02_stochastic_transforms.ipynb)
- **Part 9 · Relaxed bijectivity and non-invertible flows**
  - 9.A · Injective and lossy Gaussianization
  - 9.B · Augmented and lifted flows
  - 9.C · Continuously indexed flows
  - 9.D · Stochastic normalizing flows
  - 9.E · Diffusion as continuous stochastic Gaussianization
  - 9.F · Residual and implicit flows
  - 9.G · One-shot and Trumpet-style Gaussianizers
  - 9.H · When non-invertibility helps
- **Part 10 · Non-Euclidean Gaussianization**
  - 10.A · The circle and the torus
  - 10.B · The sphere
  - 10.C · Lie groups and Riemannian manifolds
- **Part 11 · Time-series Gaussianization**
  - 11.A · Per-timestep marginal Gaussianization
  - 11.B · Autoregressive flows for sequences
  - 11.C · Conditioning on past context
  - 11.D · AR(p) in a Gaussianized state
  - 11.E · Latent ODEs for irregular series
  - 11.F · Long-range and hierarchical temporal couplings
  - 11.G · Multiscale temporal flows
  - 11.H · Anomaly and changepoint detection
- **Part 12 · Spatial and image Gaussianization**
  - 12.A · Multiscale squeeze and unsqueeze
  - 12.B · The invertible 1×1 convolution and the Haar wavelet
  - 12.C · Patch-based image flows
  - 12.D · Equivariant flows (rotation and translation)
  - 12.E · Spatial random-field Gaussianization (a GRF prior)
  - 12.F · Image-rotation diagnostics
  - 12.G · Glow end to end
- **Part 13 · Spatiotemporal fields and videos**
  - 13.A · Separable space-time coupling
  - 13.B · Frame-conditioned video flows
  - 13.C · Spatiotemporal RBIG (latitude, longitude and time)
  - 13.D · Latent ODEs for field dynamics
  - 13.E · Equivariant spatiotemporal flows
  - 13.F · Scaling up to climate fields
  - 13.G · Multiscale spatiotemporal flows
- **Part 14 · Information-theoretic estimation**
  - 14.A · Entropy and negentropy from the Gaussianized residual
  - 14.B · Mutual information and total correlation
  - 14.C · KL divergence between empirical distributions
  - 14.D · Dependence measures
  - 14.E · Information-theoretic pipelines on real data
  - 14.F · Bias, variance and sample complexity
- **Part 15 · Fair learning with frozen Gaussianization flows**
  - 15.A · A frozen flow as a differentiable independence loss
  - 15.B · G-XCOV against G-HSIC and CKA
  - 15.C · The pretrain and freeze workflow
  - 15.D · Synthetic fairness sweeps and Pareto curves
  - 15.E · The Adult census case study
  - 15.F · A drop-in for `FairModelWrapper`
  - 15.G · Open research directions
- **Part 16 · Plug-and-play priors with Gaussianization**
  - 16.A · A plug-and-play recap (the denoiser as a prior)
  - 16.B · A closed-form prox in the Gaussianized latent space
  - 16.C · HQS and ADMM with Gaussianization
  - 16.D · Patch-based plug-and-play for images
  - 16.E · Linear inverse problems (deblurring, super-resolution, inpainting, compressed sensing)
  - 16.F · Comparison with score and diffusion priors
- **Part 17 · Filtering and data assimilation**
  - 17.A · The normalizing Kalman filter in closed form
  - 17.B · Gaussianizing the state, the observation or the quantity of interest
  - 17.C · The Gaussianized ensemble Kalman filter
  - 17.D · Non-Gaussian likelihoods in data assimilation
  - 17.E · Sequential Bayesian updates in latent space
  - 17.F · Comparison with the EKF, the UKF and the particle filter
- **Part 18 · Geoscience case studies**
  - 18.A · Quantile mapping and bias correction
  - 18.B · Climate-field anomaly detection
  - 18.C · Spatial extremes (GEV and Gumbel margins)
  - 18.D · Ocean SST and sea-level extremes
  - 18.E · Precipitation Gaussianization
  - 18.F · Wind and atmospheric tracers
  - 18.G · Satellite-image emulation
  - 18.H · Climate-data assimilation
- **Part 19 · Probabilistic-programming integration**
  - 19.A · Flow distributions in NumPyro
  - 19.B · Flows as priors in Bayesian hierarchical models
  - 19.C · Flows as guides in SVI
  - 19.D · pyrox integration patterns
- **Part 20 · Metrics, calibration and diagnostics**
  - 20.A · NLL and bits per dimension
  - 20.B · QQ, PIT and coverage for flows
  - 20.C · Sample quality (FID-style scores and MMD)
  - 20.D · Round-trip invertibility and numerical tolerance
  - 20.E · Cross-validation for information-theoretic estimators
