---
title: Part 1 · Marginal transforms
short_title: Part 1 · Marginal transforms
---

The atomic operation of Gaussianization is a one-dimensional map $T = \Phi^{-1} \circ F$ that sends one coordinate to a standard normal, for some monotone estimate $F$ of its CDF. Every method in the later parts stacks these maps between rotations, so this part builds them every way that matters: estimating $F$, computing the log-determinant a flow needs, inverting the map and training it, each time checked against [`rbig`](https://github.com/jejjohnson/rbig) and `gauss_flows`.

Every estimator notebook carries a log-determinant section, because the per-coordinate term [](#eq-ecdf-marginal-logdet) is what a flow sums in `log_prob`: the density of the estimated CDF is the log-determinant. This makes the change of variables of [Part 0](../00_foundations/foundations.md) concrete, and the forward and inverse trade-off of [](#eq-dir-root) shows up again as root finding for the smooth CDFs and a closed-form inverse for the splines.

| # | Notebook | What you take away |
| --- | --- | --- |
| 00 | [ECDF and histograms](00_ecdf_histograms.ipynb) | the probability integral transform [](#eq-ecdf-pit) Gaussianizes with ranks alone, the DKW bound [](#eq-ecdf-dkw) says how fast the empirical CDF converges, and its log-determinant is degenerate until a histogram [](#eq-ecdf-histogram) smooths it |
| 01 | [KDE and mixture CDFs](01_kde_mixture_cdf.ipynb) | smooth CDFs from a kernel estimate [](#eq-smooth-kde) or a Gaussian mixture [](#eq-smooth-mixture), with an analytic log-determinant, and how to choose the bandwidth and the number of components by BIC [](#eq-smooth-bic) |
| 02 | [Spline CDFs](02_spline_cdf.ipynb) | monotonicity is what a spline CDF must keep, and the rational-quadratic spline [](#eq-spline-rqs) keeps it with a closed-form inverse [](#eq-spline-inverse) and derivative [](#eq-spline-deriv) |
| 03 | [Learnable mixture CDF](03_learnable_mixture_cdf.ipynb) | the marginal as a trainable layer: an unconstrained parametrisation [](#eq-learn-param) trained end to end by maximum likelihood [](#eq-learn-nll) |
| 04 | [Inversion strategies](04_inversion_strategies.ipynb) | Newton [](#eq-inv-newton) against bisection, the safeguarded hybrid [](#eq-inv-safeguard), the gradient of an inverse through the implicit function theorem [](#eq-inv-dtheta) or one Newton step [](#eq-inv-onestep), and a whole batch with `vmap` |
