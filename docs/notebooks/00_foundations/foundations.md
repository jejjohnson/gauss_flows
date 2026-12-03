---
title: Part 0 · Foundations
short_title: Part 0 · Foundations
---

The ideas every later method reuses. Before fitting any flow, these notebooks build the small set of tools a Gaussianization method is made of, first by hand in JAX and then confirmed against [`rbig`](https://github.com/jejjohnson/rbig) and `gauss_flows`: the change-of-variables formula and its log-determinant, how log-determinants compose, the trade-off between the forward and inverse directions, why $\mathcal{N}(\vect{0}, \mat{I})$ is the target, what a density destructor is, the numerics that keep one stable, and how to check that the result is Gaussian.

Each notebook follows the same pattern: derive the idea by hand, then show the same quantity coming out of the library, so the packages stop being black boxes.

| # | Notebook | What you take away |
| --- | --- | --- |
| 00 | [Change of variables](00_change_of_variables.ipynb) | the change-of-variables formula [](#eq-cov-nd), and why a bijector's `log_det` is its Jacobian term |
| 01 | [Composition](01_composition_logdet.ipynb) | log-determinants of stacked layers add, [](#eq-comp-logdet), and rotations cost nothing |
| 02 | [Forward vs inverse](02_forward_vs_inverse.ipynb) | the density direction is closed form and the sampling direction [](#eq-dir-sample) needs a root find [](#eq-dir-root), so a Gaussianization flow samples far slower than it scores |
| 03 | [Why a standard Gaussian](03_why_standard_gaussian.ipynb) | the Gaussian has maximum entropy, [](#eq-gauss-maxent), the standard one factorises so its total correlation is zero, [](#eq-gauss-factorise), and its score is $-\vect{z}$ |
| 04 | [Density destructors](04_density_destructors.ipynb) | a flow is an invertible map that sends the data to a standard Gaussian, [](#eq-destr-def), built by alternating a marginal Gaussianization with a rotation |
| 05 | [Numerical mechanics](05_numerical_mechanics.ipynb) | where round trips lose accuracy, the clamp [](#eq-num-clamp) and the log-space probit [](#eq-num-logprobit), float32 drift in deep log-determinant sums, and the round-trip test [](#eq-num-roundtrip) |
| 06 | [Gaussianity diagnostics](06_gaussianity_diagnostics.ipynb) | marginal checks miss dependence, [](#eq-diag-kl); an energy test against the standard normal, [](#eq-diag-energy), certifies the joint |
