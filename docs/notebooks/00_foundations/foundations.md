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
