---
title: Part 5 · Coupling-based Gaussianization
short_title: Part 5 · Coupling
---

The flows of Part 4 Gaussianize each coordinate with a map of its own, and only their rotations mix the coordinates. A coupling layer lets the map of one coordinate depend on the others: it copies half of the coordinates and transforms the other half with a one-dimensional map whose parameters a neural network, the conditioner, computes from the copied half. Its Jacobian is triangular, so the log-determinant is a sum, and its inverse runs the network forwards, so the network can be as large as we like. This part builds the pattern piece by piece with the couplings of `gauss_flows`, then compares coupling flows with the diagonal flows of Part 4.

| # | Notebook | What you take away |
| --- | --- | --- |
| 00 | [The coupling pattern](00_coupling_pattern.ipynb) | split, condition, transform [](#eq-cpl-split); a fresh `gauss_flows` coupling is the identity on purpose; the Jacobian is triangular [](#eq-cpl-jacobian), so the log-determinant is a sum over the active half [](#eq-cpl-logdet); the inverse runs the conditioner forwards [](#eq-cpl-inverse), exact for an affine transformer and to the bisection's tolerance for a mixture CDF |
