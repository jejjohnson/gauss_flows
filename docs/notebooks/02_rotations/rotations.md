---
title: Part 2 · Rotations
short_title: Part 2 · Rotations
---

A marginal map of [Part 1](../01_marginal_transforms/marginal_transforms.md) acts on one coordinate at a time, so a stack of them can fix every marginal but never the dependence between coordinates. Part 2 builds the other half of Gaussianization, the linear layer between marginal passes that mixes the coordinates: fitted rotations, learned orthogonal matrices, frozen rotations used as warm starts, and the structured linear layers of deep flows, each checked against [`rbig`](https://github.com/jejjohnson/rbig) and `gauss_flows`.

The thread through the part is what a linear layer costs the log-likelihood. A rotation costs nothing [](#eq-rot-logdet), whitening costs the log-determinant of its rescale [](#eq-rot-whiten-logdet), and a general linear layer costs the log-determinant of its matrix.

| # | Notebook | What you take away |
| --- | --- | --- |
| 00 | [The rotation zoo](00_rotation_zoo.ipynb) | a rotation is free [](#eq-rot-logdet) and whitening is not [](#eq-rot-whiten-logdet); PCA, random and ICA rotations and what each finds [](#eq-rot-tc-shift); marginal passes keep the total correlation [](#eq-rot-tc-invariant) and a rotation between them removes it [](#eq-rot-kl-invariant) |
