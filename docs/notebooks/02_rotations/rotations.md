---
title: Part 2 · Rotations
short_title: Part 2 · Rotations
---

A marginal map of [Part 1](../01_marginal_transforms/marginal_transforms.md) acts on one coordinate at a time, so a stack of them can fix every marginal but never the dependence between coordinates. Part 2 builds the other half of Gaussianization, the linear layer between marginal passes that mixes the coordinates: fitted rotations, learned orthogonal matrices, frozen rotations used as warm starts, and the structured linear layers of deep flows, each checked against [`rbig`](https://github.com/jejjohnson/rbig) and `gauss_flows`.

The thread through the part is what a linear layer costs the log-likelihood. A rotation costs nothing [](#eq-rot-logdet), whitening costs the log-determinant of its rescale [](#eq-rot-whiten-logdet), and a general linear layer costs the log-determinant of its matrix.

| # | Notebook | What you take away |
| --- | --- | --- |
| 00 | [The rotation zoo](00_rotation_zoo.ipynb) | a rotation is free [](#eq-rot-logdet) and whitening is not [](#eq-rot-whiten-logdet); PCA, random and ICA rotations and what each finds [](#eq-rot-tc-shift); marginal passes keep the total correlation [](#eq-rot-tc-invariant) and a rotation between them removes it [](#eq-rot-kl-invariant) |
| 01 | [Householder and trainable orthogonals](01_householder_orthogonal.ipynb) | a product of reflections [](#eq-house-product) is orthogonal for any parameters, with $\det \mat{Q} = (-1)^K$ [](#eq-house-det); the Cayley map [](#eq-cayley-map) gives rotations only; what each can reach [](#eq-orth-parity) |
| 02 | [Fixed rotations and warm starts](02_fixed_pca_warmstart.ipynb) | the PCA frame frozen as a `FixedRotation` [](#eq-fixed-decorrelate); why a free matrix booked as a rotation collapses [](#eq-fixed-true); a frame as Householder reflections [](#eq-warm-decompose); the PCA frame maximises the likelihood [](#eq-warm-hadamard) |
| 03 | [The 1×1 convolution and ActNorm](03_conv1x1_actnorm.ipynb) | a learned linear mixer stored as $\mat{A} = \mat{L} \mat{U}$ [](#eq-lu-factor) with a log-determinant read off $\mat{U}$ [](#eq-lu-logdet), the matrices it can reach, and ActNorm [](#eq-actnorm-map) with its data-dependent initialisation [](#eq-actnorm-init) |
