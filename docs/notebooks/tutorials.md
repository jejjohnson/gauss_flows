---
title: Tutorials
subtitle: "Make it Gaussian: 80 notebooks in eight parts"
short_title: Tutorials
description: "The contents of the Gaussianization tutorials: 80 notebooks in 23 chapters and eight parts, with what each chapter is, its essence, its objectives, its key equations, and what exists today."
---

+++ {"part": "abstract"}

Real data are skewed, tangled and full of holes, and almost everything we can do exactly, we can do for a Gaussian.
These tutorials teach the way round that: find a map that makes the data Gaussian, then do the easy thing there.
They go from one variable and its histogram to images, missing values and simulators, in eight parts that each answer one question.
This page says, for each part and each chapter, what it is, its essence and what you can do by the end of it, then gives the key equations and one row per notebook.

+++

## Reading this page

A chapter is one subject and a notebook is one sitting with one idea.
Each chapter opens with an ELI5 (explain it like I'm five): the problem it solves, in everyday words and without symbols.
[Part I](#gz-part-1) is read first and in order, then [Part II](#gz-part-2) or [Part III](#gz-part-3), and after those two any part can be read on its own.

The marks say where a notebook stands:
- **exists**: an executed notebook in these docs covers it today, and its link is in the row;
- **port**: the material exists, as an example here or in the [rbig docs](https://jejjohnson.github.io/rbig/), and has to move into the series;
- **new**: it is still to be written, on the names in the row.

A ⚒ marks a notebook that needs code no library of ours has yet, listed [at the end](#gz-build-list).

Throughout, $\vect{x}$ is a data point with $D_x$ coordinates, $f$ is the map that makes it Gaussian, and $\vect{z} = f(\vect{x})$ is the result.
$\mat{J}_f$ is the Jacobian of $f$, $F$ is the cumulative distribution function (CDF) of one variable, and $\Phi$ is the CDF of a standard normal.
The [equation bank](../equations.md) lists every equation of the written notebooks with the notation they share.

**A sister series.**
The maps in this library are useful without any flow around them, for positive parameters, easier optimisation and learned priors.
[Change the variable, not the problem](maps_tutorials.md) is a separate series of 13 notebooks about that.

(gz-levels-roles)=
## Levels and roles

The whole series is one sentence: **find a map that makes the data Gaussian, answer the hard question there, and come back.**
Every chapter opens one word of that sentence, and every notebook opens one word of its chapter.
So each entry in the contents carries a level and a role, and a notebook also says what you call in it.

**The level is how deep you have opened the method.**
Level 1 runs all of it on one problem, which is what the applications of Part VIII do.
Level 2 opens one piece, and level 3 opens one piece of that.

**The role is the job a piece does for the entry above it**, named as a part of speech after GeoStack's [role ladder](https://github.com/jejjohnson/geostack/blob/main/plugins/geostack/skills/role-ladder/SKILL.md).

| Role | It answers | Chapters | Example |
| --- | --- | --- | --- |
| noun | what is it about? | [2](#gz-ch2), [3](#gz-ch3), [10](#gz-ch10), [11](#gz-ch11), [13](#gz-ch13) to [16](#gz-ch16) | a one-variable map, a rotation, wind directions on a circle |
| adjective | what is it like, and what does that allow? | [6](#gz-ch6) to [8](#gz-ch8), [12](#gz-ch12), [17](#gz-ch17) | triangular, conditional, continuous, full of holes |
| verb | what is done? | [1](#gz-ch1), [18](#gz-ch18), [19](#gz-ch19), [21](#gz-ch21) | change the variable, measure what is shared, flag what is unusual |
| adverb | how, and what could you swap? | [4](#gz-ch4), [5](#gz-ch5), [9](#gz-ch9), [20](#gz-ch20) | layer by layer, all at once, by adding noise |
| sentence | what does the whole thing do? | [22](#gz-ch22), [23](#gz-ch23) | bias correction of a climate model |

The roles follow the parts.
Part I collects the nouns, a one-variable map and a rotation, and every flow in the series is a stack of those two.
Parts II to IV change how you fit the stack (an adverb) or what kind of map it is (an adjective), but they answer the same question, so you can swap one for another.
Part VI changes the noun again: rain has a point mass at zero and wind direction lives on a circle, so the map must respect that.

**What you call is the main object you import, and its rung on the same ladder.**
The two can differ because a role looks up at the chapter above it, whereas a rung stays with the object wherever it is used.
[2.5](#gz-ch2) is a verb and so is what you call, `monotone_inverse`, whereas [5.2](#gz-ch5) is an adverb (from a warm start) but what you call is `fit_rbig`, an algorithm.
A name with a dot belongs to flowjax.

| Rung | What it is | Same word as |
| --- | --- | --- |
| structure | what the calls act on, such as a bijection or a layer | noun |
| primitive | one call on it | verb |
| strategy | settings that say how to compute | adverb |
| model | an object that holds meaning and state | noun phrase |
| algorithm | a method over models, as one function | sentence |
| setup | builds a structure or a model's state once, beside the ladder | none |

A dash means that the notebook needs new code (⚒), builds the idea by hand, or uses rbig, pyrox, xtremax or diagnostix.
Where a row names several objects, the column gives the one that carries the notebook's idea.

(gz-contents-tree)=
## The contents

The columns on the left are the level, the status, the role and the rung of what you call: ✓ a notebook covers it today, ◐ part of it exists, ○ it is still to be written.

```text
L1    sentence                Make it Gaussian (80)
                              ├── I · One idea: change the variable (15): how do you make one thing Gaussian?
L2    verb                    │   ├── 1  Change of variables
L3  ✓ verb         structure  │   │   ├── 1.1  Stretch the line, keep the probability
L3  ✓ adjective    primitive  │   │   ├── 1.2  Which way is cheap? Density against samples
L3  ✓ noun         algorithm  │   │   ├── 1.3  Why a Gaussian at the end? Destroying a density
L3  ✓ verb                    │   │   └── 1.4  Is it Gaussian yet?
L2    noun                    │   ├── 2  One variable: the CDF
L3  ✓ noun         structure  │   │   ├── 2.1  Ranks to normal scores: ECDF and histograms
L3  ✓ noun         structure  │   │   ├── 2.2  Smooth it: KDE and mixtures
L3  ✓ noun         structure  │   │   ├── 2.3  Bend it: monotone splines
L3  ✓ adjective    structure  │   │   ├── 2.4  Learn it: a trainable mixture CDF
L3  ✓ verb         primitive  │   │   ├── 2.5  Going back: inverting a CDF
L3  ✓ adjective    structure  │   │   └── 2.6  Edges, tails, counts and floating point
L2    noun                    │   └── 3  Many variables: the mixing
L3  ○ noun phrase  model      │       ├── 3.1  One pass only: the Gaussian copula, and what it misses
L3  ✓ noun                    │       ├── 3.2  The rotation zoo: PCA, ICA, random
L3  ✓ adjective    structure  │       ├── 3.3  Rotations you can train, and where to start them
L3  ✓ noun         structure  │       ├── 3.4  Almost rotations: 1×1 convolution, LU, ActNorm
L3  ○ noun         structure  │       └── 3.5  No rotation: radial Gaussianization and divisive normalisation
                              ├── II · Fit it layer by layer: RBIG (4): how far can you get without training?
L2    adverb                  │   └── 4  The loop
L3  ✓ verb         algorithm  │       ├── 4.1  Marginal, rotate, repeat
L3  ✓ verb         algorithm  │       ├── 4.2  When to stop
L3  ✓ noun         algorithm  │       ├── 4.3  Which rotation?
L3  ◐ adverb                  │       └── 4.4  Look for the worst direction: sliced Gaussianization
                              ├── III · Train it end to end (12): what does training buy?
L2    adverb                  │   ├── 5  Parametric flows
L3  ✓ verb         primitive  │   │   ├── 5.1  Maximum likelihood for a stack of layers
L3  ✓ adverb       algorithm  │   │   ├── 5.2  RBIG as the warm start
L3  ✓ verb         primitive  │   │   └── 5.3  Open it up: what each layer did
L2    adjective               │   ├── 6  Let one variable steer another
L3  ○ adjective    setup      │   │   ├── 6.1  One at a time: triangular maps and autoregressive flows
L3  ✓ adjective    structure  │   │   ├── 6.2  Half at a time: coupling
L3  ✓ noun         structure  │   │   ├── 6.3  The transformer menu: affine, spline, mixture, sigmoid
L3  ✓ noun         structure  │   │   ├── 6.4  Conditioners and masks
L3  ✓ adjective    setup      │   │   ├── 6.5  Diagonal or coupling? When they are the same flow
L3  ✓ adjective    setup      │   │   └── 6.6  Depth, gradients and residual maps
L2    adjective               │   └── 7  Conditional flows
L3  ✓ adverb       structure  │       ├── 7.1  Three ways to condition
L3  ✓ adjective    structure  │       ├── 7.2  Conditional densities
L3  ✓ noun phrase  structure  │       └── 7.3  One flow for every observation: amortised posteriors
                              ├── IV · Make it continuous (7): what if there were infinitely many layers?
L2    adjective               │   ├── 8  Follow an ODE
L3  ✓ adjective    structure  │   │   ├── 8.1  Infinitely many layers: FFJORD
L3  ✓ adverb       structure  │   │   ├── 8.2  Guess the trace: Hutchinson's estimator
L3  ✓ adjective    structure  │   │   ├── 8.3  The linear case: the matrix exponential
L3  ○ adverb       structure  │   │   ├── 8.4  Skip the solver: neural flows
L3  ✓ noun phrase  structure  │   │   └── 8.5  Latent ODEs
L2    adverb                  │   └── 9  Add noise until it is Gaussian
L3  ○ adverb       structure  │       ├── 9.1  Diffusion, and the flow hidden inside it
L3  ○ adverb       structure  │       └── 9.2  Flow matching: learn the path without simulating it
                              ├── V · Drop the invertibility (12): what if the map can't be undone?
L2    noun                    │   ├── 10 Fewer dimensions
L3  ✓ noun         model      │   │   ├── 10.1 One rule for every layer: the SurVAE family
L3  ✓ noun         structure  │   │   ├── 10.2 Drop coordinates, keep an exact density: slicing
L3  ○ noun                    │   │   ├── 10.3 Data on a thin surface: the rectangular change of variables
L3  ○ noun                    │   │   ├── 10.4 Injective flows: learn the surface and the density
L3  ◐ adjective               │   │   └── 10.5 Lossy RBIG: drop what is already Gaussian
L2    noun                    │   ├── 11 More dimensions
L3  ✓ noun         structure  │   │   ├── 11.1 Give a coordinate a partner: augment and dequantise
L3  ✓ noun         structure  │   │   ├── 11.2 Random both ways: the VAE as a layer
L3  ○ noun                    │   │   └── 11.3 Many maps at once: indexed and stochastic flows
L2    adjective               │   └── 12 Learn the inverse
L3  ○ adjective               │       ├── 12.1 Invertible, but with no formula: residual flows
L3  ○ adjective               │       ├── 12.2 Any network: free-form flows
L3  ○ verb                    │       ├── 12.3 Can you trust it? Round trips and true likelihoods
L3  ○ adjective               │       └── 12.4 A narrow middle: free-form flows with fewer dimensions
                              ├── VI · Data as they come (13): what if it isn't a clean table?
L2    noun                    │   ├── 13 Circles and spheres
L3  ◐ noun         structure  │   │   ├── 13.1 Angles: the circle and the torus
L3  ◐ noun         structure  │   │   ├── 13.2 The globe: flows on the sphere
L3  ○ adjective               │   │   └── 13.3 Any surface you can project onto: free-form again
L2    noun                    │   ├── 14 Time series
L3  ○ noun         algorithm  │   │   ├── 14.1 What must be Gaussian? Each value, or the whole window
L3  ○ verb         model      │   │   └── 14.2 Forecast in the Gaussian space
L2    noun                    │   ├── 15 Events in time
L3  ○ noun                    │   │   ├── 15.1 Make it Poisson: the time to the next event
L3  ○ noun                    │   │   └── 15.2 Between events: a state that flows and jumps, and where the next one lands
L2    noun                    │   ├── 16 Images and fields
L3  ◐ noun         structure  │   │   ├── 16.1 Rotations for images: DCT, wavelets, channels
L3  ○ noun         algorithm  │   │   ├── 16.2 Patches: a prior from a handful of images
L3  ○ adjective    structure  │   │   ├── 16.3 Coarse to fine: a multiscale flow
L3  ○ noun                    │   │   └── 16.4 Space-time cubes
L2    adjective               │   └── 17 Data with holes
L3  ○ adjective    setup      │       ├── 17.1 Learn from incomplete rows
L3  ○ verb         setup      │       └── 17.2 Fill the holes, many ways
                              ├── VII · Now use it (13): what can you do once it is Gaussian?
L2    verb                    │   ├── 18 Measure information
L3  ◐ verb         primitive  │   │   ├── 18.1 Entropy and total correlation: add up what each layer removed
L3  ◐ verb                    │   │   ├── 18.2 Mutual information, where correlation sees nothing
L3  ◐ verb         primitive  │   │   ├── 18.3 How different are two datasets? KL and JSD
L3  ○ verb                    │   │   ├── 18.4 More than two: conditional information, synergy, redundancy
L3  ○ verb                    │   │   ├── 18.5 How wrong is the estimate? Bias, variance, sample size
L3  ◐ verb                    │   │   └── 18.6 Dependence as a loss: a frozen flow as the penalty
L2    verb                    │   ├── 19 Use the density
L3  ◐ verb                    │   │   ├── 19.1 Anomaly detection
L3  ○ verb         algorithm  │   │   ├── 19.2 When likelihood lies: out-of-distribution and typicality
L3  ◐ verb                    │   │   └── 19.3 Everyday jobs with a fitted RBIG: classify, cluster, select, reduce
L2    adverb                  │   ├── 20 Work in the Gaussian space
L3  ○ adverb       setup      │   │   ├── 20.1 A Kalman filter for non-Gaussian data
L3  ○ noun                    │   │   └── 20.2 A flow as the prior of a Bayesian model
L2    verb                    │   └── 21 Simulation-based inference
L3  ○ verb         structure  │       ├── 21.1 From a simulator to a posterior: learn the posterior or the likelihood
L3  ○ verb                    │       └── 21.2 Can you trust it? Calibration, and a simulator that is wrong
                              └── VIII · Put it to work (4)
L1    sentence                    ├── 22 Earth
L1  ○ sentence     algorithm      │   ├── 22.1 Bias correction: from quantile mapping to a joint map
L1  ○ sentence                    │   ├── 22.2 Information in Earth data cubes
L1  ○ sentence     setup          │   └── 22.3 Rain: zeros, skew and extremes
L1    sentence                    └── 23 Society
L1  ◐ sentence                        └── 23.1 Fair predictions on census data
```

(gz-course)=
## The series

**What it is.**
Courses on normalizing flows usually start from a neural network and end with pictures of faces.
This series starts from a histogram.
It makes one variable Gaussian by hand, then several, then shows that a deep flow is the same two steps repeated and trained.
The middle parts relax the rules one at a time: countless layers, maps that lose or gain dimensions, maps with no formula for their inverse.
The last parts use the result on data that are round, ordered in time, scattered as events, spread over a map, or partly missing.

**The essence.** Find a map that makes the data Gaussian, then do the easy thing there.

**Objectives.** By the end of the series you can:
- turn any one-dimensional dataset into a Gaussian one, and say what happens at its edges;
- fit a many-dimensional map layer by layer, or all at once, and choose between the two;
- say whether a model gives you an exact density, an exact inverse, both or neither;
- use the map to sample, to measure information, to find anomalies and to fill holes;
- check that the answer is honest, and say where it isn't.

**One table for the whole family.**
The models differ in what they give up, and that decides what you can use them for.

| Family | Exact density | Exact inverse | Dimensions | Chapters |
| --- | --- | --- | --- | --- |
| RBIG, parametric, coupling and neural flows | yes | yes | kept | 4, 5, 6, 8.4 |
| Continuous flows | up to the solver, or a random trace | up to the solver | kept | 8.1, 8.2 |
| Slicing | yes | a random draw | dropped | 10.2 |
| Injective flows | yes, on the learned surface only | on the surface only | dropped | 10.3, 10.4 |
| Augmentation, VAE layers, indexed flows | a lower bound | a random draw | added | 11 |
| Residual flows | by a series | by iteration | kept | 12.1 |
| Free-form flows | only with the full Jacobian | learned | kept or dropped | 12.2 to 12.4 |

(gz-part-1)=
## Part I · One idea: change the variable

*How do you make one thing Gaussian?*

**What it is.**
The part starts with the rule for stretching a probability distribution, and asks why a Gaussian is a good place to end up.
It then takes one variable and shows four ways to write the map, from sorting the data to training a mixture.
The last chapter takes many variables, where mapping each one alone isn't enough, and mixes them.

**The essence.** Straighten each axis, turn the axes, and you have everything a flow is made of.

**Objectives.** By the end of the part you can:
- write the density of transformed data, and check it on a computer;
- Gaussianize one variable, and choose how;
- explain why straightening each variable alone leaves the links between them.

(gz-ch1)=
### 1 · Change of variables

**Level 2 · verb.** Change the variable, and keep the probability.

**ELI5.**
You draw a hundred dots on a rubber band and stretch it.
The dots are still there, but they sit further apart where you pulled hardest.
If you know how hard you pulled at each point, you can work out how crowded the dots were before.
Pull cleverly, and you can make any pattern of dots look like one pattern that you know well.

**What it is.**
The chapter builds the one formula that the rest of the series stands on.
The first notebook derives it on a line, extends it to many dimensions and shows that layers simply add up.
The second asks which direction a map is cheap to run in, because scoring data and drawing samples use opposite ones.
The third explains why the target is a Gaussian, and the last collects the tests that tell you whether you got there.

**The essence.** A density is how crowded the points are, and a map changes it by how much it stretches.

**Objectives.** By the end of the chapter you can:
- compute the density of transformed data, always in logs;
- predict which of scoring and sampling will be slow for a given map;
- say what is special about a Gaussian, and test for it.

**Key equations**
- Change of variables: $\log p_x(\vect{x}) = \log p_z(f(\vect{x})) + \log \lvert \det \mat{J}_f(\vect{x}) \rvert$
- Layers add: for $f = f_K \circ \dots \circ f_1$ and $\vect{x}_k = f_k(\vect{x}_{k-1})$, $\log \lvert \det \mat{J}_f(\vect{x}) \rvert = \sum_{k=1}^{K} \log \lvert \det \mat{J}_{f_k}(\vect{x}_{k-1}) \rvert$
- Negentropy: $\mathrm{Neg}[p] = \mathbb{H}[\mathcal{N}(\gvect{\mu}_x, \gmat{\Sigma}_x)] - \mathbb{H}[p] \ge 0$, which is zero only for a Gaussian
- Distance to the target: $\mathrm{KL}[p_z \Vert \mathcal{N}(\vect{0}, \mat{I})] = \mathrm{TC}[p_z] + \sum_{d=1}^{D_x} \mathrm{KL}[p_{z_d} \Vert \mathcal{N}(0, 1)]$, so there are links to remove and margins to fix, and nothing else

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 1.1 | Stretch the line, keep the probability | verb | `MixtureGaussianCDF` (structure) | the formula on a line and in many dimensions, logs, why log-determinants add | exists, [change of variables](00_foundations/00_change_of_variables.ipynb), [composition](00_foundations/01_composition_logdet.ipynb) |
| 1.2 | Which way is cheap? Density against samples | adjective | `monotone_inverse` (primitive) | an easy direction and a hard one, the round trip, which one training needs | exists, [forward and inverse](00_foundations/02_forward_vs_inverse.ipynb) |
| 1.3 | Why a Gaussian at the end? Destroying a density | noun | `fit_rbig` (algorithm) | maximum entropy, independent coordinates, removing structure step by step | exists, [why a standard Gaussian](00_foundations/03_why_standard_gaussian.ipynb), [density destructors](00_foundations/04_density_destructors.ipynb) |
| 1.4 | Is it Gaussian yet? | verb | — | QQ-plots, skewness and kurtosis, negentropy, the energy distance | exists, [diagnostics](00_foundations/06_gaussianity_diagnostics.ipynb) |

(gz-ch2)=
### 2 · One variable: the CDF

**Level 2 · noun.** The one-variable map, which straightens each axis.

**ELI5.**
Line up a class of children from shortest to tallest.
Forget their heights and keep only their place in the line.
Now ask: in a perfectly ordinary class, how tall would the child in that place be?
Write that number down instead, and any class, however odd, turns into an ordinary one.
You can undo it too, as long as you kept the list.

**What it is.**
For one variable the map is known exactly: it goes through the cumulative distribution function.
What remains is to estimate that function from data, and each notebook does it in one way: by ranks, with smooth bumps, with a spline, and with a mixture that can be trained.
The last two notebooks deal with the way back and with everything that goes wrong at the edges of the data.

**The essence.** In one dimension, the answer is a lookup by rank.

**Objectives.** By the end of the chapter you can:
- Gaussianize a variable with ranks, kernels, splines or mixtures, and say what each assumes;
- invert a map that has no formula, and take its gradient;
- handle values outside the data, repeated values and counts.

**Key equations**
- The map: $z = \Phi^{-1}(F(x))$, with log-derivative $\log p_x(x) - \log \mathcal{N}(z; 0, 1)$
- By ranks: $\hat{F}_N(x) = \frac{1}{N} \sum_{n=1}^{N} \mathbf{1}\{x_n \le x\}$, off by at most $\sqrt{\frac{\log(2 / a)}{2 N}}$ everywhere with probability $1 - a$
- By a mixture: $F(x) = \sum_{m=1}^{M} w_m \Phi\left(\frac{x - \mu_m}{\sigma_m}\right)$, smooth and trainable
- The gradient of a numerical inverse: $\frac{\mathrm{d} x}{\mathrm{d} z} = \frac{1}{f'(x)}$, whatever the root-finder did

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 2.1 | Ranks to normal scores: ECDF and histograms | noun | `HistogramCDF` (structure) | rank, uniform, normal; how fast the estimate improves; the edges | exists, [ECDF and histograms](01_marginal_transforms/00_ecdf_histograms.ipynb) |
| 2.2 | Smooth it: KDE and mixtures | noun | `MixtureGaussianCDF` (structure) | bandwidth, number of components, held-out scores | exists, [KDE and mixture CDFs](01_marginal_transforms/01_kde_mixture_cdf.ipynb) |
| 2.3 | Bend it: monotone splines | noun | `RQSplineMarginal` (structure) | never going down, knots and slopes, a formula for the inverse | exists, [spline CDFs](01_marginal_transforms/02_spline_cdf.ipynb) |
| 2.4 | Learn it: a trainable mixture CDF | adjective | `MixtureGaussianCDF` (structure) | maximum likelihood, parameters without constraints | exists, [learnable mixture CDF](01_marginal_transforms/03_learnable_mixture_cdf.ipynb) |
| 2.5 | Going back: inverting a CDF | verb | `monotone_inverse` (primitive) | bisection, Newton, a safe mix of both, gradients of the answer | exists, [inversion strategies](01_marginal_transforms/04_inversion_strategies.ipynb) |
| 2.6 | Edges, tails, counts and floating point | adjective | `MixtureLogisticCDF` (structure) | values beyond the data, saturated CDFs, ties and integers, what the round trip loses | exists, [numerical mechanics](00_foundations/05_numerical_mechanics.ipynb), [boundaries and support](03_iterative_rbig/03_boundary_support.ipynb) |

(gz-ch3)=
### 3 · Many variables: the mixing

**Level 2 · noun.** The mixing, which turns the axes.

**ELI5.**
Two shadows of a banana, one on the wall and one on the floor, can both look like plain blobs.
You could smooth each shadow and the banana would still be a banana.
But turn it a little, and one of the shadows shows the bend.
So you turn it until you see something odd, smooth that, and turn it again.

**What it is.**
Straightening each variable alone leaves the links between them, and this chapter is about the step that brings those links into view.
It starts with the case where one pass is enough, the Gaussian copula, and shows what it misses.
Then it goes through rotations, fixed and trainable, and the near-rotations that image models use.
The last notebook leaves rotations out and works on the distance from the centre instead.

**The essence.** A rotation costs nothing in the density, and it moves hidden structure onto the axes, where one-variable maps can remove it.

**Objectives.** By the end of the chapter you can:
- fit a Gaussian copula, and show a dataset that it can't describe;
- choose a rotation and say what it costs;
- keep a matrix orthogonal while you train it;
- recognise data for which a radial map does the job in one step.

**Key equations**
- A rotation is free: $\log \lvert \det \mat{Q} \rvert = 0$ when $\mat{Q}^\top \mat{Q} = \mat{I}$
- The Gaussian copula, with normal scores $\vect{z}$ and their correlation matrix $\mat{R}$: $\log p_x(\vect{x}) = \log \mathcal{N}(\vect{z}; \vect{0}, \mat{R}) + \sum_{d=1}^{D_x} \log \frac{p_{x_d}(x_d)}{\mathcal{N}(z_d; 0, 1)}$
- One reflection: $\mat{H}(\vect{u}) = \mat{I} - 2 \vect{u} \vect{u}^\top / {\Vert \vect{u} \Vert}^2$, and any orthogonal matrix is a product of at most $D_x$ of them; each one flips the sign of the determinant, so a fixed number reaches only the rotations or only the reflections
- Radial: for a density that depends only on $r = \Vert \vect{x} \Vert$, $\vect{z} = \frac{1}{r} F_{\chi}^{-1}(F_r(r)) \vect{x}$, with $F_{\chi}$ the CDF of the length of a standard normal vector

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 3.1 | One pass only: the Gaussian copula, and what it misses | noun phrase | `StructuredGaussian` (model) | normal scores and one correlation matrix, links without correlation, joint extremes | new, on `HistogramCDF`, `StructuredGaussian` |
| 3.2 | The rotation zoo: PCA, ICA, random | noun | — | what each looks for, why margins alone stall | exists, [the rotation zoo](02_rotations/00_rotation_zoo.ipynb) |
| 3.3 | Rotations you can train, and where to start them | adjective | `HouseholderRotation` (structure) | Householder reflections, the Cayley map, frozen frames and warm starts | exists, [trainable orthogonals](02_rotations/01_householder_orthogonal.ipynb), [warm starts](02_rotations/02_fixed_pca_warmstart.ipynb) |
| 3.4 | Almost rotations: 1×1 convolution, LU, ActNorm | noun | `Invertible1x1Conv` (structure) | mixing channels, a cheap determinant, scales learned from the first batch | exists, [1×1 convolution and ActNorm](02_rotations/03_conv1x1_actnorm.ipynb) |
| 3.5 | No rotation: radial Gaussianization and divisive normalisation | noun | `GeneralizedDivisiveNormalization1D` (structure) | distance from the centre, each value divided by its neighbourhood, images against tangled data | new, on `GeneralizedDivisiveNormalization1D` |

(gz-part-2)=
## Part II · Fit it layer by layer: RBIG

*How far can you get without training?*

**What it is.**
This part puts the two steps of Part I in a loop.
Each layer is fitted to the output of the one before, in closed form, with no gradients and no learning rate.
It needs no optimiser, and it gives the trained flows of the next part a place to start.

**The essence.** Fix what you can see, turn, and look again.

**Objectives.** By the end of the part you can:
- fit, invert and sample from an iterative Gaussianization;
- stop it before it starts to fit noise;
- choose between random, principal and worst-case directions.

(gz-ch4)=
### 4 · The loop

**Level 2 · adverb.** Layer by layer, with nothing trained.

**ELI5.**
You are ironing a crumpled shirt.
You press the part in front of you flat, turn the shirt, and press again.
Pressing one side brings back small creases on the other, but each round there are fewer.
After a while you are only pushing the cloth about, and that is when you should stop.

**What it is.**
The first notebook builds the loop and runs it both ways, to score data and to make new samples.
The second measures how much structure each layer removes, and turns that into a rule for stopping.
The third compares rotations on data that suit different ones.
The last searches for the direction in which the data look least Gaussian, and spends each layer there.

**The essence.** Every layer removes a measurable amount of dependence, and when the amount is noise, you are done.

**Objectives.** By the end of the chapter you can:
- write the loop in a dozen lines, and match the library;
- read the amount of dependence removed per layer;
- say when searching for a direction beats drawing one at random.

**Key equations**
- One layer: $\vect{x}_{k} = \mat{Q}_k g_k(\vect{x}_{k-1})$ with $g_k(\vect{x})_d = \Phi^{-1}(F_{k,d}(x_d))$
- What a layer removes, when its input has standard normal margins: $\Delta \mathrm{TC}_k = \sum_{d=1}^{D_x} \left( \frac{1}{2} \log 2 \pi e - \mathbb{H}[x_{k,d}] \right) \ge 0$, measured after the rotation
- The worst direction: $\vect{u}_\star = \mathrm{argmax}_{\Vert \vect{u} \Vert = 1} \mathrm{W}_2(\vect{u}^\top \vect{x}, \mathcal{N}(0, 1))$, with $\mathrm{W}_2$ the distance between sorted values

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 4.1 | Marginal, rotate, repeat | verb | `fit_rbig` (algorithm) | one layer, the stack, running it backwards, the density | exists, [the RBIG loop](03_iterative_rbig/00_rbig_loop.ipynb) |
| 4.2 | When to stop | verb | `fit_rbig` (algorithm) | dependence removed per layer, the noise floor, a stopping rule | exists, [convergence and stopping](03_iterative_rbig/01_convergence_stopping.ipynb) |
| 4.3 | Which rotation? | noun | `fit_rbig` (algorithm) | PCA, ICA and random on three datasets, time against layers | exists, [rotation choices](03_iterative_rbig/02_rotation_choices.ipynb) |
| 4.4 | Look for the worst direction: sliced Gaussianization | adverb | — | a search over directions, high dimensions with few samples, sample quality | port, rbig [core demo](https://jejjohnson.github.io/rbig/sliced-gaussianization/), [convergence](https://jejjohnson.github.io/rbig/sig-vs-rbig-convergence/), [density](https://jejjohnson.github.io/rbig/gis-density-estimation/), [samples](https://jejjohnson.github.io/rbig/sig-sampling-quality/) |

**Note on 4.4.** The method follows [Sliced Iterative Normalizing Flows](https://arxiv.org/abs/2007.00674).
[gauss_flows#130](https://github.com/jejjohnson/gauss_flows/issues/130) would add the same search to this library; the port runs on rbig.

(gz-part-3)=
## Part III · Train it end to end

*What does training buy?*

**What it is.**
RBIG fits each layer once and never looks back.
This part keeps the same layers and trains them together, so that an early layer can help a later one.
It then lets one variable decide how another is mapped, which is what makes flows powerful, and ends with maps that change with a context.

**The essence.** The same two steps, with all the knobs turned at once.

**Objectives.** By the end of the part you can:
- train a flow by maximum likelihood and know when to stop;
- choose a coupling, a transformer and a conditioner;
- condition a flow on a label, a covariate or an observation.

(gz-ch5)=
### 5 · Parametric flows

**Level 2 · adverb.** All layers at once, by maximum likelihood.

**ELI5.**
Ten people pass a message down a line, each cleaning it up a little.
If each does their best alone, the first may wipe out a word that the fifth needed.
So you let them hear the final message and try again together, many times.
It helps a lot if they start from the version where each did their best.

**What it is.**
The first notebook trains a stack of layers on its likelihood and compares it with RBIG.
The second starts the training from an RBIG fit, and checks fairly whether that helps.
The third takes a trained flow apart, layer by layer, on data it has not seen.

**The essence.** Training lets layers cooperate, and a greedy fit is a good place to start.

**Objectives.** By the end of the chapter you can:
- write the training loss and say what each term rewards;
- use a warm start, and compare it under the same budget;
- find the layer that overfits.

**Key equations**
- The loss: $\mathcal{L}(\theta) = -\frac{1}{N} \sum_{n=1}^{N} \left[ \log \mathcal{N}(f_\theta(\vect{x}_n); \vect{0}, \mat{I}) + \log \lvert \det \mat{J}_{f_\theta}(\vect{x}_n) \rvert \right]$
- What it minimises: $\mathbb{E}_{p}[\mathcal{L}(\theta)] = \mathbb{H}[p] + \mathrm{KL}[p \Vert p_\theta]$, so the entropy of the data is the floor

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 5.1 | Maximum likelihood for a stack of layers | verb | `negative_log_likelihood` (primitive) | the two terms of the loss, early stopping, trained against greedy | exists, [NLL training](04_parametric_flows/00_nll_training.ipynb) |
| 5.2 | RBIG as the warm start | adverb | `fit_rbig` (algorithm) | what is handed over, the same budget, learning rates, diagonal and coupling flows | exists, [warm start](04_parametric_flows/01_rbig_as_warm_start.ipynb), [for coupling flows](05_coupling/05_coupling_warm_start.ipynb) |
| 5.3 | Open it up: what each layer did | verb | `negative_log_likelihood` (primitive) | block by block, training rows against held-out rows | exists, [layer-wise inspection](04_parametric_flows/02_layerwise_inspection.ipynb) |

(gz-ch6)=
### 6 · Let one variable steer another

**Level 2 · adjective.** Triangular: some variables steer the map of the others.

**ELI5.**
You dress for the weather.
If it's cold you pick a coat and if it's warm a T-shirt, so the rule for the clothes depends on the temperature.
Nobody has to undo the temperature to find out what rule you used: they just look at the thermometer and read the rule off.
A flow does the same with half of its numbers: it leaves them alone and uses them to decide what to do with the rest.

**What it is.**
A one-variable map treats each coordinate the same way wherever the others are.
Here the map of one coordinate depends on the others, and the trick is to arrange this so that it can still be undone.
The chapter starts with the general form, one variable at a time, then the cheap one, half at a time.
It goes on with what the maps look like, how the network that chooses them is built, and how deep to go.

**The essence.** Leave some coordinates untouched, let them choose the map for the others, and the inverse comes for free.

**Objectives.** By the end of the chapter you can:
- explain why a triangular Jacobian is the whole trick;
- choose between autoregressive and coupling flows by what you need to do fast;
- build a coupling layer that starts as a plain marginal map;
- diagnose a deep flow that won't train.

**Key equations**
- Triangular: $z_d = \tau(x_d; h_d(x_1, \dots, x_{d-1}))$, with $\log \lvert \det \mat{J} \rvert = \sum_{d=1}^{D_x} \log \lvert \partial z_d / \partial x_d \rvert$
- Coupling: $\vect{z}_A = \vect{x}_A$ and $\vect{z}_B = \tau(\vect{x}_B; h(\vect{x}_A))$, undone by $\vect{x}_B = \tau^{-1}(\vect{z}_B; h(\vect{z}_A))$ without ever inverting $h$
- Affine, the simplest transformer: $\vect{z}_B = e^{\vect{s}(\vect{x}_A)} \odot \vect{x}_B + \vect{t}(\vect{x}_A)$, whose log-determinant is the sum of the log-scales $\vect{s}(\vect{x}_A)$

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 6.1 | One at a time: triangular maps and autoregressive flows | adjective | `flowjax.flows.masked_autoregressive_flow` (setup) | the chain rule as a flow, conditional CDFs, fast to score or fast to sample | new, on flowjax's `masked_autoregressive_flow` |
| 6.2 | Half at a time: coupling | adjective | `AffineCoupling` (structure) | the triangular Jacobian, the inverse that skips the network | exists, [the coupling pattern](05_coupling/00_coupling_pattern.ipynb) |
| 6.3 | The transformer menu: affine, spline, mixture, sigmoid | noun | `RQSplineCoupling` (structure) | what one layer can bend, cost, accuracy of the inverse | exists, [the transformer menu](05_coupling/01_bijector_menu.ipynb) |
| 6.4 | Conditioners and masks | noun | `MixtureGaussianCDFCoupling` (structure) | width and depth, bounded scales, who steers whom | exists, [conditioners](05_coupling/02_conditioner_architectures.ipynb), [masks](05_coupling/03_mask_design.ipynb) |
| 6.5 | Diagonal or coupling? When they are the same flow | adjective | `coupling_gaussianization_flow` (setup) | likelihood per parameter, a conditioner that starts at zero, where they part | exists, [diagonal against coupling](05_coupling/04_diagonal_vs_coupling.ipynb), [equivalence](05_coupling/06_coupling_diagonal_equivalence.ipynb) |
| 6.6 | Depth, gradients and residual maps | adjective | `coupling_gaussianization_flow` (setup) | what depth buys, gradients at the start, small steps | exists, [depth and residual maps](05_coupling/07_depth_residual_stability.ipynb) |

(gz-ch7)=
### 7 · Conditional flows

**Level 2 · adjective.** Conditional: another map for every context.

**ELI5.**
A baker has one recipe for bread and changes it with the weather: a bit more water on dry days, a bit longer in the cold.
It would be silly to keep a separate book for every day of the year.
One recipe with a few dials is enough, and it also works on a day nobody has seen before.

**What it is.**
A conditional flow is one flow whose map depends on something you know: a label, a covariate, an observation.
The first notebook compares the places where that knowledge can enter.
The second learns how a whole distribution changes with a covariate, not only its mean.
The third gives the flow a noisy measurement and asks for everything that could have caused it.

**The essence.** One set of weights, and a different Gaussianizing map for every context.

**Objectives.** By the end of the chapter you can:
- put the context in the base, in the couplings or around a layer, and say what each can express;
- predict a full distribution, and test it at every context;
- replace a separate fit per observation by one network.

**Key equations**
- The model: $\log p(\vect{x} \mid \vect{y}) = \log \mathcal{N}(f(\vect{x}; \vect{y}); \vect{0}, \mat{I}) + \log \lvert \det \partial f(\vect{x}; \vect{y}) / \partial \vect{x} \rvert$
- Modulation: $\vect{h}' = \gvect{\gamma}(\vect{y}) \odot \vect{h} + \gvect{\beta}(\vect{y})$, which starts as the identity when $\gvect{\gamma} = \vect{1}$ and $\gvect{\beta} = \vect{0}$
- Trained on pairs, it finds the posterior: the minimiser of $-\mathbb{E}_{p(\vect{x}, \vect{y})}[\log q(\vect{x} \mid \vect{y})]$ is $q(\vect{x} \mid \vect{y}) = p(\vect{x} \mid \vect{y})$

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 7.1 | Three ways to condition | adverb | `Conditioner` (structure) | in the base, in the coupling, around a layer | exists, [three ways to condition](07_conditional/00_three_ways_to_condition.ipynb) |
| 7.2 | Conditional densities | adjective | `RQSplineCoupling` (structure) | a shape that changes with the context, calibration per slice | exists, [conditional density](07_conditional/01_conditional_density.ipynb) |
| 7.3 | One flow for every observation: amortised posteriors | noun phrase | `RQSplineCoupling` (structure) | an exact case to check against, several modes, the price of sharing one network | exists, [amortised posterior](07_conditional/02_amortised_posterior.ipynb) |

[Chapter 21](#gz-ch21) takes 7.3 further, to simulators whose likelihood nobody can write down.

(gz-part-4)=
## Part IV · Make it continuous

*What if there were infinitely many layers?*

**What it is.**
Add more and more layers, each doing less and less, and the stack turns into a path that every point follows through time.
This part follows that path, first as a smooth flow and then with noise along the way.
It is a bridge to a large literature, and it stays short on purpose.

**The essence.** A deep flow with tiny steps is a differential equation.

**Objectives.** By the end of the part you can:
- write a flow as an ODE and compute its density;
- estimate a trace you can't afford to compute;
- explain what a diffusion model has to do with Gaussianization.

(gz-ch8)=
### 8 · Follow an ODE

**Level 2 · adjective.** Continuous: many tiny layers, or one differential equation.

**ELI5.**
Drop a cloud of dye into a river and watch it drift into a round patch.
Each drop follows the current, and no two drops ever cross.
If you know the current, you can run the film backwards and find where every drop began.
And if you watch how the water spreads or squeezes around a drop, you know how strong the colour is there.

**What it is.**
The chapter replaces the layers with a vector field, a small network that says which way each point moves.
The change in density is then the spread of that field along the path, which is a trace and not a determinant.
The second notebook estimates that trace with random probes, a trick that [chapter 12](#gz-ch12) needs again.
The third solves the case where the field is linear, in closed form.
The fourth does without a solver altogether: it learns the path itself, as a map that takes a start and a time and returns the place.
The last uses an ODE inside a model of irregular time series.

**The essence.** Determinants become traces, and traces can be guessed.

**Objectives.** By the end of the chapter you can:
- train a continuous flow and tighten its solver for evaluation;
- choose the number and the kind of random probes;
- say when a matrix exponential is all you need;
- replace a solver with a map, and say what you lose.

**Key equations**
- The path: $\frac{\mathrm{d} \vect{x}(t)}{\mathrm{d} t} = \vect{v}(\vect{x}(t), t)$ with $\vect{x}(0)$ the data and $\vect{z} = \vect{x}(1)$
- The density: $\log p_x(\vect{x}) = \log \mathcal{N}(\vect{z}; \vect{0}, \mat{I}) + \int_0^1 \mathrm{tr}\left(\frac{\partial \vect{v}}{\partial \vect{x}}\right) \mathrm{d} t$
- Hutchinson: $\mathrm{tr}(\mat{A}) = \mathbb{E}[\gvect{\varepsilon}^\top \mat{A} \gvect{\varepsilon}]$ for any probe with $\mathbb{E}[\gvect{\varepsilon} \gvect{\varepsilon}^\top] = \mat{I}$, so products are enough
- Linear: $\vect{z} = e^{t \mat{A}} \vect{x}$ has the log-determinant $t \mathrm{tr}(\mat{A})$
- Without a solver: $\vect{x}(t) = \psi_t(\vect{x}_0)$, where $\psi_0$ is the identity and every $\psi_t$ is invertible, and from a later start $\vect{x}(t) = \psi_t(\psi_s^{-1}(\vect{x}(s)))$

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 8.1 | Infinitely many layers: FFJORD | adjective | `FFJORD` (structure) | a vector field, the density along the path, solver accuracy | exists, [FFJORD](06_continuous_time/00_ffjord_two_moons.ipynb) |
| 8.2 | Guess the trace: Hutchinson's estimator | adverb | `FFJORD` (structure) | random probes, their variance, fixed probes while training | exists, [Hutchinson's trace](06_continuous_time/01_hutchinson_trace.ipynb) |
| 8.3 | The linear case: the matrix exponential | adjective | `MatrixExponential` (structure) | a closed form, any time after training, the ceiling of an affine map | exists, [matrix exponential](06_continuous_time/02_matrix_exponential_flow.ipynb) |
| 8.4 | Skip the solver: neural flows | adverb | `ContinuousAffineCoupling` (structure) | a map that starts as the identity, any time in one pass, stopping and starting again | new, on `ContinuousAffineCoupling`, `MatrixExponential` |
| 8.5 | Latent ODEs | noun phrase | `DiffeqMLP` (structure) | irregular times, a code and its prior, closing the gap with a flow | exists, [latent ODEs](06_continuous_time/03_latent_ode_gaussianization.ipynb) |

**Note on 8.4.** The idea is from [neural flows](https://arxiv.org/abs/2110.13040).
A trial run learned a damped pendulum from 300 short records, once with eight coupling layers and once with a small field and a solver.
On new records their errors were 0.16 and 0.15, for a state with a spread of 1.15, and a training step took 11 ms with the map and 36 ms with the solver.
The map has a catch: stopped at one time and started again from there as if the clock were at zero, it ended 0.38 away from its own direct answer, while the solver agreed with itself.
Going back to time zero first, as in the last equation, removes the problem.

(gz-ch9)=
### 9 · Add noise until it is Gaussian

**Level 2 · adverb.** By adding noise until the data are Gaussian.

**ELI5.**
Write a word in the sand and let the wind blow.
After an hour there is only smooth sand, and any word would have ended the same way.
That direction is easy: the wind does it for you.
Now film it, and teach someone to nudge each grain back a little.
With enough small nudges, they can start from smooth sand and end with a word.

**What it is.**
Every method so far had to work to make the data Gaussian.
Diffusion gets there for free by adding noise, and the work goes into learning the way back.
The first notebook shows that the noisy path has a twin without noise, which is a continuous flow with an exact density.
The second skips the simulation and learns the twin directly, as a regression.

**The essence.** Reaching the Gaussian is easy with noise, and a flow is hidden inside.

**Objectives.** By the end of the chapter you can:
- turn a noising process into a flow, and compute a likelihood from it;
- train a flow by regression, with no ODE solve in the loop;
- say what these models gain over a coupling flow, and what they lose.

**Key equations**
- Noise in: $\mathrm{d} \vect{x} = -\frac{1}{2} \beta(t) \vect{x} \mathrm{d} t + \sqrt{\beta(t)} \mathrm{d} \vect{w}$, which forgets the data and ends at $\mathcal{N}(\vect{0}, \mat{I})$
- The twin without noise: $\frac{\mathrm{d} \vect{x}}{\mathrm{d} t} = -\frac{1}{2} \beta(t) \left[ \vect{x} + \nabla_{\vect{x}} \log p_t(\vect{x}) \right]$, with the same distribution at every time
- Flow matching, on a straight path $\vect{x}_t = (1 - t) \vect{x} + t \vect{z}$ from data to noise: $\min_{\vect{v}} \mathbb{E} {\Vert \vect{v}(\vect{x}_t, t) - (\vect{z} - \vect{x}) \Vert}^2$

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 9.1 | Diffusion, and the flow hidden inside it | adverb | `FFJORD` (structure) | a known score in one dimension, the probability-flow ODE, a likelihood from it | new, on `FFJORD`, `DiffeqMLP` |
| 9.2 | Flow matching: learn the path without simulating it | adverb | `DiffeqMLP` (structure) | a regression on velocities, crossing paths and why they average out, steps against quality | new, on `DiffeqMLP` |

**Note on the scope.** The two notebooks follow [score-based models](https://arxiv.org/abs/2011.13456) and [flow matching](https://arxiv.org/abs/2210.02747) on small data only.
Anything deeper is a course of its own.

(gz-part-5)=
## Part V · Drop the invertibility

*What if the map can't be undone?*

**What it is.**
An invertible map keeps every dimension and needs a formula for the way back.
Both are expensive, and real data often need neither.
This part gives up one thing at a time.
First the map may lose dimensions, then it may gain some, and then nobody gives it an inverse and it has to learn one.

**The essence.** Every rule you drop buys freedom and costs something exact, and you should know which.

**Objectives.** By the end of the part you can:
- say whether a score is a density, a bound or only a guide;
- model data that lie on a thin surface;
- use a network that was never meant to be invertible.

(gz-ch10)=
### 10 · Fewer dimensions

**Level 2 · noun.** A map that loses dimensions, and what it costs.

**ELI5.**
A long garden hose lies on the lawn.
To say where an ant is on the hose, you don't need to say how far east, how far north and how high.
One number will do: how far along the hose.
But if someone asks how many ants there are in a box of air, your answer makes no sense, because the hose fills none of the air.
You can only count ants per metre of hose.

**What it is.**
Images, spectra and fields have many numbers and few real degrees of freedom.
The chapter begins with one rule that covers every layer, whether it keeps, drops or adds dimensions.
Then it drops coordinates while keeping an exact density, by giving the dropped ones a model of their own.
After that it moves to data on a curved surface, where the density has to be counted per unit of surface, and learns the surface and the density together.
The last notebook does it without training, by throwing away the directions that RBIG finds to be Gaussian already.

**The essence.** Describe where the data live, then count per unit of that.

**Objectives.** By the end of the chapter you can:
- label each layer of a model as exact or as a bound;
- write the density of data on a surface, and say why it can't be compared with an ordinary one;
- split a fit into learning the surface and learning the density, and say why it helps;
- keep the interesting directions, which need not be those with the most variance.

**Key equations**
- One rule: $\log p(\vect{x}) = \log p(\vect{z}) + \mathcal{V}(\vect{x}, \vect{z}) + \mathcal{E}(\vect{x}, \vect{z})$, a contribution and a gap; for a bijection $\mathcal{V} = \log \lvert \det \mat{J}_f \rvert$ and $\mathcal{E} = 0$
- Slicing: $\log p(\vect{x}) = \log p(\vect{x}_A) + \log p(\vect{x}_B \mid \vect{x}_A)$
- Rectangular, for $\vect{x} = g(\vect{z})$ with $D_z < D_x$: $\log p(\vect{x}) = \log p_z(\vect{z}) - \frac{1}{2} \log \det(\mat{J}_g^\top \mat{J}_g)$, per unit of surface
- No shortcut: for a narrow map followed by another layer, $\log \det(\mat{J}^\top \mat{J})$ is not the sum of the layers' terms

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 10.1 | One rule for every layer: the SurVAE family | noun | `SurVAEFlow` (model) | bijection, surjection, random; the absolute value and sorting | exists, [the SurVAE taxonomy](08_survae/00_survae_taxonomy.ipynb) |
| 10.2 | Drop coordinates, keep an exact density: slicing | noun | `Slice` (structure) | a model for what was dropped, the price of a poor one | exists, [slicing](08_survae/01_slicing_and_augmentation.ipynb), first half |
| 10.3 | Data on a thin surface: the rectangular change of variables | noun | — | length, area and volume, the term that doesn't add up, a circle checked by hand | new |
| 10.4 ⚒ | Injective flows: learn the surface and the density | noun | — | projection error first, density second, noise around the surface | new, on `InjectiveFlow` |
| 10.5 | Lossy RBIG: drop what is already Gaussian | adjective | — | structure against variance, what a reconstruction loses | port, rbig [reducer](https://jejjohnson.github.io/rbig/negentropy-reduction/), [dimension-reducing rotations](https://jejjohnson.github.io/rbig/dimensionality-reduction/) |

**Note on 10.4.** A score per unit of surface has different units from an ordinary density, so the notebook compares models by their reconstruction and their samples, and never by likelihood against a full-dimensional flow.

(gz-ch11)=
### 11 · More dimensions

**Level 2 · noun.** A map that gains dimensions, and the bound you pay with.

**ELI5.**
Two people are stuck on either side of a narrow corridor and can't get past each other.
Give them a wider room, and they simply walk round.
Extra space makes tangled things easy to untangle.
The trouble is that you now have to say what is going on in the extra space too, and you made that part up.

**What it is.**
A map that keeps the dimension can't tear a blob in two or close a gap, so some data are out of its reach.
The chapter adds dimensions instead.
A single number gets a random partner, so that coupling works on it, and a whole count gets random decimals, so that it has a density at all.
A variational autoencoder turns out to be one such layer.
The last notebook uses a random index to choose between many maps, and adds random steps that follow a known energy.

**The essence.** Extra random dimensions buy freedom, and the price is a bound instead of an exact density.

**Objectives.** By the end of the chapter you can:
- give a model room, and measure how loose its bound has become;
- score counts properly, without cheating;
- put an encoder and a decoder inside a flow;
- show a shape that no single continuous map can make, and model it.

**Key equations**
- Augment: $\log p(\vect{x}) \ge \mathbb{E}_{q(\vect{u} \mid \vect{x})} \left[ \log p(\vect{x}, \vect{u}) - \log q(\vect{u} \mid \vect{x}) \right]$, with gap $\mathrm{KL}[q(\vect{u} \mid \vect{x}) \Vert p(\vect{u} \mid \vect{x})]$
- Dequantise, for a count $\vect{n}$: $\log P(\vect{n}) \ge \mathbb{E}_{\vect{u} \sim \mathcal{U}[0, 1)^{D_x}} \left[ \log p(\vect{n} + \vect{u}) \right]$
- A random index, with $\vect{z} = f(\vect{x}; \vect{u})$: $\log p(\vect{x}) \ge \mathbb{E}_{q(\vect{u} \mid \vect{x})} \left[ \log p_z(\vect{z}) + \log \lvert \det \partial \vect{z} / \partial \vect{x} \rvert + \log r(\vect{u} \mid \vect{z}) - \log q(\vect{u} \mid \vect{x}) \right]$

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 11.1 | Give a coordinate a partner: augment and dequantise | noun | `Augment` (structure) | a partner for coupling, importance weights that close the gap, decimals for counts | exists, [augmentation and dequantisation](08_survae/01_slicing_and_augmentation.ipynb), second half |
| 11.2 | Random both ways: the VAE as a layer | noun | `VAE` (structure) | an encoder and a decoder, a gap in closed form, stacked layers | exists, [stochastic transforms](08_survae/02_stochastic_transforms.ipynb) |
| 11.3 ⚒ | Many maps at once: indexed and stochastic flows | noun | — | shapes one map can't reach, a random index, steps on a known energy | new, on `IndexedBijection`, `LangevinStep` |

(gz-ch12)=
### 12 · Learn the inverse

**Level 2 · adjective.** Free-form: any network, with a learned inverse.

**ELI5.**
One child folds paper animals, and another learns to unfold them.
Nobody tells the second child how the folding was done.
They practise together, and the rule is simple: after folding and unfolding, the paper must be flat again.
When it always is, you can trust them.
If they only get it nearly right, every answer you draw from it is only nearly right too.

**What it is.**
Couplings buy their inverse by restricting the network.
This chapter drops the restriction in two steps.
A residual layer is still invertible, provided that it never changes anything by too much, and its inverse is found by repeating a step.
A free-form flow takes any network at all and trains a second one to undo it, with the random probes of [8.2](#gz-ch8) standing in for the determinant.
The third notebook is about trust, because the training loss of such a model is not a likelihood.
The last gives the middle fewer dimensions, which joins this chapter to [chapter 10](#gz-ch10).

**The essence.** Any network can Gaussianize; the question is whether you can come back, and how you know.

**Objectives.** By the end of the chapter you can:
- keep a residual layer invertible, and invert it;
- train an encoder and a decoder as one flow, and say what each part of the loss does;
- compute the true likelihood of such a model when it matters;
- recognise a good score that comes from a bad round trip.

**Key equations**
- Residual: $\vect{z} = \vect{x} + \vect{h}(\vect{x})$ is invertible when $\vect{h}$ shrinks distances, and $\vect{x} \leftarrow \vect{z} - \vect{h}(\vect{x})$ finds the inverse
- Its determinant as a series: $\log \det(\mat{I} + \mat{J}_h) = \sum_{k=1}^{\infty} \frac{(-1)^{k+1}}{k} \mathrm{tr}(\mat{J}_h^k)$
- Free-form, with an encoder $f$, a decoder $g$ and a stop-gradient $\mathrm{sg}$: $\mathcal{L} = \mathbb{E} \left[ -\log p_z(f(\vect{x})) - \gvect{\varepsilon}^\top \mat{J}_f \mathrm{sg}(\mat{J}_g \gvect{\varepsilon}) + \lambda {\Vert \vect{x} - g(f(\vect{x})) \Vert}^2 \right]$
- Why it works: $\nabla_\theta \log \lvert \det \mat{J}_f \rvert = \mathbb{E} \left[ \nabla_\theta \gvect{\varepsilon}^\top \mat{J}_f \mathrm{sg}(\mat{J}_f^{-1} \gvect{\varepsilon}) \right]$, with $\mat{J}_g$ in the place of $\mat{J}_f^{-1}$

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 12.1 ⚒ | Invertible, but with no formula: residual flows | adjective | — | a bounded slope, an inverse by repetition, a series for the determinant | new, on `IResBlock` |
| 12.2 ⚒ | Any network: free-form flows | adjective | — | two networks and one loss, what the probe estimates, the weight of the round trip | new, on `free_form_loss`, `FreeFormFlow` |
| 12.3 ⚒ | Can you trust it? Round trips and true likelihoods | verb | — | a loss that isn't a likelihood, the full Jacobian on a few points, a score that lies | new, on `FreeFormFlow` |
| 12.4 ⚒ | A narrow middle: free-form flows with fewer dimensions | adjective | — | an autoencoder with a density, choosing the width | new, on `InjectiveFlow`, `free_form_loss` |

**Note on 12.3.** In a trial run on two moons, the training loss stayed near 0.9 while the true score improved from 2.44 to 1.94, so the loss can't tell you when to stop.
With a round-trip weight $\lambda$ of 1 the encoder's score looked best of all, at 1.63, and the reconstructions were useless; with a weight of 100 the two networks agreed.

(gz-part-6)=
## Part VI · Data as they come

*What if it isn't a clean table?*

**What it is.**
So far every data point was a row of plain numbers.
Real data are angles, dates, earthquakes, maps and gaps.
Each chapter takes one kind and asks which step of Part I has to change: the straightening, the turning, or the likelihood.

**The essence.** Keep the two steps, and fit each of them to the shape of the data.

**Objectives.** By the end of the part you can:
- build a flow on a circle or a globe that has no seam;
- say what should be Gaussian in a time series or an image;
- turn a list of event times into independent draws, and test a model with them;
- learn from data with holes, and fill the holes with more than one guess.

(gz-ch13)=
### 13 · Circles and spheres

**Level 2 · noun.** Data on circles, spheres and other surfaces.

**ELI5.**
Eleven at night and one in the morning are two hours apart, but 23 and 1 look far apart as numbers.
A clock is round and a ruler isn't.
If you treat the hour as a number on a ruler, you tear the night in half at midnight.
The globe is worse: any flat map of it tears or stretches something.

**What it is.**
Directions, phases, times of day and places on Earth don't live on a line.
The first notebook builds maps of the circle that meet themselves after a full turn, and combines two circles into a torus.
The second puts a flow on the globe, through a flat chart, and pays for the stretching.
The third needs only a way to project onto the surface, so it works on shapes that have no chart at all.

**The essence.** Make the map respect the shape, and count per unit of the shape.

**Objectives.** By the end of the chapter you can:
- model an angle without a seam;
- carry a density from the plane to the sphere and check that it adds up to one;
- say what goes wrong near the point a chart leaves out.

**Key equations**
- A map of the circle: an increasing $f$ on $[-\pi, \pi]$ with $f(\pi) = f(-\pi) + 2 \pi$ and $f'(\pi) = f'(-\pi)$
- A chart of the sphere in $D + 1$ dimensions, with $\vect{u} \in \mathbb{R}^{D}$: $\log p(\vect{x}) = \log p_u(\vect{u}) - D \log \frac{2}{1 + {\Vert \vect{u} \Vert}^2}$, per unit of area

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 13.1 | Angles: the circle and the torus | noun | `CircularRQSplineCoupling` (structure) | periodic splines, shifts and wraps, wind direction with time of day | port, [torus](torus_circular_flow.ipynb) |
| 13.2 | The globe: flows on the sphere | noun | `RQSplineCoupling` (structure) | a chart and its blind spot, density per area, von Mises–Fisher | port, [flow on the sphere](07_global_flow_sphere.ipynb) |
| 13.3 ⚒ | Any surface you can project onto: free-form again | adjective | — | a projection instead of a chart, probes along the surface, sphere and torus with one class | new, on `free_form_loss` |

(gz-ch14)=
### 14 · Time series

**Level 2 · noun.** Data in time.

**ELI5.**
You keep a diary of how hungry you are every hour.
You can ask if each single entry is normal, or if the whole day is.
Being starving at noon is normal, and so is being full at noon, but starving, full, starving, full every hour is not.
Straightening each entry says nothing about the order, and the order is the story.

**What it is.**
The first notebook separates two goals that are often mixed up: making each value Gaussian, and making a whole stretch of the series Gaussian.
It shows when the first is enough and when it isn't.
The second forecasts: it warps the series, uses a simple linear model there, and warps the forecast back, then compares that with a flow conditioned on the past.

**The essence.** Straighten the values first, then ask whether time still hides something.

**Objectives.** By the end of the chapter you can:
- test a series for Gaussian values and for Gaussian dynamics;
- forecast a skewed variable without impossible values;
- explain why the mean of a forecast can't be warped back directly.

**Key equations**
- Warp each value: $z_t = f(y_t)$, so $\log p(y_{1:N_t}) = \log p(z_{1:N_t}) + \sum_{t=1}^{N_t} \log f'(y_t)$
- One step at a time: $\log p(y_{1:N_t}) = \sum_{t=1}^{N_t} \log p(y_t \mid y_{1:t-1})$, with a conditional flow for each factor
- The way back: quantiles pass through, $q_\tau(y) = f^{-1}(q_\tau(z))$, but means don't, $\mathbb{E}[y] \ne f^{-1}(\mathbb{E}[z])$

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 14.1 | What must be Gaussian? Each value, or the whole window | noun | `fit_rbig` (algorithm) | margins, windows as vectors, a test that shuffles time | new, on `fit_rbig` |
| 14.2 | Forecast in the Gaussian space | verb | `LinearGaussianSSM` (model) | a warped linear model, a flow on the past, full forecasts and their scores | new, on `RQSplineMarginal`, `Conditioner`, `LinearGaussianSSM` |

(gz-ch15)=
### 15 · Events in time

**Level 2 · noun.** Data that are events.

**ELI5.**
You sit by a pond and note the time of each splash.
Sometimes nothing happens for an hour, and sometimes one frog jumps and five others follow.
Now imagine a clock that runs fast when splashes are likely and slow when they aren't.
If you understood the frogs, the splashes look completely random on that clock.
If they still come in bunches, you have missed something about frogs.

**What it is.**
Earthquakes, lightning strikes and sensor alarms aren't values at given times: the times are the data, and their number is random too.
The usual model is an intensity, the rate of events given what has happened so far.
Its running total is a map that only goes up, and it turns any such process into the simplest one, with one event per unit of time on average.
So it does for events what the CDF does for a number, and one more step makes it Gaussian.
The first notebook uses that map as a test, and then learns the time to the next event directly, with the flows of [chapter 2](#gz-ch2).
The second gives the model a memory that drifts between events and jumps at each one, and asks where the next event lands.

**The essence.** Find the clock on which the events are random.

**Objectives.** By the end of the chapter you can:
- test a model of events by rescaling time, for any intensity;
- learn the time to the next event with a flow, with or without a memory;
- count the wait that hadn't ended when the record stopped;
- model where an event happens with a density that changes in time.

**Key equations**
- Events $t_1 < \dots < t_N$ in $[0, T]$ with rate $\lambda(t)$ given the past: $\log p(t_{1:N}) = \sum_{i=1}^{N} \log \lambda(t_i) - \Lambda(T)$, with $\Lambda(t) = \int_0^t \lambda(s) \mathrm{d} s$
- Make it Poisson, then Gaussian: $u_i = \Lambda(t_i) - \Lambda(t_{i-1})$ are independent draws from $\mathrm{Exp}(1)$, and $z_i = \Phi^{-1}(1 - e^{-u_i})$ are standard normal
- Learn the waits $\tau_i = t_i - t_{i-1}$ instead: $\log p(t_{1:N}) = \sum_{i=1}^{N} \log p(\tau_i \mid \vect{h}_{i-1}) + \log(1 - F(T - t_N \mid \vect{h}_N))$, with $\vect{h}_i$ the memory after event $i$ and the last term for the wait that hadn't ended
- A memory that flows and jumps: $\vect{h}(t) = \psi_{t - t_i}(\vect{h}_i)$ until the next event, and then $\vect{h}_{i+1} = \mathrm{GRU}(\vect{h}(t_{i+1}), \vect{x}_{i+1})$, with $\psi$ from 8.4
- Where it lands: $\log p(\vect{x} \mid t) = \log p_0(\psi_t^{-1}(\vect{x})) + \log \lvert \det \mat{J}_{\psi_t^{-1}}(\vect{x}) \rvert$

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 15.1 ⚒ | Make it Poisson: the time to the next event | noun | — | a clock from the running rate, waits learned with a flow, the wait that never ended | new, on xtremax's `ExponentialHawkes`, `RenewalProcess`, pyrox's `flow_to_numpyro` |
| 15.2 ⚒ | Between events: a state that flows and jumps, and where the next one lands | noun | — | a memory with a clock, aftershocks in time and space, no solver and no grid | new, on `GRUFlow`, `ContinuousAffineCoupling`, xtremax's `SpatioTemporalHawkes` |

**Note on 15.1.** The waits are learned as in [intensity-free learning](https://arxiv.org/abs/1909.12127).
A trial run used simulated events that set off others, with about 50 per record.
On new records, the score per event was $-0.80$ for a constant rate, $-0.59$ for learned waits, $-0.53$ for learned waits with a memory, and $-0.52$ for the true process.
The memory has to be stopped early: trained for longer, it did worse on new records than having none.
The wait that never ended matters too.
In short records with a true rate of 0.50, counting it gave 0.51 and leaving it out gave 0.89.
It also spoils the test: rescaling by the true rate looked wrong when those waits were dropped ($p = 0.002$), and right when the records were joined end to end ($p = 0.28$).

**Note on 15.2.** The state follows [neural flows](https://arxiv.org/abs/2110.13040), and the places follow [neural spatio-temporal point processes](https://arxiv.org/abs/2011.04583), with a map in the place of their solver.
The first paper found no benefit in a rate that changes continuously between events: a mixture for the next wait was faster and usually scored better, so the notebook starts with that.
The data are an earthquake catalogue, which is public, clusters strongly, and has places as well as times.

(gz-ch16)=
### 16 · Images and fields

**Level 2 · noun.** Data that are images and fields.

**ELI5.**
You want to learn what a forest looks like, but you only have three photos.
Three is nothing.
But cut the photos into little squares and you have thousands of pictures of leaves, bark and sky.
Now you know what a small piece of forest looks like, and you can tell when a blurry or torn photo doesn't fit.
What the squares can't tell you is that the sky goes on top.

**What it is.**
An image has too many numbers for a full rotation, and its neighbours matter more than its far corners.
The first notebook replaces the rotation with ones that suit images, such as cosine waves and wavelets.
The second learns from small patches, which turns a few images into thousands of examples, and uses the result to restore a damaged one.
The third works from coarse to fine, so that large shapes are modelled too.
The last adds time.

**The essence.** Use small pieces for texture and several scales for shape.

**Objectives.** By the end of the chapter you can:
- Gaussianize an image without ever forming a large matrix;
- train a prior on patches of very few images, and restore an image with it;
- read a score in bits per dimension, and say what it hides;
- choose the pieces of a space-time record.

**Key equations**
- A channel mix costs one small determinant: $P \log \lvert \det \mat{A} \rvert$ for $P$ pixels and a channel matrix $\mat{A}$
- A patch prior, with $\mat{E}_i$ cutting out patch $i$ of $N_p$: $\mathcal{R}(\vect{x}) = -\frac{1}{N_p} \sum_{i=1}^{N_p} \log p_\theta(\mat{E}_i \vect{x})$
- Restore: $\hat{\vect{x}} = \mathrm{argmin}_{\vect{x}} \frac{1}{2 \sigma^2} {\Vert \mat{H} \vect{x} - \vect{y} \Vert}^2 + \lambda \mathcal{R}(\vect{x})$, where $\mat{H}$ blurs, coarsens or hides pixels
- Bits per dimension: $\frac{-\log p(\vect{x})}{D_x \log 2}$

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 16.1 | Rotations for images: DCT, wavelets, channels | noun | `HaarWavelet` (structure) | orthogonal and fast, what each makes independent | port, rbig [image rotations](https://jejjohnson.github.io/rbig/image-rotations/) + new, on `HaarWavelet`, `Orthogonal1x1Conv` |
| 16.2 | Patches: a prior from a handful of images | noun | `fit_rbig` (algorithm) | cut, Gaussianize, merge; deblur, sharpen and fill; what patches can't know | new, on `fit_rbig`, `coupling_gaussianization_flow` |
| 16.3 | Coarse to fine: a multiscale flow | adjective | `Squeeze` (structure) | squeeze and split, small steps, samples at every scale | new, on `Squeeze`, `ActNorm`, `Invertible1x1Conv` |
| 16.4 | Space-time cubes | noun | — | which piece is one sample, neighbours in space against neighbours in time | new, on rbig's `XarrayRBIG` |

**Note on 16.2.** The method is [PatchNR](https://arxiv.org/abs/2205.12021).
It also suits gappy images, because a scene full of clouds still has many patches without any, and they can be used as they are.
They are not a random choice of patches, though, so the notebook checks what is lost when clouds prefer some kinds of ground.

(gz-ch17)=
### 17 · Data with holes

**Level 2 · adjective.** Data with holes.

**ELI5.**
Some pieces of a jigsaw are lost.
You could paint every gap in the average colour of the box, but the sea would get grey patches.
You could throw away every puzzle with a gap, and have none left.
Better to learn from the pieces you do have what such pictures look like, and then paint each gap to fit its neighbours.
And since you can't be sure, paint it several times and look at where the paintings differ.

**What it is.**
Every sensor drops values, and a flow needs a complete row to compute a score.
The first notebook learns a flow from rows with holes.
It starts from two shortcuts, deleting rows and filling in means, shows what each does to the fitted density, and then alternates between guessing the missing values and refitting.
The second takes a fitted flow and one incomplete row, and draws many completions that respect what was seen.
Both ask why a value is missing, because the answer decides whether any of this is right.

**The essence.** Don't fill a hole once: average over the ways it could be filled.

**Objectives.** By the end of the chapter you can:
- show how mean filling narrows and bends a density;
- train on incomplete rows, and check it against the complete data;
- draw completions of a row, and test that they have the right spread;
- tell a harmless gap from one that depends on the missing value.

**Key equations**
- What a gappy row says: $\log p(\vect{x}_O) = \log \int p(\vect{x}_O, \vect{x}_M) \mathrm{d} \vect{x}_M$, with $O$ the entries that were seen and $M$ those that were not
- A bound to train on: $\log p(\vect{x}_O) \ge \mathbb{E}_{q(\vect{x}_M)} \left[ \log p(\vect{x}_O, \vect{x}_M) - \log q(\vect{x}_M) \right]$, tight when $q(\vect{x}_M) = p(\vect{x}_M \mid \vect{x}_O)$
- A completion: $p(\vect{x}_M \mid \vect{x}_O) \propto p(\vect{x}_O, \vect{x}_M)$, so a sampler needs only the joint score
- When the reason can be ignored: the chance of a gap depends on $\vect{x}_O$ only, $P(O \mid \vect{x}) = P(O \mid \vect{x}_O)$

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 17.1 | Learn from incomplete rows | adjective | `coupling_gaussianization_flow` (setup) | deleted rows and filled means, guess and refit, gaps for a reason | new, on `coupling_gaussianization_flow`, `negative_log_likelihood` |
| 17.2 | Fill the holes, many ways | verb | `coupling_gaussianization_flow` (setup) | sampling what is missing given what is there, moves in the Gaussian space, one best guess against many | new, on `coupling_gaussianization_flow` |

**Note on the sources.** The two notebooks follow [MCFlow](https://arxiv.org/abs/2003.12628), which trains on incomplete rows, [training with a regularised prior](https://arxiv.org/abs/2104.01482) when most values are missing, and [projected latent MCMC](https://arxiv.org/abs/2007.06140), which draws completions from a fitted flow.
A flow that is conditional on any set of observed entries from the start is [another route](https://arxiv.org/abs/1909.06319), and 17.2 compares with it only in words.

(gz-part-7)=
## Part VII · Now use it

*What can you do once it is Gaussian?*

**What it is.**
The map is fitted, and now it has to earn its keep.
There are four things to do with it.
You can read the amount of information off its layers, use the density it gives, do your work in the Gaussian space, or let it stand in for a posterior that nobody can write down.

**The essence.** Hard questions about the data are often easy questions about a Gaussian.

**Objectives.** By the end of the part you can:
- measure dependence of any shape, and say how far to trust the number;
- find unusual data, and know when a density misleads you;
- filter or infer in coordinates where the algebra is simple;
- get a posterior out of a simulator, and test it.

(gz-ch18)=
### 18 · Measure information

**Level 2 · verb.** Measure how much the variables share.

**ELI5.**
You and a friend both look at the same cloud.
How much does your description tell me about theirs?
If you two always agree, one of you would be enough.
If you never do, I need you both.
Correlation asks whether you both say "bigger" at the same time, but two people can be linked in odder ways, such as one always saying the opposite on Mondays.

**What it is.**
Entropy, mutual information and divergences are hard to estimate, because they need densities in many dimensions.
RBIG avoids that: each layer removes dependence, and the amount is a sum over one-variable entropies, which are easy.
The chapter builds the family from that sum, one measure per notebook.
It then asks how wrong the numbers are, and ends by using dependence as a penalty during training.

**The essence.** Dependence is what the layers had to remove, so add it up.

**Objectives.** By the end of the chapter you can:
- measure total correlation, mutual information and divergence without a joint density;
- separate information that is shared from information that only the pair has;
- put an error bar on the number, and know the sample size where it fails;
- train a model whose output tells nothing about a chosen variable.

**Key equations**
- Total correlation: $\mathrm{TC}[\vect{x}] = \sum_{d=1}^{D_x} \mathbb{H}[x_d] - \mathbb{H}[\vect{x}] = \sum_{k} \Delta \mathrm{TC}_k$, with the terms of [chapter 4](#gz-ch4)
- Mutual information of two groups: $\mathbb{I}[\vect{x}; \vect{y}] = \mathrm{TC}[(\vect{x}, \vect{y})] - \mathrm{TC}[\vect{x}] - \mathrm{TC}[\vect{y}]$
- Divergence: $\mathrm{KL}[p \Vert q] = \mathrm{KL}[p_z \Vert \mathcal{N}(\vect{0}, \mat{I})]$, where $p_z$ is $p$ seen through the map that Gaussianizes $q$
- Given a third: $\mathbb{I}[\vect{x}; \vect{y} \mid \vect{z}] = \mathbb{I}[\vect{x}; (\vect{y}, \vect{z})] - \mathbb{I}[\vect{x}; \vect{z}]$
- Synergy or redundancy: $\mathbb{I}[\vect{x}; \vect{y}] - \mathbb{I}[\vect{x}; \vect{y} \mid \vect{z}]$, negative when the pair tells you more than its parts

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 18.1 | Entropy and total correlation: add up what each layer removed | verb | `total_correlation_reduction` (primitive) | one-variable entropies, the sum over layers, three estimators against the truth | port, [information theory](10_information_theory.ipynb), rbig [measures](https://jejjohnson.github.io/rbig/information-theory/) |
| 18.2 | Mutual information, where correlation sees nothing | verb | — | curves, circles and groups of variables, units | port, rbig [one dimension](https://jejjohnson.github.io/rbig/dependence-1d/), [two dimensions](https://jejjohnson.github.io/rbig/dependence-2d/) |
| 18.3 | How different are two datasets? KL and JSD | verb | `kl_divergence_reduction` (primitive) | a map fitted on one and applied to the other, a symmetric version | port, [information theory](10_information_theory.ipynb), rbig [market data](https://jejjohnson.github.io/rbig/real-world-it/) |
| 18.4 | More than two: conditional information, synergy, redundancy | verb | — | a common cause, a pair that only works together, the sign of the answer | new, on rbig's `estimate_cmi`, `estimate_interaction_information`, `estimate_o_information` |
| 18.5 | How wrong is the estimate? Bias, variance, sample size | verb | — | a known truth, dimension against sample size, shuffling as a zero | new, on rbig's `estimate_tc`, `estimate_mi` |
| 18.6 | Dependence as a loss: a frozen flow as the penalty | verb | — | fit the map once, freeze it, gradients through a measure, against HSIC | port, rbig [fairness](https://jejjohnson.github.io/rbig/fairness-transform/) + new |

**Note on this chapter.** Open bugs give a wrong or negative total correlation when the margins are far from Gaussian, in both libraries, and they are in [the list at the end](#gz-build-list).
They have to be fixed before 18.1 to 18.5 can report numbers.

(gz-ch19)=
### 19 · Use the density

**Level 2 · verb.** Use the density: flag, score, classify.

**ELI5.**
A museum guard knows what an ordinary evening looks like.
Someone in a wetsuit stands out at once.
But a room with nobody at all, in the middle of the day, is odd too, even though nothing in it is strange.
Being unlikely is one kind of odd, and being too plain is another.

**What it is.**
A fitted flow gives every point a score.
The first notebook uses it to find anomalies.
The second shows how that can go wrong in many dimensions, where the most likely point is one you would never see, and how to repair it.
The third goes through the everyday jobs: classify, cluster, choose variables, reduce dimensions and check residuals.

**The essence.** A density tells you what is likely, and likely isn't the same as typical.

**Objectives.** By the end of the chapter you can:
- turn scores into decisions at a chosen rate of false alarms;
- explain why a blank image can score higher than any real one;
- use one fitted map for five routine tasks.

**Key equations**
- Anomaly: $\log p(\vect{x}) < c$, with $c$ a low quantile of the scores on held-out normal data
- A point is typical when its score is near the average one: $\lvert -\log p(\vect{x}) - \mathbb{H}[p] \rvert \le \epsilon$
- Why they differ: for $\vect{z} \sim \mathcal{N}(\vect{0}, \mat{I})$, ${\Vert \vect{z} \Vert}^2$ is close to $D_x$, while the most likely point is $\vect{0}$
- Classify: $P(c \mid \vect{x}) \propto \pi_c p(\vect{x} \mid c)$, with one flow per class

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 19.1 | Anomaly detection | verb | — | a threshold from false alarms, what a copula or a covariance would miss | port, rbig [outlier detection](https://jejjohnson.github.io/rbig/outlier-detection/) |
| 19.2 | When likelihood lies: out-of-distribution and typicality | verb | `fit_gaussianization_flow` (algorithm) | the empty middle of a Gaussian, simple images that score high, a ratio to a background model | new, on `fit_gaussianization_flow` |
| 19.3 | Everyday jobs with a fitted RBIG: classify, cluster, select, reduce | verb | — | one map and several scikit-learn estimators, where each beats the linear version | port, rbig [classifier](https://jejjohnson.github.io/rbig/bayes-classifier/), [clusters](https://jejjohnson.github.io/rbig/gaussianize-then-cluster/), [features](https://jejjohnson.github.io/rbig/mi-feature-selection/), [residuals](https://jejjohnson.github.io/rbig/residual-diagnostics/) |

(gz-ch20)=
### 20 · Work in the Gaussian space

**Level 2 · adverb.** In the Gaussian space, with the algorithm unchanged.

**ELI5.**
You only speak English, and the instructions are in Chinese.
You translate them, do the work in English, and translate your report back.
That works well as long as the translation keeps what matters.
The danger is in the translating: an average of two English sentences may mean nothing in Chinese.

**What it is.**
Kalman filters and many priors assume Gaussians, and data rarely are.
The first notebook warps the data, filters there, and warps the result back.
It compares warping the observation, which keeps the algebra exact, with warping the state, which doesn't.
The second uses a flow as a prior inside a Bayesian model, where a Gaussian would allow impossible values.

**The essence.** Change the coordinates and keep the algorithm, but check what the change did to the dynamics.

**Objectives.** By the end of the chapter you can:
- run an exact Kalman filter on a skewed observation;
- say when warping the state helps and when it hurts;
- put a learned prior into a probabilistic program.

**Key equations**
- Warp the observation only: $\vect{z}_t = f(\vect{y}_t)$ with $\vect{z}_{1:T}$ linear and Gaussian, so the filter and the likelihood stay exact
- Warp the state: the dynamics become $f \circ m \circ f^{-1}$ for a model $m$, and a linear model is no longer linear
- A flow as a prior: $\gvect{\theta} = f^{-1}(\vect{z})$ with $\vect{z} \sim \mathcal{N}(\vect{0}, \mat{I})$, so a sampler works on $\vect{z}$

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 20.1 | A Kalman filter for non-Gaussian data | adverb | `normalizing_kalman_filter` (setup) | an exact case, positive states, better error bars against better averages, ensembles | new, on `normalizing_kalman_filter`, `TransformFilter`, `ConjugateTransformFilter` |
| 20.2 | A flow as the prior of a Bayesian model | noun | — | a prior learned from old cases, what it rules out, when there are too few old cases | new, on pyrox's `flow_to_numpyro` |

**Note on 20.1.** Warping the state buys sensible error bars, not a better average, and it can make the average worse.
The [sister series](#mp-ch6) measures that on a small chaotic model and shows what to learn instead.
Posteriors that are themselves flows are [there too](#mp-ch2).

(gz-ch21)=
### 21 · Simulation-based inference

**Level 2 · verb.** Infer from a simulator, then check it.

**ELI5.**
A friend bakes cakes and never writes down what goes in.
You can bake too, so you bake a thousand cakes, each time noting how much sugar you used and how the cake tasted.
Now your friend hands you a slice, and you can say: between two and three spoons, probably.
You never needed a formula for how sugar becomes taste.
But if your friend's oven is hotter than yours, your notebook is misleading, and nothing in it will tell you so.

**What it is.**
Many models in the geosciences are programs: give them parameters and they return data, with some randomness on the way.
Nobody can write their likelihood, but anyone can run them.
A conditional flow turns such runs into a posterior, and [7.3](#gz-ch7) already did that once.
The first notebook compares the two things a flow can learn, the posterior itself or the likelihood, and spends its simulations where the observation says they matter.
The second asks whether to believe the result: by testing it on simulated truths, and by asking whether the real observation looks like anything the simulator can make.

**The essence.** If you can simulate it, you can infer it, and then you have to check it.

**Objectives.** By the end of the chapter you can:
- get a posterior from a simulator with a fixed budget of runs;
- choose between learning the posterior and learning the likelihood;
- correct for simulations that were not drawn from the prior;
- run a calibration test, and read what its shape says;
- notice that the simulator is wrong before you report a narrow answer.

**Key equations**
- The runs: $\gvect{\theta}_s \sim p(\gvect{\theta})$ and $\vect{y}_s \sim p(\vect{y} \mid \gvect{\theta}_s)$, for $s = 1, \dots, S$
- Learn the posterior: $\min_q -\frac{1}{S} \sum_s \log q(\gvect{\theta}_s \mid \vect{y}_s)$, instant for any new observation
- Learn the likelihood: $\min_q -\frac{1}{S} \sum_s \log q(\vect{y}_s \mid \gvect{\theta}_s)$, then sample $p(\gvect{\theta} \mid \vect{y}) \propto q(\vect{y} \mid \gvect{\theta}) p(\gvect{\theta})$ for any prior
- Runs from a proposal $\tilde{p}(\gvect{\theta})$ teach the wrong posterior, $\tilde{q}(\gvect{\theta} \mid \vect{y}) \propto p(\gvect{\theta} \mid \vect{y}) \frac{\tilde{p}(\gvect{\theta})}{p(\gvect{\theta})}$, and the ratio has to be undone
- Calibration: the rank of $\gvect{\theta}_s$ among draws from $q(\cdot \mid \vect{y}_s)$ is uniform when $q$ is the posterior

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 21.1 | From a simulator to a posterior: learn the posterior or the likelihood | verb | `RQSplineCoupling` (structure) | a budget of runs, one network for all observations against rounds for one, summaries of long data | new, on `Conditioner`, `RQSplineCoupling`, pipekit's `SimulationDataset` |
| 21.2 | Can you trust it? Calibration, and a simulator that is wrong | verb | — | rank histograms, coverage, too narrow and too wide, an observation the simulator can't make | new, on diagnostix's `rank_histogram`, `coverage` |

**Note on the sources.** The field is reviewed in [The frontier of simulation-based inference](https://arxiv.org/abs/1911.01429).
The likelihood route is [sequential neural likelihood](https://arxiv.org/abs/1805.07226), the corrected posterior route is [automatic posterior transformation](https://arxiv.org/abs/1905.07488), and the rank test is [simulation-based calibration](https://arxiv.org/abs/1804.06788).
Posteriors from these methods can be [too narrow](https://arxiv.org/abs/2110.06581), and [more so when the simulator is wrong](https://arxiv.org/abs/2210.06564).
For posteriors over whole model states, see the [amortised inference chapter](https://jejjohnson.github.io/vardax/amortized-inference/) of vardax.

(gz-part-8)=
## Part VIII · Put it to work

**What it is.**
Four capstones, three about the Earth and one about people.
Each starts from a question, uses data whose answer is known or public, and has to choose its tools from the earlier parts.

**The essence.** Ask what has to be Gaussian, for whom, and what you will lose on the way back.

**Objectives.** By the end of the part you can:
- go from a scientific question to a map, a density or a measure;
- test the result on data that were left out;
- say who or what the method fails.

(gz-ch22)=
### 22 · Earth

**Level 1 · sentence.** Bias, information and rain, from raw records to an answer.

**ELI5.**
Your kitchen scale always shows a bit too much for small things and a bit too little for big ones.
Once you know how, you can correct every reading.
But if you also have a thermometer that is wrong, and the two go wrong together, then correcting each alone gives you hot ice.
Weather models need the same repair, with hundreds of readings that have to make sense together.

**What it is.**
The first capstone corrects a climate model against observations, one variable at a time and then jointly.
The second measures how much each variable in an Earth data cube tells you about the others, over space and time.
The third is rain, the hardest variable of all: mostly zero, then skewed, then extreme.

**The essence.** One variable at a time fixes the numbers, and only a joint map fixes how they go together.

**Objectives.** By the end of the chapter you can:
- correct a model without breaking the links between its variables;
- find redundant variables in a data cube;
- build a flow for a variable that is often exactly zero.

**Key equations**
- Quantile mapping: $\hat{x} = F_{\mathrm{obs}}^{-1}(F_{\mathrm{mod}}(x))$, the meeting of two maps from [chapter 2](#gz-ch2)
- Its joint version: $\hat{\vect{x}} = f_{\mathrm{obs}}^{-1}(f_{\mathrm{mod}}(\vect{x}))$
- Rain, dry with probability $\pi$ and with CDF $F_+$ when wet: $z = \Phi^{-1}(\pi + (1 - \pi) F_+(x))$ on wet days and $z = \Phi^{-1}(\pi u)$ with $u \sim \mathcal{U}(0, 1)$ on dry ones

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 22.1 | Bias correction: from quantile mapping to a joint map | sentence | `fit_rbig` (algorithm) | one variable, several together, a change of climate between training and use | new, on `fit_rbig` |
| 22.2 | Information in Earth data cubes | sentence | — | what one variable tells about another, space against time, redundancy | new, on rbig's `XarrayRBIG`, `estimate_mi` |
| 22.3 | Rain: zeros, skew and extremes | sentence | `coupling_gaussianization_flow` (setup) | a point mass at zero, a heavy tail, joint extremes at several stations | new, on `HistogramCDF`, `coupling_gaussianization_flow` |

(gz-ch23)=
### 23 · Society

**Level 1 · sentence.** Fair predictions on census data, with the trade-off drawn.

**ELI5.**
A bank promises to ignore where you live, and crosses it out on your form.
But your phone number starts with an area code, and your school is written down as well.
Crossing out one line doesn't help, because the other lines tell on you.
So you have to look at what the rest of the form gives away together, and remove that.

**What it is.**
The last capstone predicts income on public census data without leaning on a protected attribute.
It uses the two tools of [chapter 18](#gz-ch18): a map that removes the attribute from the inputs, and a penalty on the dependence of the prediction.
It shows the price in accuracy, and which groups still differ afterwards.

**The essence.** Fairness needs a measure that sees every kind of dependence, and a choice that no formula makes for you.

**Objectives.** By the end of the chapter you can:
- show that deleting a column doesn't delete its information;
- trade accuracy against dependence, and draw the curve;
- report results per group.

**Key equations**
- The goal, demographic parity: $\mathbb{I}[h(\vect{x}); s] = 0$ for a prediction $h(\vect{x})$ and an attribute $s$
- The trade: $\min_h \mathbb{E}[\ell(h(\vect{x}), y)] + \mu \mathbb{I}[h(\vect{x}); s]$

| # | Tutorial | Role | You call | Key concepts | Status |
| --- | --- | --- | --- | --- | --- |
| 23.1 | Fair predictions on census data | sentence | — | a leaky form, clean the inputs or penalise the output, the curve, rates per group | port, rbig [fairness](https://jejjohnson.github.io/rbig/fairness-transform/) + new |

The [kernel series](https://jejjohnson.github.io/kernellib/tutorials/) does the same task with kernel dependence, and compares the definitions of fairness.

(gz-left-out)=
## What this page leaves out

These subjects touch Gaussianization and are taught elsewhere, or not at all, on purpose.

- **Taught in the [sister series](maps_tutorials.md):** constrained parameters, easier optimisation, flows as variational posteriors, flows that help a sampler, monotone regression, and learned priors for data assimilation.
- **Taught in the [Gaussian-process series](https://jejjohnson.github.io/pyrox/tutorials/):** warped Gaussian processes, and missing or censored values in a Gaussian process.
- **Taught in the [linear-algebra series](https://jejjohnson.github.io/gaussx/tutorials/):** Kalman filters as linear algebra, random probes for traces and log-determinants.
- **Taught in the [xtremax docs](https://jejjohnson.github.io/xtremax/):** Hawkes and renewal processes with a formula for the rate.
- **Guides and reference pages, not tutorials:** which marginal to choose, in the [rbig guide](https://jejjohnson.github.io/rbig/choosing-a-marginal/).
- **Not planned:** large image generation, flows with built-in symmetries, flows on groups and lattices, flows for text and other discrete sequences, and video.

(gz-build-list)=
## What has to be built or fixed first

Nine notebooks carry a ⚒.
Most of their code is planned in one epic, [gauss_flows#291](https://github.com/jejjohnson/gauss_flows/issues/291).

| For | What is missing | Issue |
| --- | --- | --- |
| 10.4, 12.2 to 12.4, 13.3 | a trainer that accepts a loss, and the free-form loss | [#292](https://github.com/jejjohnson/gauss_flows/issues/292), [#116](https://github.com/jejjohnson/gauss_flows/issues/116) |
| 10.4, 12.4 | `InjectiveFlow` | [#293](https://github.com/jejjohnson/gauss_flows/issues/293) |
| 11.3 | `IndexedBijection`, `LangevinStep` | [#294](https://github.com/jejjohnson/gauss_flows/issues/294), [#295](https://github.com/jejjohnson/gauss_flows/issues/295) |
| 12.1 | `IResBlock` | [#296](https://github.com/jejjohnson/gauss_flows/issues/296) |
| 12.2, 12.3, 12.4 | `free_form_loss`, `FreeFormFlow` | [#297](https://github.com/jejjohnson/gauss_flows/issues/297) |
| 13.3 | free-form flows on a known surface | [#298](https://github.com/jejjohnson/gauss_flows/issues/298) |
| 15.1 | a CDF for one-dimensional flows in pyrox's `flow_to_numpyro` | [pyrox#637](https://github.com/jejjohnson/pyrox/issues/637) |
| 15.2 | `GRUFlow` | [#305](https://github.com/jejjohnson/gauss_flows/issues/305) |

Notebook 8.4 can be written with the coupling layer alone, and gains a residual one with [#304](https://github.com/jejjohnson/gauss_flows/issues/304).

These bugs don't stop a notebook from being written, but they would put wrong numbers in it.

| For | What is wrong | Issue |
| --- | --- | --- |
| 18.1 to 18.5, 22.2 | total correlation is wrong or negative when the margins aren't Gaussian | [gauss_flows#218](https://github.com/jejjohnson/gauss_flows/issues/218), [#219](https://github.com/jejjohnson/gauss_flows/issues/219), [#283](https://github.com/jejjohnson/gauss_flows/issues/283), [rbig#160](https://github.com/jejjohnson/rbig/issues/160), [rbig#162](https://github.com/jejjohnson/rbig/issues/162) |
| 19.1 | a mixture CDF returns NaN far in the tail, where anomalies are | [gauss_flows#248](https://github.com/jejjohnson/gauss_flows/issues/248) |
| 17.1, 21.1 | a spline coupling has NaN gradients for inputs outside its interval | [gauss_flows#276](https://github.com/jejjohnson/gauss_flows/issues/276) |

(gz-examples)=
## Parts and examples in the sidebar

The sidebar follows these contents: every notebook sits under the part and chapter it covers, with the number of its row, and a chapter without a notebook yet is only listed here.
The notebooks keep their folders, and the text of their landing pages keeps the numbers of an earlier plan, Part 0 to Part 8.
The table says which chapter each landing page opens.

| Landing page | In these contents |
| --- | --- |
| [Part 0 · Foundations](00_foundations/foundations.md) | chapter 1 and 2.6 |
| [Part 1 · Marginal transforms](01_marginal_transforms/marginal_transforms.md) | chapter 2 |
| [Part 2 · Rotations](02_rotations/rotations.md) | chapter 3 |
| [Part 3 · Iterative Gaussianization](03_iterative_rbig/iterative_rbig.md) | chapter 4 and 2.6 |
| [Part 4 · Parametric flows](04_parametric_flows/parametric_flows.md) | chapter 5 |
| [Part 5 · Coupling flows](05_coupling/coupling_flows.md) | chapter 6 and 5.2 |
| [Part 6 · Continuous time](06_continuous_time/continuous_time.md) | chapter 8 |
| [Part 7 · Conditional flows](07_conditional/conditional.md) | chapter 7 |
| [Part 8 · SurVAE](08_survae/survae.md) | 10.1, 10.2, 11.1 and 11.2 |

The notebooks at the top of the folder predate the series.
Three of them, on the torus, the sphere and information theory, are in chapters 13 and 18, and the others, which written notebooks cover, are under "Earlier examples".
