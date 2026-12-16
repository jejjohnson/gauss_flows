---
title: Maps beyond flows
subtitle: "Change the variable, not the problem: 13 notebooks in six chapters"
short_title: Maps beyond flows
description: "The contents of a tutorial series on using invertible maps without a flow: constrained parameters, easier optimisation and sampling, monotone functions, conditioning, and two capstones on image backgrounds and data assimilation."
---

+++ {"part": "abstract"}

An invertible map is useful long before it is part of a flow.
It keeps a viscosity positive, makes a stubborn optimisation easy, straightens a posterior for a sampler, and turns a pile of past cases into a prior.
This series teaches [`gauss_flows_maps`](../api/index.md) for those jobs, in four short chapters and two capstones.
This page says what each chapter is, its essence and what you can do by the end of it, then gives the key equations and one row per notebook.

+++

## Reading this page

Each chapter opens with an ELI5 (explain it like I'm five): the problem it solves, in everyday words and without symbols.
Chapters 1 to 4 need no flow and no neural network, except where a learned map is the subject.
The two capstones stand alone, and they use the first four chapters freely.

All 13 notebooks are **new**: none is written yet, and each row names what it will be built on.
A ⚒ marks a notebook that needs code no library of ours has yet, listed [at the end](#mp-build-list).

Throughout, $\vect{u}$ is an unconstrained vector that an optimiser or a sampler is free to move, $g$ is a map, and $\gvect{\theta} = g(\vect{u})$ is the parameter that the model sees.
$\mat{J}_g$ is the Jacobian of $g$.

How the maps themselves are built is the subject of the main series, [Make it Gaussian](tutorials.md), in its chapters [2](#gz-ch2), [3](#gz-ch3) and [6](#gz-ch6).
This series is about what to use them for.

(mp-contents-tree)=
## The contents

```text
Change the variable, not the problem (13)
├── 1  Parameters that obey the rules
│   ├── 1.1  Keep it positive, keep it bounded
│   ├── 1.2  Keep the structure: covariances, weights, order, directions, rotations
│   └── 1.3  Do I need the Jacobian? Best fit, prior and posterior
├── 2  The same problem, in easier coordinates
│   ├── 2.1  An easier optimisation
│   ├── 2.2  The map is the posterior: variational inference
│   ├── 2.3  The map helps the sampler: NeuTra
│   └── 2.4  An easier error model: logs, normal scores, and the way back
├── 3  Functions with a shape
│   ├── 3.1  Always increasing: calibration and rating curves
│   └── 3.2  Run it backwards: quantiles, depths and gradients
├── 4  One model, many settings
│   └── 4.1  Conditioning that starts as the identity
├── 5  Capstone: the background of an image
│   └── 5.1  Learn it, simulate it, and retrieve the plume on top of it
└── 6  Capstone: learned priors for reduced-order data assimilation
    ├── 6.1  The variational method: a prior on the state, then on the step
    └── 6.2  The ensemble filter: the same learned step, as the forecast
```

(mp-course)=
## The series

**What it is.**
Many hard problems are easy ones in the wrong coordinates.
The answer is the same, but the road to it is steep in one direction, flat in another and fenced off in a third.
This series keeps the problem and changes the coordinates.
It starts with one number that has to be positive and ends with a filter for a chaotic system.

**The essence.** Change the variable, not the problem.

**Objectives.** By the end of the series you can:
- write any constrained parameter as a free one, and train it with an ordinary optimiser;
- say when the Jacobian matters, and what happens if you forget it;
- straighten an optimisation or a posterior, by hand or with a learned map;
- build functions that can only go up, and run them backwards;
- learn a prior from past cases, and tell when it makes things worse.

| You want | The map does | What to watch |
| --- | --- | --- |
| a valid parameter | keeps every step inside the rules | values at the very edge |
| a faster fit | evens out the scales | it changes nothing about the answer |
| a posterior | is the posterior, or straightens it | too narrow, unless a sampler corrects it |
| a monotone curve | can only go up | what happens beyond the data |
| a prior | remembers past cases | cases that never happened before |

(mp-ch1)=
### 1 · Parameters that obey the rules

**ELI5.**
A dimmer switch can be turned as far as you like, but the light only goes from off to full.
Nobody has to warn you not to turn it below off, because the switch won't let the lamp do it.
You want the same for the numbers in a model.
Let the computer turn the knob freely, and build the knob so that every position is allowed.

**What it is.**
A rate is positive, a fraction lies between zero and one, and a covariance is a special kind of matrix.
An optimiser knows none of this and will step outside.
The first notebook puts a map between the optimiser and the model, for single numbers.
The second does it for things with structure.
The third asks the question that everyone gets wrong once: whether the stretching of the map belongs in the objective.

**The essence.** Let the optimiser move freely, and let the map enforce the rules.

**Objectives.** By the end of the chapter you can:
- replace clipping and penalties with a map;
- train a covariance, a set of weights, a direction or a rotation without leaving its set;
- add the Jacobian when you need a density, and leave it out when you don't.

**Key equations**
- Positive and bounded: $\theta = \log(1 + e^u)$ or $e^u$, and $\theta = a + (b - a) / (1 + e^{-u})$
- A covariance: $\gmat{\Sigma} = \mat{L} \mat{L}^\top$ with $L_{ii} = \log(1 + e^{u_{ii}})$ and the entries below the diagonal free
- Weights: $\vect{w} = \mathrm{softmax}(u_1, \dots, u_{K-1}, 0)$, with $K - 1$ numbers for $K$ weights
- Best fit: $\max_u \ell(g(u))$ gives $\hat{\theta} = g(\hat{u})$ for any map, with no Jacobian
- Density: $\log p_u(\vect{u}) = \log p_\theta(g(\vect{u})) + \log \lvert \det \mat{J}_g(\vect{u}) \rvert$, so the most likely value moves with the coordinates, and the mean of $\gvect{\theta}$ doesn't

| # | Tutorial | Key concepts | Status |
| --- | --- | --- | --- |
| 1.1 | Keep it positive, keep it bounded | clipping, penalties and maps compared; exponential or softplus; values near the edge | new, on `Reparametrised`, `Composed` |
| 1.2 ⚒ | Keep the structure: covariances, weights, order, directions, rotations | counting the free numbers, valid at every step, sets that no single map can cover | new, on `CholeskyFactor`, `Simplex` |
| 1.3 | Do I need the Jacobian? Best fit, prior and posterior | three objectives side by side, a most likely value that moves, a mean that doesn't | new, on `log_det_jacobian` |

**Note on 1.3.** For a standard deviation estimated from ten points, a trial run put the most likely value at 0.80 in the original coordinates and 0.85 in logs.
The posterior mean was 0.925 in both.

(mp-ch2)=
### 2 · The same problem, in easier coordinates

**ELI5.**
You are in a long, thin valley and want to reach its lowest point in the fog.
Every step downhill takes you to the other wall, and you zigzag for hours.
Now imagine the valley were a round bowl.
Downhill would point straight at the bottom, and you would be there in a few steps.
The lowest point is the same one; somebody only redrew the map.

**What it is.**
The chapter uses maps to change the shape of a problem, and each notebook takes one kind of problem.
The first is an optimisation whose parameters differ by a factor of a million.
The second and third are about posteriors, and use the same small hierarchical model.
In the second a learned map *is* the posterior, which is fast and approximate.
In the third the same map only straightens the space for a sampler, which corrects whatever the map got wrong.
The last changes the data instead, so that their errors look Gaussian, and deals with the way back.

**The essence.** The answer stays put, and the road to it gets shorter.

**Objectives.** By the end of the chapter you can:
- read the condition number of a fit, and lower it with a map;
- rewrite a hierarchical model so that its funnel disappears;
- use a flow as a variational posterior, and show where it is too sure;
- run a sampler through a learned map, and check that it still gives the right answer;
- warp data, fit, and come back without a bias.

**Key equations**
- Curvature in new coordinates, at the best fit: $\mat{H}_u = \mat{J}_g^\top \mat{H}_\theta \mat{J}_g$, so a map that evens out $\mat{J}_g$ evens out the valley
- By hand, for a funnel: replace $\theta_i \sim \mathcal{N}(\mu, \tau^2)$ with $\theta_i = \mu + \tau z_i$ and $z_i \sim \mathcal{N}(0, 1)$
- The map as the posterior, with $\vect{z} \sim \mathcal{N}(\vect{0}, \mat{I})$: $\max_g \mathbb{E}_{\vect{z}} \left[ \log p(\vect{y}, g(\vect{z})) + \log \lvert \det \mat{J}_g(\vect{z}) \rvert \right]$
- The map as a helper: sample $\vect{z}$ from $\log p(\vect{y}, g(\vect{z})) + \log \lvert \det \mat{J}_g(\vect{z}) \rvert$, then return $g(\vect{z})$, which is exact for any invertible $g$
- The way back from logs: if $\log y \sim \mathcal{N}(\mu, \sigma^2)$, then $\mathbb{E}[y] = e^{\mu + \sigma^2 / 2}$ and not $e^\mu$

| # | Tutorial | Key concepts | Status |
| --- | --- | --- | --- |
| 2.1 | An easier optimisation | condition numbers, parameters a million times apart, a map against a cleverer optimiser | new, on `Reparametrised` |
| 2.2 ⚒ | The map is the posterior: variational inference | the funnel, the fix by hand, a map that finds the fix, spreads that are too small | new, on pyrox's `FlowGuide` |
| 2.3 ⚒ | The map helps the sampler: NeuTra | the same map, a sampler in straight space, effective samples per gradient, what a bad map costs | new, on pyrox's `FlowGuide` |
| 2.4 | An easier error model: logs, normal scores, and the way back | errors that grow with the value, an average that shrinks, quantiles that don't | new, on `HistogramCDF`, `Elementwise` |

**Note on 2.1.** For a decay curve with amplitude 1,000 and rate 0.001, the condition number of the fit was $8 \times 10^{11}$ in the parameters and 9 in their logs.

**Note on 2.2 and 2.3.** The order matters, because [NeuTra](https://arxiv.org/abs/1903.03704) gets its map by fitting a variational posterior first.
On the eight-schools model, the best flow tried in [pyrox#592](https://github.com/jejjohnson/pyrox/issues/592) gave the log of the group spread a standard deviation of 0.77, and a long sampler run gave 1.18.
So 2.2 ends with an answer that is too sure, and 2.3 repairs it.

(mp-ch3)=
### 3 · Functions with a shape

**ELI5.**
The deeper the river, the more water flows past.
You have measured that on twenty days, and the points are a bit scattered.
If you let a computer draw any curve it likes, it will wiggle, and at some depth it will claim that more water means less flow.
You know better, so you give it a ruler that only bends upwards.
And since the curve never turns back, you can read it the other way: given the flow, how deep?

**What it is.**
Calibration curves, river ratings, dose responses and quantile functions all go one way.
The layers that flows use for single variables are exactly such functions, with a slope and an inverse included.
The first notebook fits them to data.
The second inverts them when there is no formula, and differentiates the inverse.

**The essence.** A map that only goes up is a function with its slope and its inverse built in.

**Objectives.** By the end of the chapter you can:
- fit a monotone curve and compare it with a free one on few points;
- say what the curve does beyond the data, and choose it;
- invert a monotone function safely, and take gradients through the inverse.

**Key equations**
- Only up: $f'(x) > 0$ everywhere, by construction and not by a penalty
- The inverse as a root: find $x$ with $f(x; \gvect{\theta}) = y$ inside a bracket
- Its gradients, without the iterations: $\frac{\partial x}{\partial y} = \frac{1}{f'(x)}$ and $\frac{\partial x}{\partial \gvect{\theta}} = -\frac{1}{f'(x)} \frac{\partial f}{\partial \gvect{\theta}}$

| # | Tutorial | Key concepts | Status |
| --- | --- | --- | --- |
| 3.1 | Always increasing: calibration and rating curves | few points, a spline that can't turn back, beyond the last measurement | new, on `RQSplineMarginal`, `MixtureGaussianCDF` |
| 3.2 | Run it backwards: quantiles, depths and gradients | a bracket, a root, a gradient that ignores how the root was found | new, on `monotone_inverse` |

(mp-ch4)=
### 4 · One model, many settings

**ELI5.**
You have a radio that works well, and you want to add a knob for a new station.
The safe way is to add the knob in a position where it changes nothing, check that the radio still plays, and only then start to turn it.
If you rebuild the whole radio around the knob, you may not get any sound back.

**What it is.**
A model that works for one sensor, one season or one viscosity often has to work for many.
The notebook adds the setting through a conditioning layer whose output starts at zero, so the model begins exactly as it was.
It compares three ways to let the setting in, and tests them on settings that were left out.

**The essence.** Add the knob so that it does nothing at first.

**Objectives.** By the end of the chapter you can:
- condition a trained model without disturbing it;
- choose between concatenating, modulating and generating weights;
- test a conditional model between and beyond its training settings.

**Key equations**
- Modulate: $\vect{h}' = \gvect{\gamma}(\vect{c}) \odot \vect{h} + \gvect{\beta}(\vect{c})$ for a setting $\vect{c}$
- Start as the identity: $\gvect{\gamma} = \vect{1}$ and $\gvect{\beta} = \vect{0}$ for every $\vect{c}$, with a readout whose weights are zero

| # | Tutorial | Key concepts | Status |
| --- | --- | --- | --- |
| 4.1 | Conditioning that starts as the identity | a zero readout, three conditioners, held-out settings | new, on `Conditioner`, `AffineModulation`, `HyperLinear`, `zero_readout` |

(mp-ch5)=
### 5 · Capstone: the background of an image

**ELI5.**
You are looking for a faint breath of fog on a window.
It's easy on clean glass and hard in front of a busy street.
So you first study the street without any fog, until you know every colour it can have.
Then, when you see a colour that the street never shows, you know that something is in front of it, and you can guess how thick it is.
And because you know the street so well, you can paint new streets and practise on them.

**What it is.**
A methane plume is a faint absorption on top of a scene that varies much more than the plume does.
The standard retrieval, the matched filter, describes that scene with one Gaussian.
The capstone learns the scene's real distribution from pixels without a plume, and puts it to two uses.
It draws new backgrounds, plants plumes of known size in them, and so gets a test with a known truth.
Then it asks, for each pixel, which amount of gas makes the pixel underneath look most like background.

**The essence.** Know the background well, and whatever doesn't belong to it stands out.

**Objectives.** By the end of the chapter you can:
- learn a background from a scene, and check simulated pixels against real ones;
- write a retrieval as a question about the background's density;
- compare it fairly with a matched filter, on size and on detection;
- say where the simple method still wins.

**Key equations**
- The scene, for bands with optical depth $\gvect{\tau}$ per unit of gas and an amount $\alpha$: $\vect{y} = \vect{b} \odot e^{-\alpha \gvect{\tau}}$, with the background $\vect{b} \sim p_b$
- Undo the gas and score what is left: $\log p(\vect{y} \mid \alpha) = \log p_b(\vect{y} \odot e^{\alpha \gvect{\tau}}) + \alpha \sum_{j} \tau_j$, where the last term is a Jacobian
- The matched filter, its special case for one Gaussian and a thin plume: $\hat{\alpha} = \frac{\vect{t}^\top \gmat{\Sigma}_b^{-1} (\vect{y} - \gvect{\mu}_b)}{\vect{t}^\top \gmat{\Sigma}_b^{-1} \vect{t}}$ with $\vect{t} = -\gvect{\mu}_b \odot \gvect{\tau}$

| # | Tutorial | Key concepts | Status |
| --- | --- | --- | --- |
| 5.1 | Learn it, simulate it, and retrieve the plume on top of it | a background from clear pixels, planted plumes, size against detection, one Gaussian per surface as the rival | new, on `RQSplineCoupling`, gauss-flows-models' `fit_gaussianization_flow`, radtrax's `MatchedFilter` |

**Note on 5.1.** A trial run used a made-up scene with three surfaces and six bands.

| | One Gaussian | One Gaussian per surface | Learned background |
| --- | --- | --- | --- |
| Simulated radiances below zero | 13% | not tested | 0.02% |
| Error in the size of a strong plume ($\alpha = 0.2$) | 0.159 | 0.072 | 0.056 |
| Weaker plumes found ($\alpha = 0.1$), at 1% false alarms | 28% | 41% | 11% |

Simulation was the clear gain.
Sizes improved too, though part of that came from using the exact absorption and not its linear form.
Detection of weak plumes got worse, and the notebook keeps that result, because it says which tool to use when.

(mp-ch6)=
### 6 · Capstone: learned priors for reduced-order data assimilation

**ELI5.**
You follow a dancer in a dark room, with a flash every few seconds.
If you only know which poses dancers take, you can rule out silly guesses, but you don't know which pose comes next.
If you know how one pose leads to another, every flash also tells you about the moments between.
Knowing the steps is worth more than knowing the poses.

**What it is.**
Data assimilation combines a forecast with observations, and a large state is often reduced to a few patterns to make that affordable.
The prior on those few coefficients is nearly always Gaussian.
This capstone learns it from a long run of the model, in two ways.
The obvious way learns which states occur, and the first notebook shows why it disappoints and how to repair it.
The better way learns how one state leads to the next, and the variational method and the ensemble filter can both use it.

**The essence.** Learn the step, not only the states.

**Objectives.** By the end of the chapter you can:
- reduce a state to a few coefficients, and say what the reduction costs;
- explain why the peak of a posterior under a learned prior can be a poor estimate, and why it moves with the coordinates;
- learn a step with the right amount of noise, and use it in both methods;
- compare fairly with a linear step and with a Gaussian prior.

**Key equations**
- Reduce: $\vect{x} = \gvect{\mu}_x + \gmat{\Phi} \vect{z}$, with a few columns in $\gmat{\Phi}$
- A prior on the state, with $\vect{z} = g(\vect{u})$ and $\vect{u} \sim \mathcal{N}(\vect{0}, \mat{I})$: $\min_{\vect{u}} \frac{1}{2} {\Vert \vect{u} \Vert}^2 + \frac{1}{2} {\Vert \vect{y} - \mat{H} \gmat{\Phi} g(\vect{u}) \Vert}^2_{\gmat{\Sigma}_\varepsilon^{-1}}$ for centred data, which finds the peak in the coordinates $\vect{u}$
- The peak in the coordinates $\vect{z}$ is another point: its cost has $\log \lvert \det \mat{J}_g(\vect{u}) \rvert$ added
- The repair: report the average of $g(\vect{u})$ over the posterior, which is the same in both coordinates, and not a peak
- A prior on the step: $\vect{z}_t = \vect{m}(\vect{z}_{t-1}) + \gvect{\eta}_t$ with $\gvect{\eta}_t \sim \mathcal{N}(\vect{0}, \gmat{\Sigma}_\eta)$, and both $\vect{m}$ and $\gmat{\Sigma}_\eta$ learned from pairs
- In the variational method the $\gvect{\eta}_t$ are unknowns with cost $\frac{1}{2} \sum_t {\Vert \gvect{\eta}_t \Vert}^2_{\gmat{\Sigma}_\eta^{-1}}$, and in the filter each member draws its own

| # | Tutorial | Key concepts | Status |
| --- | --- | --- | --- |
| 6.1 | The variational method: a prior on the state, then on the step | a peak in an empty place, averages that fix it, a window with model error | new, on `RQSplineCoupling`, vardax's `ThreeDVar`, `WeakFourDVar` |
| 6.2 ⚒ | The ensemble filter: the same learned step, as the forecast | noise per member, spread against error, why warping the coordinates hurt | new, on filterax's `LatentETKF` |

**Note on chapter 6.** Trial runs measured the error in the state, where smaller is better.

| | Usual choice | Learned |
| --- | --- | --- |
| One analysis, a prior on the state, its peak in $\vect{u}$ | 0.69 | 0.82 |
| The same, averaged over the posterior | 0.69 | 0.65 |
| Filter in coordinates warped by that prior | 0.14 | 0.34 |
| Filter with a step, linear against learned | 2.71 | 2.33 |
| Weak-constraint 4DVar with a step, linear against learned | 2.48 | 2.06 |

The first three rows are a three-variable chaotic model, and 0.65 is as good as the true prior gets.
The last two rows keep five of the eight patterns of a larger one, and leaving out the other three costs 1.55 by itself.
The gain came from the learned average step: letting the noise depend on the state as well changed the error by 1% or less.

(mp-left-out)=
## What this page leaves out

- **Taught in the main series, [Make it Gaussian](tutorials.md):** how each map is built and trained, densities, information measures, missing data and simulation-based inference.
- **Taught in the [Gaussian-process series](https://jejjohnson.github.io/pyrox/tutorials/):** centred and whitened Gaussian processes, and priors on their hyperparameters.
- **Taught in the [vardax docs](https://jejjohnson.github.io/vardax/reduced-order/):** the reduced methods themselves, with Gaussian priors.
- **Not planned:** maps for discrete parameters, and optimisation on curved spaces without a map.

(mp-build-list)=
## What has to be built first

| For | What is missing | Where | Issue |
| --- | --- | --- | --- |
| 1.2 | maps for ordered values, directions and rotations | gauss_flows | [gauss_flows#302](https://github.com/jejjohnson/gauss_flows/issues/302) |
| 2.2 | a flow guide that samples in closed form and can rescale its output | pyrox | [pyrox#592](https://github.com/jejjohnson/pyrox/issues/592) |
| 2.3 | NeuTra on top of that guide | pyrox | [pyrox#593](https://github.com/jejjohnson/pyrox/issues/593) |
| 6.2 | noise added to each member after the forecast | filterax | [filterax#253](https://github.com/jejjohnson/filterax/issues/253) |
