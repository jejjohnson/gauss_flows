# Changelog

## [0.2.1](https://github.com/jejjohnson/gauss_flows/compare/gauss-flows-maps-v0.2.0...gauss-flows-maps-v0.2.1) (2026-12-01)


### Features

* **maps:** conditioners move in from geonnax, with no behaviour change ([#200](https://github.com/jejjohnson/gauss_flows/issues/200)) ([b2bda65](https://github.com/jejjohnson/gauss_flows/commit/b2bda65e4762bab984065f8047f11b47a9c5a037))
* **maps:** monotone_inverse and Chandrupatla in gauss_flows_maps.monotone ([#198](https://github.com/jejjohnson/gauss_flows/issues/198)) ([7d90e0b](https://github.com/jejjohnson/gauss_flows/commit/7d90e0b381c21b48a148663b4de576ac612e9f93)), closes [#166](https://github.com/jejjohnson/gauss_flows/issues/166)
* **maps:** reparametrisation maps in gauss_flows_maps.reparam ([ee4f9f1](https://github.com/jejjohnson/gauss_flows/commit/ee4f9f1ba8fa7ee4593f2755145ffc025010b5d7))


### Bug Fixes

* **maps:** the generated layer of HyperLinear starts at its target's initial variance ([db56722](https://github.com/jejjohnson/gauss_flows/commit/db567228a7293b0821e7a369dd64405ca30a72d5))

## [0.2.0](https://github.com/jejjohnson/gauss_flows/compare/gauss-flows-maps-v0.1.9...gauss-flows-maps-v0.2.0) (2026-12-01)


### ⚠ BREAKING CHANGES

* gauss_flows is split into two packages: every public name moves from `gauss_flows` to a module of `gauss_flows_maps` (bijections, surjections, conditioning, sphere) or `gauss_flows_models` (flows, filters, distributions, inference, info_theory); [#195](https://github.com/jejjohnson/gauss_flows/pull/195) lists where each name went.
* gauss_flows.NumpyroBase is now pyrox_flows.NumpyroBase, gauss_flows.FlowDist is now pyrox_flows.flow_to_numpyro, and gauss_flows.FlowGuide is now pyrox_flows.FlowGuide.

### Build System

* gauss_flows becomes a uv workspace of gauss-flows-maps and gauss-flows-models ([#195](https://github.com/jejjohnson/gauss_flows/issues/195)) ([a9b5e06](https://github.com/jejjohnson/gauss_flows/commit/a9b5e063ca2b5fbcc5f9925f4d1845e5681e0b86))

## Changelog
