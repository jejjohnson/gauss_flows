# Changelog

## [0.2.0](https://github.com/jejjohnson/gauss_flows/compare/gauss-flows-models-v0.1.9...gauss-flows-models-v0.2.0) (2026-12-01)


### ⚠ BREAKING CHANGES

* gauss_flows is split into two packages: every public name moves from `gauss_flows` to a module of `gauss_flows_maps` (bijections, surjections, conditioning, sphere) or `gauss_flows_models` (flows, filters, distributions, inference, info_theory); [#195](https://github.com/jejjohnson/gauss_flows/pull/195) lists where each name went.
* gauss_flows.NumpyroBase is now pyrox_flows.NumpyroBase, gauss_flows.FlowDist is now pyrox_flows.flow_to_numpyro, and gauss_flows.FlowGuide is now pyrox_flows.FlowGuide.

### Build System

* gauss_flows becomes a uv workspace of gauss-flows-maps and gauss-flows-models ([#195](https://github.com/jejjohnson/gauss_flows/issues/195)) ([a9b5e06](https://github.com/jejjohnson/gauss_flows/commit/a9b5e063ca2b5fbcc5f9925f4d1845e5681e0b86))

## Changelog
