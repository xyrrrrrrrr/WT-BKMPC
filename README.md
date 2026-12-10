# WT-BKMPC

Code, figure-generation scripts, and archived measurements for Wasserstein tube-based bilinear Koopman MPC. Per request, the paper TeX, bibliography, and complete manuscript PDF are not included in this code repository.

## Contents

- `sim/common/` provides identification, uncertainty calibration, feedback synthesis, tube propagation, control, and verification.
- `sim/bench1_2d/` and `sim/bench2_unicycle/` define the nonlinear oscillator and cruise-shifted unicycle benchmarks.
- `sim/figures/` contains figure-generation code and exported plots. `fig/` contains the figure assets used by the manuscript source.
- `sim/results/` contains archived measurements and verification data referenced by the plotting and analysis scripts. Historical Duffing and pendulum-preflight experiments are excluded from this release.
- `sim/requirements.txt` pins the Python dependencies.

## Setup

Use Python 3.12 and install dependencies with `python -m pip install -r sim/requirements.txt`.

Historical experiment and verification workflows are documented in [`sim/README.md`](sim/README.md). Running those commands may launch simulations. The repository upload itself includes no new experimental runs.

## Scope

This release includes the code and archived data relevant to the oscillator and unicycle studies, plus the manuscript's standalone figure assets. Supplementary corridor-sweep outputs, local audits, temporary files, review documents, TeX source, bibliography, and the full paper PDF are not included.
