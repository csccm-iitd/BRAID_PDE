<div align="center">

<h1>BRAID: Weaving Multiple Solution Branches<br>in Multi-Modal PDEs</h1>

**Sawan Kumar** &nbsp;·&nbsp; **Souvik Chakraborty**

Indian Institute of Technology Delhi

**AAAI 2027**

<p>
  <a href="https://csccm-iitd.github.io/BRAID_PDE/"><img src="https://img.shields.io/badge/Project-Page-1f6feb?style=flat&logo=githubpages&logoColor=white" alt="Project page"></a>
  <img src="https://img.shields.io/badge/arXiv-coming_soon-b31b1b?style=flat&logo=arxiv&logoColor=white" alt="arXiv: coming soon">
  <a href="https://csccm-iitd.github.io/BRAID_PDE/"><img src="https://img.shields.io/badge/Video-1_minute-e8590c?style=flat" alt="One-minute video"></a>
  <img src="https://img.shields.io/badge/AAAI-2027-6f42c1?style=flat" alt="AAAI 2027">
  <br>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2ea44f?style=flat" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?style=flat&logo=pytorch&logoColor=white" alt="PyTorch 2.0+">
</p>

<a href="https://csccm-iitd.github.io/BRAID_PDE/"><img src="docs/assets/braid_landscape.gif" width="80%" alt="Animation: the physics drawn as a landscape whose valleys are the solutions; standard PINN runs all roll into the same valley, while BRAID turns the landscape into a probability with one weighted peak per solution"></a>

<sub>From the one-minute video on the project page.</sub>

</div>

## Overview

Many nonlinear PDEs have several solutions at the same parameter: the two Bratu branches, the mirror states of Allen–Cahn, convection with different roll patterns. PINNs, neural operators and single-branch variational posteriors converge to one of them. **BRAID** finds them all at once:

- **Every branch, one model.** Amortised over the PDE parameter, one model returns every solution branch, each with a probability and an uncertainty band.
- **Physics only.** Trained from the PDE residual and boundary conditions, with no solution data. Reference solutions are used for evaluation only.
- **From 1D to 3D.** Bratu 1D and 2D, Allen–Cahn, and Rayleigh–Bénard convection in 2D and 3D.

## Method

<p align="center"><img src="docs/assets/schematic.png" width="100%" alt="BRAID schematic"></p>

How it works, with the theory and animations, is on the [project page](https://csccm-iitd.github.io/BRAID_PDE/).

## Installation

```bash
git clone https://github.com/csccm-iitd/BRAID_PDE.git
cd BRAID_PDE
pip install -e .            # Python >= 3.10, PyTorch >= 2.0
pip install -e ".[dev]"     # + pytest
pip install -e ".[viz]"     # + pyvista, for the 3D figures
```

The Rayleigh–Bénard reference solutions use [Dedalus](https://dedalus-project.org). Set `BRAID_DEDALUS` to the command that runs its Python (default `micromamba run -n dedalus python`).

## Quick start

Train one model on Bratu 1D, score it, refine it, and plot it:

```bash
# train: writes runs/bratu1d/bratu1d.pt and .json
python -m braid.cli configs/bratu1d.yaml seed=0 --out runs/bratu1d

# score: branches found, relative L2, coverage, NLL, CRPS
python scripts/summarize_runs.py runs/bratu1d

# refine with Newton and re-score
python scripts/evaluate_runs.py runs/bratu1d/bratu1d --refine

# plot the bifurcation diagram
python scripts/figures/bratu1d_bifurcation.py --run runs/bratu1d/bratu1d
```

Any config value can be overridden on the command line, e.g. `device=cuda:0 objective.beta=0.1`.

## Benchmarks

| Benchmark | Config | Parameter range | Target branches |
|---|---|---|---|
| Bratu 1D | [`bratu1d.yaml`](configs/bratu1d.yaml) | λ ∈ [1.5, 3] | lower, upper |
| Bratu 2D | [`bratu2d.yaml`](configs/bratu2d.yaml) | λ ∈ [3, 6.5] | lower, upper |
| Allen–Cahn 1D | [`allen_cahn1d.yaml`](configs/allen_cahn1d.yaml) | ε ∈ [0.005, 0.02] | the two mirror states ±u₁ |
| Rayleigh–Bénard 2D | [`rb2d.yaml`](configs/rb2d.yaml) | Ra ∈ [4500, 5500] | 1, 2 and 3 roll wavelengths |
| Rayleigh–Bénard 3D | [`rb3d.yaml`](configs/rb3d.yaml) | Ra ∈ [4500, 5500] | rolls along x, rolls along y, square cells |

The exact commands behind the paper's runs (five seeds; three for Rayleigh–Bénard 2D and 3D) are in [`runs/final/`](runs/final). How each reference solution is computed and checked is in [`references/README.md`](references/README.md).

<details>
<summary><b>Figures and animations</b></summary>
<br>

| Figure | Script |
|---|---|
| Gibbs target on the exact toy | `scripts/figures/gibbs_landscape.py` |
| Theory curves | `scripts/figures/theory_curves.py` |
| Bratu 1D bifurcation diagram | `scripts/figures/bratu1d_bifurcation.py --run <run>` |
| Bratu 2D fields | `scripts/figures/bratu2d_fields.py --run <run>` |
| Allen–Cahn branches | `scripts/figures/allen_cahn_branches.py --run <run>` |
| Rayleigh–Bénard 2D rolls | `scripts/figures/rb2d_rolls.py --run <run>` |
| Rayleigh–Bénard 3D patterns | `scripts/figures/rb3d_patterns.py --run <run>` |
| Training animation | `scripts/training_dynamics.py`, then `scripts/animations/training_emergence.py` |
| Other animations | `scripts/animations/` |

</details>

## Repository structure

```
braid/        model, physics, training, evaluation
configs/      one YAML file per benchmark
scripts/      figures, animations, reference solvers, scoring
references/   reference solutions (evaluation only)
runs/final/   commands for the paper's runs
tests/        unit and smoke tests (pytest -q)
docs/         project page
```

## Citation

If you find BRAID useful, please cite:

```bibtex
@inproceedings{kumar2027braid,
  title     = {BRAID: Weaving Multiple Solution Branches in Multi-Modal PDEs},
  author    = {Kumar, Sawan and Chakraborty, Souvik},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

Released under the [MIT License](LICENSE).
