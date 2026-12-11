<h1 align="center">BDG: Batch-Dispersion Guidance<br>for Property-Band Generation</h1>

<div align="center">

**Bobo Li** · **Henry Huang**

University of Pennsylvania

[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b?style=flat&logo=adobeacrobatreader&logoColor=white)](paper/main.pdf)
[![Weights](https://img.shields.io/badge/Weights-v1.0-2ea44f?style=flat&logo=github)](https://github.com/Henry1145141919810/Batch-Dispersion-Guidance-in-Flow-Matching/releases/tag/v1.0)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=flat)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat&logo=pytorch&logoColor=white)

</div>

## TL;DR

Gradient guidance uses one strength for two jobs: pulling a batch toward the target and
shrinking its spread. **BDG separates them.** It keeps plug-in guidance's centering term and
sets the *deviation* gain from the batch's own property variance relative to a requested
setpoint, so one dial decides whether guidance contracts, holds or widens the batch. It costs
the same number of neural calls as plug-in guidance and needs no retraining.

<p align="center">
  <img src="assets/overview.png" width="100%" alt="BDG pipeline on QM9 molecules and on DNA enhancers">
</p>

## Method

For a batch of $B$ samples at time $t$, each with endpoint estimate $\hat x_1^{(i)}$ and guide
prediction $F_i = f_A(\hat x_1^{(i)})$, BDG forms the batch mean $\bar F$, the batch variance
$V_b$, and the normalized error $e = (V_b - \tau^2)/\tau^2$ against a variance setpoint
$\tau^2 = (\tau_m s)^2$. Plug-in guidance pushes each sample with numerator $y - F_i$; BDG replaces it by

$$
n_i \;=\; (y-\bar F) \;-\; w_{\mathrm{eff}}\,(F_i-\bar F),
\qquad w_{\mathrm{eff}} \;=\; 1+\eta\,e ,
$$

and the step for sample $i$ is the plug-in step with $n_i$ in place of $y - F_i$:
$C_i = \mathrm{clip}\big[\,w\,\tfrac{1-t}{\max(t,\varepsilon)}\,\tfrac{n_i}{s^2}\,\nabla F_i\,\big]$.

* **η = 0 is exactly plug-in guidance.** `bdg/tests/test_bdg.py` checks this bit for bit on the
  real generator.
* **$V_b > \tau^2$:** $w_{\mathrm{eff}} > 1$, so BDG contracts the batch harder than plug-in.
* **$V_b < \tau^2$:** $w_{\mathrm{eff}}$ falls and can change sign, so BDG widens a batch that
  plug-in would over-contract.
* The step is a per-sample scalar times plug-in's step. It needs no covariance matrix or inverse,
  so the same rule runs unchanged on 3D coordinates and on the probability simplex.

<p align="center">
  <img src="assets/mechanism.png" width="100%" alt="The sign mechanism, achieved spread against setpoint, and the measured deviation gain">
</p>
<p align="center"><sub>Mechanism illustration. Panels (b) and (c) come from an exploratory single-seed run (n = 256, η = 4), not from the paper's registered grid; the paper's version of panel (b) is Result 3 below.</sub></p>

The implementation is a single branch of `guidance_field` in
[`bdg/src/guidance.py`](bdg/src/guidance.py) (search for `BATCH-DISPERSION GUIDANCE`).

## Results

All numbers are from the paper: three seeds of 2,000 samples, q50 targets, 100 Euler steps.
IB is decoded in-band coverage (percent, mean ± seed sd). On our backends it is scored by an
evaluator $f_B$ trained on data disjoint from the guide $f_A$; EquiFM uses TFG's released
guide/evaluator pair, so its coverage is not comparable across backends.

### 1. Flow matching beats our matched diffusion model

Unguided QM9. Our two models share data, architecture and the 1,500-epoch budget; checkpoint selection differs (FM: final EMA, VP: best validation at epoch 1475). The borrowed rows are context, not a matched comparison:

| Generator | Mol. stable ↑ | Valid ↑ | Unique ↑ |
|---|---|---|---|
| **Flow matching (ours)** | **39.7 ± 0.6** | **75.6 ± 1.1** | 99.8 |
| VP diffusion (ours) | 28.8 ± 1.3 | 66.2 ± 0.7 | 99.9 |
| EquiFM (borrowed, flow) | 86.2 ± 0.3 | 93.8 ± 0.6 | 99.7 |
| EDMsecond (borrowed, diffusion) | 67.2 ± 1.3 | 86.0 ± 1.3 | 99.8 |

We carry flow matching forward. Plug-in guidance on it raises dipole coverage by 2.75 points.

### 2. BDG against plug-in and recent guidance methods (our FM, w = 1)

| Method | IB μ ↑ | IB α ↑ | IB gap ↑ | Mol. stable (μ / α / gap) ↑ | Distinct-valid ↑ |
|---|---|---|---|---|---|
| Unguided | 7.8 ± 0.1 | 5.0 ± 0.3 | 10.3 ± 1.0 | 39.7 / 39.7 / 39.7 | 75.5 |
| Plug-in (η = 0) | 10.6 ± 0.4 | 6.1 ± 0.3 | 12.6 ± 0.7 | 35.6 / 37.2 / 33.6 | 72.4 |
| TMPD-inspired | 9.0 ± 0.6 | 6.1 ± 0.4 | 11.6 ± 0.9 | 38.4 / 38.9 / 37.3 | 74.7 |
| LGD-MC | 9.6 ± 0.8 | 5.2 ± 0.4 | 10.8 ± 0.7 | 39.9 / 39.2 / 39.5 | 75.4 |
| TFG | 28.8 ± 1.6 | 10.5 ± 0.3 | 27.5 ± 0.3 | 24.5 / 26.8 / 14.4 | 62.7 |
| **BDG, τ<sub>m</sub> = 0.5** | **11.2 ± 1.1** | **7.0 ± 0.5** | **14.2 ± 0.8** | 35.1 / 36.4 / 30.0 | 71.2 |
| BDG, τ<sub>m</sub> = 1 | 8.9 ± 0.2 | 5.6 ± 0.5 | 10.6 ± 0.2 | 40.5 / 37.9 / 37.6 | 76.3 |

Across two flow backbones (ours and EquiFM) and three properties, contracting BDG raises mean
coverage over plug-in by **0.45 to 1.52 points in all six comparisons** and lowers mean absolute
target error in every one, at plug-in's neural cost. **None of the six gains clears our
pre-registered significance threshold** ($|z| \ge 2.99$). TFG reaches the highest coverage but
loses 12.9 to 25.3 points of molecular stability relative to unguided.

### 3. The setpoint controls the spread, in both directions

<p align="center">
  <img src="assets/results.png" width="100%" alt="Decoded spread against setpoint on QM9, and DNA coverage difference against plug-in">
</p>

A 612-cell ablation varies gain η, setpoint τ<sub>m</sub> and strength w. At η = 8 and w = 1 the
achieved spread rises monotonically with the setpoint on all three properties and both backbones
(a); coverage is not monotone in the gain everywhere, especially at w = 4. The
deviation gain changes sign about the setpoint, so the same rule tightens a wide batch and
loosens an over-contracted one.

<details>
<summary>Ablation heatmap: coverage change against the zero-gain control (our FM)</summary>
<p align="center"><img src="assets/ablation.png" width="85%" alt="Decoded IB minus zero-gain control over eta and tau_m"></p>
</details>

### 4. Transfer to regulatory DNA depends on the property

DeepFlyBrain enhancers, 500 bp on the probability simplex, w = 4, guidance from t ≥ 0.3:

| Method | GC IB ↑ | CpG IB ↑ | 3-mer JSD ×10⁻⁴ ↓ (GC / CpG) | Hamming (GC / CpG) |
|---|---|---|---|---|
| Unguided | 14.0 ± 1.0 | 50.2 ± 1.6 | 4.53 / 4.53 | 0.7456 / 0.7456 |
| DPS-style plug-in | 30.3 ± 2.0 | **91.5 ± 0.5** | 3.64 / 4.37 | 0.7456 / 0.7455 |
| TMPD-inspired | 29.2 ± 2.1 | 91.4 ± 1.4 | 3.66 / 4.36 | 0.7455 / 0.7455 |
| LGD-MC | 30.0 ± 1.3 | 90.7 ± 0.6 | 3.61 / 4.02 | 0.7455 / 0.7454 |
| TFG-MC adaptation | 29.8 ± 1.8 | 85.1 ± 0.7 | 3.57 / 3.56 | 0.7455 / 0.7454 |
| **BDG, τ<sub>m</sub> = 0.5** | **37.3 ± 6.5** | 86.6 ± 0.9 | 4.24 / 3.94 | 0.7455 / 0.7455 |

BDG gains **+7.08 points on GC** but loses 4.88 on CpG, and the sign rule explains both. Plug-in
leaves the GC batch wider than the setpoint, so BDG contracts it. On CpG, plug-in already
contracts past the tightest setpoint in the registered grid, so BDG relaxes it. An exploratory
setpoint inside that spread (τ<sub>m</sub> = 0.25) recovers a 2.28-point CpG gain, as the rule predicts,
at a higher 3-mer JSD (5.96 vs 4.37). The GC gain also costs JSD (4.24 vs 3.64); coverage alone is
not a quality ranking. Hamming diversity stays near 0.7456 and is not evidence of functional
diversity.

## Getting started

### Install

```bash
git clone https://github.com/Henry1145141919810/Batch-Dispersion-Guidance-in-Flow-Matching.git
cd Batch-Dispersion-Guidance-in-Flow-Matching
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

For a GPU, install the CUDA build of PyTorch from [pytorch.org](https://pytorch.org) before
installing the requirements.

### Data and weights

```bash
python bdg/scripts/download_qm9.py      # QM9 (DeepChem / MoleculeNet packaging), then verify hashes
python bdg/scripts/prepare_qm9.py       # builds data/qm9.pt with the seeded four-way split
python bdg/scripts/download_weights.py  # checkpoints from the v1.0 release, md5-verified

# only for the borrowed backends (--backend equifm / edm) and their tests
python bdg/scripts/fetch_equifm_assets.py
python bdg/scripts/fetch_tfg_assets.py
```

| Checkpoint | Size | Used for |
|---|---|---|
| `weights/fm_ema.pt` | 14.4 MB | QM9 flow-matching generator |
| `weights/diff_ema.pt` | 14.4 MB | QM9 VP-diffusion generator |
| `weights/f_{A,B}_{mu,alpha,gap}.pt` | 1.7 MB each | guides (`f_A`) and held-out evaluators (`f_B`) |
| `bdg/dna/bundle/fm_m2_dfb500.pt` | 3.9 MB | DNA simplex flow-matching generator |
| `bdg/dna/bundle/dfb500.npz` | 11.5 MB | DeepFlyBrain 500 bp train / val / test split |
| `bdg/dna/enhancer_gate.pt` | 0.3 MB | DNA enhancer-activity gate (diagnostic only) |

See [`weights/README.md`](weights/README.md) for provenance, epochs and md5 values, and
[`third_party/README.md`](third_party/README.md) for the borrowed EquiFM, EDMsecond and TFG assets.

### Check the install

```bash
python bdg/tests/test_bdg.py         # BDG gates: eta = 0 is bit-identical to plug-in, and more
python bdg/tests/test_arms_exact.py  # closed-form checks for every guidance arm
```

Each of the 25 test scripts under `bdg/tests/` and `bdg/dna/` prints `ALL PASS` (or a pass
count) and exits nonzero on any failure. `test_equifm_backend.py` and `test_transfer_backend.py`
need the borrowed assets from the two fetch scripts above.

### Run guidance

```bash
# one quick pass over all 7 arms on our FM, dipole moment: checks wiring, writes nothing
python bdg/scripts/transfer_sweep.py --stage v3 --backend fm --props mu --seed 20261001 --preflight

# the paper's headline cells and the 612-cell ablation
# (backends: fm, equifm, edm, vp; seeds: 20261001, 20261002, 20261003)
python bdg/scripts/transfer_sweep.py --stage v3    --backend fm --seed 20261001 --n 2000
python bdg/scripts/transfer_sweep.py --stage v3abl --backend fm --seed 20261001 --n 2000

# DNA: the registered t >= 0.5 grid, and one BDG cell of the t >= 0.3 window
python bdg/dna/run_sweep.py --stage m2 --w 4
python bdg/dna/m2_sweep.py --prop gc --arm bdg --variant e4t0.5 --w 4 --t-min 0.3 --stage m2win
```

Every run writes one JSON file per cell under `results/`, resumes where it stopped, and records
the md5 of the generator checkpoint it loaded. To run the grids as SLURM arrays, see
[`bdg/cluster/`](bdg/cluster/).

## Reproducing the paper

```bash
python paper/tools/build_results.py --check   # verify every table in paper/main.tex against results/
python paper/tools/build_results.py           # regenerate the table blocks, figures and manifest
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Every result cell behind the paper ships in [`results/`](results/). `--check` re-derives the 23
inline tables from them, compares the sha256 of the 1,073 headline, ablation and DNA cells with
[`paper/results_manifest.json`](paper/results_manifest.json) (the five exploratory setpoint-probe
cells are read but not hashed), and re-asserts the headline claims.
The pre-registered protocols are in [`docs/protocol/`](docs/protocol/), and
[`results/README.md`](results/README.md) maps every results folder to the table it feeds.

## Repository layout

```
bdg/
├── src/          guidance fields (BDG and baselines), samplers, EGNN models, evaluation
├── scripts/      data preparation, training, guidance sweeps, table builders
├── dna/          DeepFlyBrain DNA experiment: simplex flow matching, guidance, evaluation
├── tests/        closed-form and integration gates
├── cluster/      SLURM array jobs for the headline and VP runs
└── checkpoints/  predictor training histories
paper/            manuscript source, figures and the table and figure builder
results/          one JSON per experiment cell (index in results/README.md)
docs/protocol/    pre-registered evaluation protocols
weights/          checkpoint manifest (files are in the v1.0 release)
third_party/      vendored TFG and EDM code, with licenses
assets/           figures for this README
```

## Citation

```bibtex
@misc{li2026bdg,
  title  = {{BDG}: Batch-Dispersion Guidance for Property-Band Generation},
  author = {Li, Bobo and Huang, Henry},
  year   = {2026},
  note   = {Preprint},
  url    = {https://github.com/Henry1145141919810/Batch-Dispersion-Guidance-in-Flow-Matching}
}
```

## Acknowledgements

We build on [EDM](https://github.com/ehoogeboom/e3_diffusion_for_molecules),
[TFG](https://github.com/YWolfeee/Training-Free-Guidance),
[EquiFM](https://github.com/GenSI-THUAIR/MolFM) (checkpoint via
[OC-Flow](https://github.com/WangLuran/Guided-Flow-Matching-with-Optimal-Control)), the
[DeepFlyBrain](https://zenodo.org/record/5153337) enhancer model, and QM9 as packaged by
DeepChem / MoleculeNet. See [`third_party/README.md`](third_party/README.md) for what is
vendored and under which license.

## License

Code is released under the [MIT License](LICENSE). Files under `third_party/` keep their
upstream licenses.
