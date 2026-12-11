<h1 align="center">BDG: Batch-Dispersion Guidance<br>for Property-Band Generation</h1>

<p align="center">
  <b>Bobo Li</b> · <b>Henry Huang</b><br>
  University of Pennsylvania
</p>

<p align="center">
  <a href="paper/main.pdf"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b?style=flat&logo=adobeacrobatreader&logoColor=white" alt="Paper"></a>
  <a href="https://github.com/Henry1145141919810/Batch-Dispersion-Guidance-in-Flow-Matching/releases/tag/v1.0"><img src="https://img.shields.io/badge/Weights-v1.0-2ea44f?style=flat&logo=github" alt="Weights"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue?style=flat" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat&logo=pytorch&logoColor=white" alt="PyTorch 2.x">
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/overview_dark.png">
    <img src="assets/overview.png" width="100%" alt="BDG pipeline: a frozen flow model and a frozen guide feed a batch-dispersion controller; three panels contrast plug-in guidance with BDG contracting or widening the batch toward a variance setpoint">
  </picture>
</p>

Gradient guidance uses **one strength for two jobs**: pulling a batch toward the target and
shrinking its spread. **BDG separates them.** It keeps plug-in guidance's centering term and sets
the spread term's gain from the batch's own property variance, relative to a setpoint you
choose. The result is a drop-in rule for frozen flow-matching models with the same neural cost
as plug-in guidance, no retraining, and one form for 3D molecules and DNA sequences.

## Highlights

- **Coverage.** Contracting BDG raises mean band coverage over plug-in guidance in all six
  molecular settings (two backbones × three QM9 properties), by 0.45 to 1.52 points, and lowers
  target error in each. None of the six gains clears our pre-registered significance threshold.
- **Control.** The setpoint moves the achieved spread in both directions. At η = 8, w = 1 it
  rises monotonically with the setpoint on every property and backbone; coverage is not
  monotone in the gain everywhere, especially at w = 4.
- **Transfer.** On regulatory DNA the same rule gains +7.08 points on GC in an exploratory
  t ≥ 0.3 window (descriptive; paired sd 4.53 over three seeds). On CpG it loses 4.88
  because plug-in already over-contracts, and a tighter, exploratory setpoint recovers +2.28,
  as the sign rule predicts. Both gains cost some k-mer fidelity.
- **Base model.** Our flow-matching model beats our matched VP-diffusion model on molecular
  stability, 39.7% vs 28.8%.

## Method

For a batch with guide predictions $F_i = f_A(\hat x_1^{(i)})$, BDG computes the batch mean
$\bar F$, the batch variance $V_b$ and the error $e = (V_b-\tau^2)/\tau^2$ against a variance
setpoint $\tau^2 = (\tau_m s)^2$, where $s$ is the property's standard deviation on a calibration
pool and $\tau_m$ is the setpoint multiplier. It then replaces plug-in's numerator $y - F_i$ with

$$
n_i \;=\; (y-\bar F) \;-\; w_{\mathrm{eff}}\,(F_i-\bar F),
\qquad w_{\mathrm{eff}} \;=\; 1+\eta\,e .
$$

- **η = 0 is exactly plug-in guidance**; `bdg/tests/test_bdg.py` checks it bit for bit.
- **$V_b > \tau^2$ contracts harder; $V_b < \tau^2$ relaxes**, and $w_{\mathrm{eff}} < 0$
  widens the batch.
- The step is plug-in's step with $n_i$ in place of $y - F_i$, so it needs no covariance
  matrix and runs unchanged on coordinates and on the simplex. Implementation:
  [`bdg/src/guidance.py`](bdg/src/guidance.py) (search `BATCH-DISPERSION GUIDANCE`).

## Results

<p align="center">
  <img src="assets/results.png" width="100%" alt="Decoded spread against setpoint on QM9, and DNA coverage against plug-in">
</p>

**(a)** On QM9 the setpoint moves the decoded spread through the unguided level on both flow
backbones (η = 8, w = 1). **(b)** On DNA the sign of BDG's coverage gain over plug-in follows the
setpoint (η = 4). Three seeds of 2,000 samples each.

<details open>
<summary><b>BDG against plug-in and recent guidance methods</b> (QM9, our flow-matching model, w = 1, BDG η = 4)</summary>

<br>

| Method | IB μ ↑ | IB α ↑ | IB gap ↑ | Mol. stable (μ / α / gap) ↑ | Distinct-valid ↑ |
|---|---|---|---|---|---|
| Unguided | 7.8 ± 0.1 | 5.0 ± 0.3 | 10.3 ± 1.0 | 39.7 / 39.7 / 39.7 | 75.5 |
| Plug-in (η = 0) | 10.6 ± 0.4 | 6.1 ± 0.3 | 12.6 ± 0.7 | 35.6 / 37.2 / 33.6 | 72.4 |
| TMPD-inspired | 9.0 ± 0.6 | 6.1 ± 0.4 | 11.6 ± 0.9 | 38.4 / 38.9 / 37.3 | 74.7 |
| LGD-MC | 9.6 ± 0.8 | 5.2 ± 0.4 | 10.8 ± 0.7 | 39.9 / 39.2 / 39.5 | 75.4 |
| TFG | **28.8 ± 1.6** | **10.5 ± 0.3** | **27.5 ± 0.3** | 24.5 / 26.8 / 14.4 | 62.7 |
| **BDG, τ<sub>m</sub> = 0.5** | 11.2 ± 1.1 | 7.0 ± 0.5 | 14.2 ± 0.8 | 35.1 / 36.4 / 30.0 | 71.2 |
| BDG, τ<sub>m</sub> = 1 | 8.9 ± 0.2 | 5.6 ± 0.5 | 10.6 ± 0.2 | 40.5 / 37.9 / 37.6 | 76.3 |

IB is decoded in-band coverage (percent, mean ± seed sd), scored by an evaluator $f_B$ trained on
data disjoint from the guide $f_A$; bold marks the best coverage. TFG reaches it but loses 12.9 to
25.3 points of molecular stability relative to unguided. BDG is second on all three properties.
</details>

<details>
<summary><b>Transfer to regulatory DNA</b> (DeepFlyBrain, w = 4, exploratory t ≥ 0.3 window; the registered window is t ≥ 0.5)</summary>

<br>

| Method | GC IB ↑ | CpG IB ↑ | 3-mer JSD ×10⁻⁴ ↓ (GC / CpG) | Hamming (GC / CpG) |
|---|---|---|---|---|
| Unguided | 14.0 ± 1.0 | 50.2 ± 1.6 | 4.53 / 4.53 | 0.7456 / 0.7456 |
| DPS-style plug-in | 30.3 ± 2.0 | **91.5 ± 0.5** | 3.64 / 4.37 | 0.7456 / 0.7455 |
| TMPD-inspired | 29.2 ± 2.1 | 91.4 ± 1.4 | 3.66 / 4.36 | 0.7455 / 0.7455 |
| LGD-MC | 30.0 ± 1.3 | 90.7 ± 0.6 | 3.61 / 4.02 | 0.7455 / 0.7454 |
| TFG-MC adaptation | 29.8 ± 1.8 | 85.1 ± 0.7 | 3.57 / 3.56 | 0.7455 / 0.7454 |
| **BDG, τ<sub>m</sub> = 0.5** | **37.3 ± 6.5** | 86.6 ± 0.9 | 4.24 / 3.94 | 0.7455 / 0.7455 |

BDG contracts only a batch wider than the setpoint. Plug-in leaves GC wider than it, so BDG
tightens GC; on CpG plug-in is already inside it, so BDG relaxes. The exploratory τ<sub>m</sub> = 0.25
recovers +2.28 points on CpG at a higher 3-mer JSD (5.96 vs 4.37). Coverage alone is not a quality
ranking, and Hamming diversity stays near 0.7456, so it is not evidence of functional diversity.
</details>

<details>
<summary><b>Flow matching vs diffusion</b> (unguided QM9)</summary>

<br>

| Generator | Mol. stable ↑ | Valid ↑ | Unique ↑ |
|---|---|---|---|
| Flow matching (ours) | 39.7 ± 0.6 | 75.6 ± 1.1 | 99.8 |
| VP diffusion (ours) | 28.8 ± 1.3 | 66.2 ± 0.7 | 99.9 |
| EquiFM (borrowed) | 86.2 ± 0.3 | 93.8 ± 0.6 | 99.7 |
| EDMsecond (borrowed) | 67.2 ± 1.3 | 86.0 ± 1.3 | 99.8 |

Our two models share data, architecture and the 1,500-epoch budget; checkpoint selection differs
(FM: final EMA, VP: best validation at epoch 1475). The borrowed rows are context, not a matched
comparison and are not ranked against ours.
</details>

<details>
<summary><b>Ablation:</b> coverage change against the zero-gain control over η and τ<sub>m</sub> (our flow-matching model)</summary>

<br>
<p align="center"><img src="assets/ablation.png" width="85%" alt="Decoded IB minus zero-gain control over eta and tau_m"></p>
</details>

## Quick start

```bash
git clone https://github.com/Henry1145141919810/Batch-Dispersion-Guidance-in-Flow-Matching.git
cd Batch-Dispersion-Guidance-in-Flow-Matching
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt                     # for a GPU, install CUDA PyTorch first

python bdg/scripts/download_qm9.py && python bdg/scripts/prepare_qm9.py   # QM9 + seeded splits
python bdg/scripts/download_weights.py                                    # v1.0 checkpoints, md5-checked

python bdg/tests/test_bdg.py                                              # eta = 0 equals plug-in, bit for bit
python bdg/scripts/transfer_sweep.py --stage v3 --backend fm --props mu --seed 20261001 --preflight
```

The preflight runs all seven arms (six guidance rules plus unguided) on a few molecules and writes nothing.

## Reproducing the paper

| What | Command |
|---|---|
| Headline cells (backends `fm`, `equifm`, `edm`, `vp`; seeds 20261001–3) | `python bdg/scripts/transfer_sweep.py --stage v3 --backend fm --seed 20261001 --n 2000` |
| 612-cell ablation | same, with `--stage v3abl` |
| DNA grid, and one cell of the t ≥ 0.3 window | `python bdg/dna/run_sweep.py --stage m2 --w 4`<br>`python bdg/dna/m2_sweep.py --prop gc --arm bdg --variant e4t0.5 --w 4 --t-min 0.3 --stage m2win` |
| Verify every paper table against the cells | `python paper/tools/build_results.py --check` |

Every result cell behind the paper ships in [`results/`](results/) as one JSON file per cell
([index](results/README.md)); `--check` re-derives the 23 generated tables from them. The borrowed backends
(`equifm`, `edm`) and their two tests also need `bdg/scripts/fetch_equifm_assets.py` and
`fetch_tfg_assets.py`. Checkpoints are described in [`weights/`](weights/README.md), the
pre-registered protocols are in [`docs/protocol/`](docs/protocol/), and SLURM array jobs are in
[`bdg/cluster/`](bdg/cluster/).

## Repository layout

```
bdg/src/        guidance fields (BDG and baselines), samplers, EGNN models, evaluation
bdg/scripts/    data preparation, training, guidance sweeps, table builders
bdg/dna/        DeepFlyBrain DNA experiment: simplex flow matching, guidance, evaluation
bdg/tests/      closed-form and integration gates
paper/          manuscript, figures, and the table and figure builder
results/        one JSON per experiment cell
third_party/    vendored TFG and EDM code, with licenses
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
[OC-Flow](https://github.com/WangLuran/Guided-Flow-Matching-with-Optimal-Control)),
[DeepFlyBrain](https://zenodo.org/record/5153337), and QM9 as packaged by DeepChem / MoleculeNet;
see [`third_party/`](third_party/README.md). Code is released under the [MIT License](LICENSE).
