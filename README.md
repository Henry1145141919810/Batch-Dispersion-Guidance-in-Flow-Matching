# BDG: Batch-Dispersion Guidance for Property-Band Generation

**Bobo Li and Henry Huang** · University of Pennsylvania

[Manuscript](paper/main.pdf) · [Implementation](proj1/src/guidance.py) · [Reproduction guide](ONBOARDING.md) · [Experimental data index](docs/results/DATA_INDEX.md)

## Overview

Batch-Dispersion Guidance (BDG) is an inference-time guidance method for frozen generative models. The goal is to steer generated samples into a specified property band while controlling their quality and spread, without retraining the generator.

Standard plug-in guidance uses a single coefficient to couple target centering and contraction of the property distribution. BDG adjusts the coefficient on batch-centered deviations using the discrepancy between the current endpoint-property variance and a prescribed variance setpoint. It retains the coefficient on target centering.

For endpoint property estimates $F_i$, batch mean $\bar F$, sample variance $V_b$, target $y$, variance setpoint $\tau^2$ and gain $\eta$, the BDG guidance numerator is

$$
 n_i=(y-\bar F)-\left(1+\eta\frac{V_b-\tau^2}{\tau^2}\right)(F_i-\bar F).
$$

At zero gain, BDG reduces to plug-in guidance. Depending on the batch variance and gain, the deviation term can strengthen contraction, weaken it, or reverse its sign. This is a control rule rather than a guarantee of the terminal property distribution.

## Experiments

The study evaluates guidance in two distinct state spaces:

| Domain | Representation | Target properties |
| --- | --- | --- |
| QM9 molecules | Three-dimensional atom coordinates and atom features | Dipole moment, polarizability, HOMO–LUMO gap |
| DeepFlyBrain DNA | 500-base sequences on the probability simplex | GC and CpG content |

The manuscript compares frozen flow-matching backbones, plug-in guidance, uncertainty-based guidance variants, and a batch-dispersion controller. A 612-cell molecular ablation investigates guidance strength, controller gain, and variance setpoint.

### Selected findings

The manuscript reports the following results under its stated evaluation protocols:

- Across two molecular flow backbones and three properties, the contracting BDG configuration increased mean decoded band coverage by 0.45–1.52 percentage points over plug-in guidance. These gains did not clear the pre-registered significance threshold.
- The molecular ablations demonstrate adjustment of property dispersion in both directions as the setpoint changes. They do not establish a guarantee on final dispersion.
- In the DNA experiment with guidance from `t >= 0.3`, BDG increased GC band coverage by 7.08 percentage points and decreased CpG band coverage by 4.88 points relative to plug-in guidance at the reported setting. A tighter, exploratory CpG setpoint recovered a positive gain; it is not a pre-registered headline result.

See the [manuscript](paper/main.pdf) for the precise configurations, quality tradeoffs, uncertainty estimates, limitations, and baseline definitions. The research manuscript is not presented here as a peer-reviewed publication.

## Getting started

Clone the repository and set up the Python environment:

```bash
git clone https://github.com/Henry1145141919810/Batch-Dispersion-Guidance-in-Flow-Matching.git
cd Batch-Dispersion-Guidance-in-Flow-Matching
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Choose a PyTorch wheel compatible with your hardware and CUDA driver; see [requirements.txt](requirements.txt) and the [setup guide](ONBOARDING.md) for details. On Windows, activate the environment with the appropriate `.venv\Scripts\activate` command.

Prepare the molecular dataset and run the guidance checks:

```bash
python proj1/scripts/download_qm9.py
python proj1/scripts/prepare_qm9.py
python proj1/tests/test_bdg.py
python proj1/tests/test_v2_arms.py
python proj1/tests/test_arms_exact.py
```

Run a small preflight before launching an experiment sweep:

```bash
python proj1/scripts/guidance_sweep.py --stage v2 --props mu --preflight
```

The BDG test includes a closed-form fixture and checks involving the trained generator when its weights are available. See [ONBOARDING.md](ONBOARDING.md), [weights/README.md](weights/README.md), and the [transfer protocol](docs/protocol/TRANSFER_EXPERIMENT_PLAN.md) for checkpoint acquisition, additional backbones, and full reproduction instructions.

## Code organization

| Path | Contents |
| --- | --- |
| [`proj1/src/guidance.py`](proj1/src/guidance.py) | Guidance fields and BDG implementation |
| [`proj1/src/sampling.py`](proj1/src/sampling.py) | Sampling and integration |
| [`proj1/src/evaluation.py`](proj1/src/evaluation.py) | Evaluation utilities |
| [`proj1/scripts/`](proj1/scripts/) | Training, benchmark drivers, and experiment sweeps |
| [`proj1/m2/`](proj1/m2/) | DNA flow model, guidance, and evaluation |
| [`proj1/tests/`](proj1/tests/) | Analytic, numerical, and integration checks |
| [`docs/`](docs/) | Methods, evaluation protocols, and research records |
| [`results/`](results/) | Experiment-level measurements |
| [`paper/`](paper/) | Manuscript and table/figure generation |
| [`weights/`](weights/) | Model checkpoint documentation and available artifacts |

The `proj1/` directory name is retained for compatibility with the existing imports, scripts, and experiment records.

## Reproducibility and provenance

- [BDG method notes](docs/methods/BDG_HANDOFF.md)
- [Experimental data index](docs/results/DATA_INDEX.md)
- [Molecular evaluation protocol](docs/protocol/FULL_RUN_V3_PROTOCOL.md)
- [DNA evaluation protocol](docs/protocol/MODALITY2_V3_PROTOCOL.md)
- [Third-party code and model provenance](audit/fa_fb_search/PROVENANCE.md)
- [Original development and reproduction documentation](https://github.com/Henry1145141919810/Batch-Dispersion-Guidance-in-Flow-Matching/blob/3b27e9b8011abc676965570ca7deba1e0181078c/README.md)

The repository includes both original implementations and third-party components. Borrowed code and weights are attributed in the provenance record and remain subject to their respective terms. Historical, negative, and exploratory results should be interpreted according to their original protocols rather than treated as interchangeable with the final reported comparisons.

## Credits and status

The manuscript lists Bobo Li and Henry Huang as authors. This work originated in a Fall 2026 CIS 6270 research project with Bobo Li, Henry Huang, Idea Idehpour, and Haimo Fang. We retain this provenance and the original development history.

This is research software. Consult the repository maintainers about reuse and licensing of first-party code; third-party components have their own applicable terms.
