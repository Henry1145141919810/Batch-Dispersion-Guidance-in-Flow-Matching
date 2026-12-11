# Paper

**BDG: Batch-Dispersion Guidance for Property-Band Generation**, Bobo Li and Henry Huang. Preprint, 2026.

[PDF](main.pdf) · [LaTeX source](main.tex)

## What it reports

- **Base model.** Our flow-matching model beats our matched VP-diffusion model on molecular
  stability (39.7% vs 28.8%) and validity (75.6% vs 66.2%), so flow matching is carried forward.
- **Guidance.** Plug-in guidance raises dipole and gap coverage on both of our models, at a
  cost in stability.
- **BDG on molecules.** The contracting setpoint raises mean coverage over plug-in by 0.45 to
  1.52 points in all six flow/property comparisons. None clears the pre-registered threshold.
  The setpoint moves the decoded spread in both directions, past unguided at `tau_m = 1.5`.
- **BDG on DNA.** With guidance from `t >= 0.3`, BDG gains +7.08 points on GC and loses 4.88 on
  CpG. The sign follows the setpoint: BDG contracts only a batch wider than `tau`, and plug-in
  already leaves CpG inside it. The `tau_m = 0.25` recovery on CpG is exploratory. The
  pre-registered `t >= 0.5` window is reported in the appendix.

## How it is built

The tables between `% BEGIN DATA` and `% END DATA` markers in `main.tex` are generated from the
result cells by `tools/build_results.py`; edit them through the script, never by hand.

```bash
python paper/tools/build_results.py --check   # read-only: 23 tables and 1,073 source hashes
python paper/tools/build_results.py           # regenerate table blocks, figures and the manifest
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

`results_manifest.json` records the sha256 of every source cell, the seed-level measurements and
the comparison statistics. `tools/distributions.py` rebuilds the property-distribution figure
from the local QM9 and DeepFlyBrain data, and `figs/make_mechanism.py` draws the mechanism
figure.
