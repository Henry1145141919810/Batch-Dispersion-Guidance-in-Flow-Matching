# Third-party code

Two upstream subtrees are vendored here **unmodified**, because the transfer experiments load
them at import time. Everything else we build on is fetched from its original source by a
pinned script rather than redistributed.

## `TFG/`: Training-Free Guidance

| | |
|---|---|
| paper | Ye et al., *TFG: Unified Training-Free Guidance for Diffusion Models*, NeurIPS 2024, [arXiv:2409.15761](https://arxiv.org/abs/2409.15761) |
| repository | <https://github.com/YWolfeee/Training-Free-Guidance> |
| commit | `f8d17f3ec2f0e7377dedf7b7bc62fad15f36cb77` |
| license | MIT, as stated in the upstream README |

| path | role here |
|---|---|
| `tasks/networks/egnn/EGNN.py` | `EGNN_dynamics_QM9`, the EDM generator backbone |
| `tasks/networks/egnn/energy.py` | the guide's `EGNN`, and the `polynomial_2` noise schedule that `bdg/src/external/edm_schedule.py` ports |
| `tf_predict_{mu,alpha,gap}/` | TFG's time-dependent property networks, used as the guide `f_A` on the borrowed backends |
| `evaluate_{mu,alpha,gap}/` | TFG's independent property classifiers, used as the evaluator `f_B` on the borrowed backends |

The checkpoints are TFG's released weights, unaltered. Their md5 values are pinned in
[`weights/tfg_manifest.json`](../weights/tfg_manifest.json) and checked by
`python bdg/scripts/fetch_tfg_assets.py --verify`. The EDMsecond base generator is **not**
vendored; `fetch_tfg_assets.py` downloads it into `weights/EDMsecond/`.

## `OC-Flow/`: EDM property-prediction code

| | |
|---|---|
| path taken from | <https://github.com/WangLuran/Guided-Flow-Matching-with-Optimal-Control> at `ca218ba616f7e3a58a05924fdb547bd579b3c900` |
| original source | EDM, <https://github.com/ehoogeboom/e3_diffusion_for_molecules> (Hoogeboom, Satorras, Vignac and Welling, ICML 2022) |
| license | MIT; see [`OC-Flow/LICENSE-EDM`](OC-Flow/LICENSE-EDM) |

The Python files kept here (`qm9/dataset.py`, `qm9/property_prediction/main_qm9_prop.py`,
`models_property.py` and `models/gcl.py`) are byte-identical to the same files in EDM, so EDM's
MIT license applies. They define the `EGNN` classifier that TFG's `evaluate_*` checkpoints load
into. The directory keeps its OC-Flow path because the loader was written against it.

## Fetched, not vendored

| asset | fetched by |
|---|---|
| EDMsecond weights | `bdg/scripts/fetch_tfg_assets.py` |
| EquiFM weights and code (into `third_party/equifm/`, git-ignored) | `bdg/scripts/fetch_equifm_assets.py` |
| DeepFlyBrain model, [zenodo.org/record/5153337](https://zenodo.org/record/5153337) | `bdg/dna/deepflybrain.py` |
| QM9 (DeepChem / MoleculeNet packaging) | `bdg/scripts/download_qm9.py` |

If you are an upstream author and want a file removed, please open an issue.
