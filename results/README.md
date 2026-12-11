# Results

Every experiment cell is one JSON file holding the full metric block, its configuration, and
the checkpoint fingerprints (md5) that produced it. Cells are never edited by hand: to change
one, re-run it. Personal absolute paths inside the provenance fields were rewritten to
repository-relative paths; no measured value was changed.

## What the paper uses

### Molecules (QM9): the canonical run

| | |
|---|---|
| cells | `v3/<backend>/v3/n2000/seed{20261001,20261002,20261003}/tr__*.json` |
| headline | 162 cells: 63 `fm` + 63 `equifm` + 18 `edm` + 18 `vp` |
| ablation | 612 cells: `v3/{fm,equifm}/v3abl/n2000/seed*/`, w ∈ {1, 4} |
| protocol | [`docs/protocol/FULL_RUN_V3_PROTOCOL.md`](../docs/protocol/FULL_RUN_V3_PROTOCOL.md), [`ABLATION_V3_PROTOCOL.md`](../docs/protocol/ABLATION_V3_PROTOCOL.md) |
| fixed settings | n = 2000 in 4 batches of 500, q50 target, w = 1, guidance for t ≥ 0.5, 100 Euler steps, clip 1.0, δ = 2 × MAE_cal(f_B) |
| integrity check | `python bdg/scripts/v3_sanity.py` |

| backend | generator | ours? | property pair (guide, evaluator) | arms |
|---|---|---|---|---|
| `fm` | flow-matching EGNN | yes | ours | all 7 |
| `vp` | VP-diffusion EGNN | yes | ours | unguided, plug-in |
| `edm` | EDMsecond, released with TFG | borrowed | ours | unguided, plug-in |
| `equifm` | EquiFM | borrowed | TFG's | all 7 |

> **Do not compare in-band coverage across property pairs.** `equifm` is scored with TFG's
> predictor pair, so its acceptance band has a different width. `fm`, `vp` and `edm` share our
> pair and are mutually comparable; `bdg/scripts/v3_table.py` refuses to pool across pairs.

### DNA (DeepFlyBrain): Modality 2

`m2` stands for Modality 2, the DNA experiment, whose code lives in [`bdg/dna/`](../bdg/dna/).

| tree | cells | used for |
|---|---|---|
| `m2/m2/n2000/` | 84 | the registered t ≥ 0.5 grid (`tab:m2-late`, `tab:full-m2`) |
| `m2/m2win/n2000/` | 100 | 96 cells of the t ≥ 0.3 window (`tab:m2`, `tab:m2-window`, `tab:full-m2-early`, Fig. 2b) plus 4 single-seed t ≥ 0.2 probes |
| `m2/m2tau/n2000/` | 5 | the exploratory setpoint probe (`tab:setpoint`) |
| `m2/m2abl/n2000/` | 111 | the DNA ablation grid (no paper table) |
| `m2/m2wsweep/n2000/` | 4 | the strength sweep that chose w (no paper table) |
| `m2_*.json`, `v3_batch_memory*.json` and the other loose files | 22 | small inputs that the table scripts read |

The paper's tables and figures are regenerated from these cells by
`python paper/tools/build_results.py`. `--check` verifies every table block and the source
hashes recorded in [`paper/results_manifest.json`](../paper/results_manifest.json) without
writing anything.

## Earlier runs, kept for the record

These answer questions that a later protocol changed. They are valid measurements, but they
are **not** comparable with the canonical run (different δ, target, strength rule or arm
set), and the paper does not cite them.

| tree | what it is |
|---|---|
| `v3/{fm,equifm}/n5000/` | an earlier n = 5000 run; `fm` was scored with TFG's pair |
| `basecmp/` | a base-model comparison stopped part-way; different target and strength rule |
| `transfer_equifm/` | an earlier EquiFM transfer study: a screen (`compare/`, 342 cells), chemistry probes (`eqchem/`, 121) and a full array stopped after 26 of 63 cells (`full/`) |
| `full/`, `sweep/`, `sweep_v2_seed2/` | the v2 protocol: mixed q50 / q90 / distribution targets |
| `tune/` | a q90 strength screen, n = 1000, one seed |
| `bdg_port/`, `bdg_local/` | an independent BDG port at n = 256, one seed (`bdg_port/table.txt` feeds one figure) |
| `pilot_*`, `btvg_*`, `update_rule*`, `xproj/`, `qbench/`, `force_share/`, `variance_decomposition/`, `_ladder/`, `_memprobe/` | pilots and diagnostics for guidance variants that did not reach the paper |
| `bench/` | base-model benchmarks and the scripts that assembled them |

## Reports

Scripts under `bdg/scripts/` and `bdg/dna/` that summarize cells write markdown reports into
[`reports/`](reports/). Those reports are generated output and are not tracked.
