# Weights

All checkpoints are attached to the [v1.0 release](https://github.com/Henry1145141919810/Batch-Dispersion-Guidance-in-Flow-Matching/releases/tag/v1.0)
rather than tracked in git. Fetch and verify them with

```bash
python bdg/scripts/download_weights.py            # downloads what is missing, then checks every md5
python bdg/scripts/download_weights.py --verify   # checks only
```

Every md5 is pinned in the script. The two generators' md5s are the ones recorded in every
result cell (`prov.gen_md5`), and the others are the md5s of the files the runs loaded, so a
`READY` means you have exactly the models behind the paper.

## QM9 (Modality 1)

| file | size | md5 | what it is |
|---|---|---|---|
| `fm_ema.pt` | 14.4 MB | `e19ccc06` | flow-matching generator, EMA weights only |
| `diff_ema.pt` | 14.4 MB | `8a3390a6` | VP-diffusion generator, EMA weights only |
| `f_A_{mu,alpha,gap}.pt` | 1.7 MB each | see script | property **guides**, trained on `train_a` |
| `f_B_{mu,alpha,gap}.pt` | 1.7 MB each | see script | property **evaluators**, trained on `train_b` |

**`fm_ema.pt`.** EGNN, hidden 256, 8 layers, 3,753,229 parameters, trained on `train_a`
(51,527 molecules) for 1,500 epochs with EMA 0.9999, seed 20260918. Optimizer and scheduler
state were stripped from the full training checkpoint; every EMA tensor is bit-identical to it.

**`diff_ema.pt`.** Same architecture, trained on `train_a` with EMA 0.9999, lr 2e-4, batch 256,
`tau_min = 0.001`. This is the checkpoint **selected at epoch 1475** (validation loss 0.20784),
not the final epoch-1500 file; the reported numbers come from the selected one.

Both load through the same `load_fm`; the stored `family` field (`flow` or `vp_diffusion`)
selects the sampler.

### Why `f_A` and `f_B` are separate

`f_A` is what guidance optimizes and `f_B` is what we score with. They are trained on
**disjoint halves** of the data, so a good score cannot come from guidance exploiting the
guide's own errors. Never score with `f_A`.

| property | `f_A` val MAE | `f_B` val MAE | band half-width δ |
|---|---|---|---|
| `mu` | 0.08971 D | 0.08399 D | 0.17541 D |
| `alpha` | 0.24474 Bohr³ | 0.24068 Bohr³ | 0.50618 Bohr³ |
| `gap` | 0.00390 Ha | 0.00380 Ha | 0.00748 Ha |

δ is `2 × MAE_cal(f_B)`: twice `f_B`'s error on calibration molecules from `train_a`, which
`f_B` never saw (paper, Appendix A.1). It is not twice the validation MAE above, which is why
the numbers differ. All six predictors are EGNNs (hidden 128, 4 layers, 429,825 parameters,
120 epochs); the split is described in [`docs/protocol/SPLIT_PROTOCOL.md`](../docs/protocol/SPLIT_PROTOCOL.md).

## DeepFlyBrain DNA (Modality 2)

| file | size | md5 | what it is |
|---|---|---|---|
| `bdg/dna/bundle/fm_m2_dfb500.pt` | 3.9 MB | `7f59b60b` | simplex flow-matching generator |
| `bdg/dna/bundle/dfb500.npz` | 11.5 MB | `6d2df4d0` | 500 bp split: 83,722 / 10,505 / 10,434 train / val / test |
| `bdg/dna/enhancer_gate.pt` | 0.3 MB | `d2d071cb` | enhancer-versus-Markov discriminator (diagnostic only) |

The generator is a dilated CNN (hidden 128, 10 layers) trained with simplex flow matching on
500 bp crops for 1,500 epochs (seed 20260921); validation selected epoch 1450 (loss 0.0634).
`bdg/dna/m2_sweep.py` loads it and the split by default.

## Third-party weights

These are fetched from their original sources rather than redistributed.

| weights | fetched by | pinned in |
|---|---|---|
| EDMsecond (borrowed QM9 diffusion backend) | `bdg/scripts/fetch_tfg_assets.py` | [`tfg_manifest.json`](tfg_manifest.json) (md5) |
| EquiFM (borrowed QM9 flow backend) | `bdg/scripts/fetch_equifm_assets.py` | the script's `--verify` |
| DeepFlyBrain `.hdf5` | [zenodo.org/record/5153337](https://zenodo.org/record/5153337) | `bdg/dna/deepflybrain.py` (md5) |

`deepflybrain/DeepFlyBrain.json` is the published DeepFlyBrain architecture.

## Loading

```python
import sys; sys.path.insert(0, "bdg/src"); sys.path.insert(0, "bdg/scripts")
from m1_signed_bias import load_fm, PhysicalProperty

net, ck = load_fm("weights/fm_ema.pt", n_types=5, dev="cuda")
f_A = PhysicalProperty("weights/f_A_mu.pt", n_types=5, dev="cuda")
```
