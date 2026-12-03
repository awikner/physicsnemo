# PlaSim window-subset emulator training — setup guide for the destination cluster

Written 2026-12-03 on Stampede3, to travel with the data. Goal: train **6 new
PlaSim SFNO emulators from scratch**, one per 100-year training subset, using
the PhysicsNeMo `plasim_emulator` example. Round 1 only (stages 1–4); **no
round-2 long-unroll fine-tune**.

## 1. What arrived with this file (the data)

Six self-contained packed trees, ~350–362 GB each (~2.2 TB total), fp32:

```
packed/
  tas_highest_sim14_1885-1984/    # Chicago 5d-tas tail-highest window
  tas_lowest_sim12_0072-0171/
  tas_normal_sim14_0007-0106/     # full-curve closest window
  pr_6h_highest_sim66_0219-0318/  # Bay of Bengal 1d-pr tail-highest
  pr_6h_lowest_sim60_1861-1960/
  pr_6h_normal_sim62_1141-1240/
```

Each tree:
```
{state,forcing,diagnostic}/{train,valid,test}/<year>.h5
    "fields": [T, C, 64, 128] float32, T = 1460 (1464 leap), 6-hourly
    C = 52 state / 9 forcing / 2 diagnostic
stats/   global_means|global_stds|forcing_global_means|forcing_global_stds.npy,
         lat.npy, lon.npy, diagnostic_stats.json   (computed on THIS tree's train years)
metadata/data.json   (channel name lists)
```

Splits: train = the 100 window years; valid = the 10 following years; test =
the next 10 (only 6 for `tas_highest` — sim14's archive ends at year 2000).
Training needs **nothing outside each tree**. The boundary-condition NetCDFs
already on this cluster are only needed if you ever RE-pack from raw data.

Provenance: every year regenerated from raw PlaSim MOST output via burn7,
verified **bit-exact** against the independent PlaSim-DNS postprocessing;
per-subset stats verified finite; a dataset smoke-load passed on Stampede3.

## 2. Code

```
git clone -b anna-plasim git@github.com:awikner/physicsnemo.git
# work in examples/weather/plasim_emulator/ ; commit e851c72c or later REQUIRED
# (it carries the 9-forcing-channel contract matching this data)

git clone https://github.com/NVIDIA/makani.git && cd makani && git checkout fe5ea90
pip install -e .        # stock upstream, pinned to the commit the recipe used
```

**Contract warning:** this data generation RESTORED the `sic` forcing channel
(9 forcings, model inp_chans = 63). Checkpoints from the previous "modelA"
generation (62 inputs) can NOT be loaded — irrelevant here since training is
from scratch, but don't mix generations.

## 3. Environment

Python 3.11, with: `torch` (CUDA build), `h5py`, `netCDF4`, `numpy`, `pyyaml`,
and the Makani editable install above. `physicsnemo` the package is only
imported for multi-GPU (`physicsnemo.distributed.DistributedManager`);
single-GPU runs never touch it. bf16 autocast is used — needs an Ampere+ GPU;
the reference runs used one 96 GB RTX PRO 6000 Blackwell.

First sanity check (data-free): `python tests/smoke_test.py`.

## 4. Per-model config

Copy `config/rtx_1gpu.yaml` once per subset and change only:

```yaml
data:
  root: /path/to/packed/pr_6h_highest_sim66_0219-0318
checkpoint_dir: /path/to/runs/<span_name>
```

Channel counts flow from `channels.py` automatically. Keep `batch_size: 32`
for a ~96 GB GPU; halve it (and double `accum`) for 40–48 GB cards.

## 5. Training (per model, from scratch, stages 1–4 only)

```
python train.py --config config/<span>.yaml \
    --only-stages stage1_single,stage2_unroll2,stage3_unroll4,stage4_ensemble
```

Measured on the reference GPU: stage1 ~25 h, stage2 ~8 h, stage3 ~5.6 h,
stage4 ~5.6 h ⇒ **~44 GPU-h per model, ~265 GPU-h for six**. Stages chain by
checkpoint file: each stage writes `checkpoint_dir/ckpt_<stage>.pt`
(overwritten per epoch; model weights only, NO optimizer state). If a job dies
mid-stage, resume that stage with `--resume <last ckpt>` — it restarts the
stage from the saved weights with a fresh optimizer. Splitting stages across
separate scheduler jobs with `--only-stages stageN --resume <prev>` is the
normal pattern when walltime limits bite (see `tools/stage3.sbatch` etc. for
the shape). Do a `--smoke` run on one real subset before committing GPU time.

The final deliverable per model is `ckpt_stage4_ensemble.pt` (the rare-event
work on Stampede3 found stage 4 preferable to the long-unroll round-2 models,
whose precip tail is damped — that's why round 2 is skipped).

## 6. Gotchas (each cost real time once)

- **Never invoke bare `torchrun`** if you launch distributed: use
  `$PYTHON -m torch.distributed.run` so workers inherit the right interpreter.
- **Multi-GPU DDP is unproven** for this example (SIGSEGV'd on Stampede3's
  rtx-small; never debugged). The safe path is 1 GPU per model, 6 models in
  parallel. `config/base.yaml` encodes the intended 4-GPU split if you want to
  try — budget debugging time.
- The dataloader rescans every h5 header at each stage start — minutes of
  apparent stall on a cold filesystem is normal.
- Precip units: the `pr_6h` diagnostic is an ACCUMULATION in m/6h
  (×4000 → mm/day). The AI-RES bridge divides by 21600 to present it as an
  m/s rate — do not "fix" either end.
- Request scheduler walltime ≈ 2–3× measured stage time, not generous
  round numbers — long requests can't backfill on busy days.

## 7. Quick post-arrival validation

```python
import sys; sys.path.insert(0, ".../examples/weather/plasim_emulator")
from dataset import PlasimSequenceDataset
ds = PlasimSequenceDataset("<packed tree>", split="train", n_steps=2)
s = ds[0]   # dict: state_in [52,64,128], forcing [2,9,64,128],
            # state_tgt [2,52,64,128], diag_tgt [2,2,64,128]; all finite
print(len(ds))  # 145,900 for a 100-year train split
```
Also spot-check per tree: 100/10/10 year files per split (6 test for
tas_highest), and `stats/` has 6 .npy + diagnostic_stats.json.
