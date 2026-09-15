# ALCF Polaris — cluster facts & multi-node recipe

The realization of `hpc/install.md` for **ALCF Polaris** (PBS Pro, HPE Cray EX with
Slingshot/CXI). Polaris is the group's **largest A100 resource** and, once the
`--cpu-bind` trap below is avoided, the **best multi-node machine we have measured** for
SFNO-E3SM — 2.1× Delta's inter-node all-reduce bandwidth.

> ⚠️ **Read the "The `--cpu-bind` trap" section before running anything multi-node.**
> Omitting one `mpiexec` flag costs **9.1×** on inter-node bandwidth, silently.

---

## Cluster facts

| Item | Value |
|---|---|
| Scheduler | **PBS Pro** (`qsub`/`qstat`), launcher is **PALS `mpiexec`** |
| Login host | `polaris.alcf.anl.gov` (ssh alias `polaris`, ControlMaster persistent) |
| Allocation | `lighthouse-uchicago` (16,874 node-hours as of 2026-08-07) |
| Node count | **560** compute nodes |
| GPU node geometry | 4× NVIDIA **A100-SXM4-40GB**, NVLink **NV4 all-pairs**, driver 570.124.06 |
| CPU | 1× AMD **EPYC 7543P** (32 cores / 64 threads), **4 NUMA domains**, 503 GB RAM |
| Fabric | **2× HPE Slingshot CXI NICs per node** (`cxi0`/`cxi1`, `hsn0`/`hsn1`) |
| Fabric topology | Dragonfly: **10 groups (`g0`–`g9`) × 56 nodes** (`tier1`/`tier0` in `pbsnodes`) |
| Mixed fabric flag | `ss11=True` on **336** nodes, `False` on **224** |
| Rank env | PALS exports `PMI_RANK` / `PMI_SIZE` / `PMI_LOCAL_RANK` (**not** `SLURM_*`) |

GPU/NUMA affinity is inverted — GPU *i* sits on NUMA node *3−i*:

| GPU | CPU affinity | NUMA |
|---|---|---|
| GPU0 | 24-31,56-63 | 3 |
| GPU1 | 16-23,48-55 | 2 |
| GPU2 | 8-15,40-47 | 1 |
| GPU3 | 0-7,32-39 | 0 |

## Queues

| Queue | Nodes | Walltime | Concurrency limit |
|---|---|---|---|
| `debug` | 1–2 | 5 min – **1 h** | 1 running per **user** |
| `debug-scaling` | 1–10 | 5 min – **1 h** | 1 queued per **user** |
| `capacity` | 1–**4** | 5 min – **168 h** | **1 running per PROJECT**, 2 queued |
| `prod` | **10**–496 | 5 min – 24 h | 100 queued per project |
| `preemptable` | 1–10 | up to **72 h** | 10 running / 20 queued per project |
| `demand` | 1–56 | 1 h | 100 queued per project |

`debug` takes **up to 2 nodes**, not 1 — it is the fastest turnaround for the 1-vs-2-node
comparisons we care about. `prod` has a **10-node minimum**, so anything between 3 and 9
nodes must go to `debug-scaling` (≤1 h) or `preemptable`.

**`capacity` is the only queue with a long wall (168 h), and it runs exactly ONE job per
project at a time** (`max_run = [p:PBS_GENERIC=1]`, verified 2026-09-02 via
`qstat -Qf capacity`). A queued job there reports `comment = Not Running: Project has
reached queue capacity's running limit` — that is a *project-mate's* job holding the slot,
not a problem with yours, and there is nothing to fix. Plan long runs accordingly: two
runs cannot share `capacity`, so the second one belongs in `preemptable` (10 concurrent,
72 h cap, preemptible — fine when per-epoch checkpoint/resume is verified).

## Storage

| Path | Notes |
|---|---|
| `$HOME` | small; fine for scripts and job logs |
| `/eagle/MDClimSim` | project space — ⚠️ **100% full** (42 TB free of 7.9 PB, 2026-08-07) |
| `/grand/...` | other project spaces exist; none allocated to us yet |

**The `/eagle` capacity is a live blocker** for staging E3SM/ERA5 Zarr archives *under
`/eagle/MDClimSim`*. Check `df -h` before planning any data move. The group's own
allocation `/eagle/lighthouse-uchicago` is where the checkout and the AMIP Zarr live:

| Path | Contents |
|---|---|
| `/eagle/lighthouse-uchicago/members/awikner/physicsnemo` | the fork checkout + `.venv` (torch 2.10.0+cu128) |
| `/eagle/lighthouse-uchicago/physicsnemo-zarr/amip_dailyavg_coarse` | 45×90 forecaster store, 1978–2022 (134 GB) |
| `/eagle/lighthouse-uchicago/physicsnemo-zarr/amip_dailyavg_boundary` | 1° forcings, 1978–2022 (20 GB) |
| `/eagle/lighthouse-uchicago/physicsnemo-zarr/norm_stats` | daily-avg mean/std NetCDFs |

**Pushing code here:** GitHub SSH auth from the Polaris login node fails
(`Permission denied (publickey)`). Ship commits with a git bundle instead:

```bash
# local
git bundle create /tmp/amipv2.bundle <last-polaris-sha>..<branch>
scp /tmp/amipv2.bundle polaris:/eagle/lighthouse-uchicago/members/awikner/
# polaris
cd /eagle/lighthouse-uchicago/members/awikner/physicsnemo
git fetch ../amipv2.bundle '<branch>:refs/remotes/bundle/<branch>' && git merge --ff-only FETCH_HEAD
```

## Software stack

```bash
module use /soft/modulefiles
module load conda/2025-09-25     # torch 2.8.0, NCCL 2.28.3
conda activate base
```

`conda/2025-09-25` (the plain variant) exports **no** `NCCL_*` or `FI_*` variables, which
makes it a clean base to layer the documented NCCL env onto. Its torch is **2.8.0** —
below physicsnemo's `torch>=2.10.0` pin but *within* the `< 2.11` DDP constraint from
[sfno-ddp-requirements](../docs/dev/context/sfno-ddp-requirements.md). A uv venv per
`hpc/install.md` Option B is the likely path; not yet built here.

Only **libfabric 2.2.0rc1** (`libfabric.so.1.28.0`) is installed. Every
`/soft/libraries/aws-ofi-nccl/*` plugin was compiled against libfabric **1.22.0**, which is
gone. In practice this does **not** matter (measured below), but it explains the confusing
module state.

---

## The `--cpu-bind` trap

**Always pass `--cpu-bind depth -d <N>` to `mpiexec`.** Without it, inter-node NCCL
bandwidth collapses by **9.1×**, with no error, warning, or log line.

Measured — 2 nodes, 8 ranks, all-reduce of a 4.404 GiB fp32 buffer (the real SFNO-E3SM
`embed_dim=512` gradient), job `7368993`:

| Case | Change from baseline | busbw |
|---|---|---|
| A | `--cpu-bind depth -d 8` (baseline) | **36.93 GB/s** |
| **B** | **no `--cpu-bind`** | **4.08 GB/s** ⬅ |
| C | `--cpu-bind depth -d 16` | 36.96 GB/s |
| D | `+ NCCL_SOCKET_IFNAME=hsn` | 36.90 GB/s |
| E | conda `-aws-nccl-1.6.0` module, no `--cpu-bind` | 3.97 GB/s |

Every case varies exactly one thing from A. The signature of the unbound case is a
bandwidth curve that **falls** with message size (12.2 → 4.6 GB/s) instead of rising to a
plateau — if you see that, you are unbound.

Why: aws-ofi-nccl drives its libfabric/CXI progress engine on the CPU. Under PALS' default
placement the four ranks are not spread across the four NUMA domains, so the progress
threads starve. ALCF's PyTorch page does mention `--cpu-bind depth -d 16`, but frames it as
a *dataloader* concern — it understates this badly; for large-message NCCL it is a 9×
effect.

Delta never showed this because its jobs run under `srun` with `--cpus-per-task`, which
applies CPU binding by default. *(Inference from the Delta configuration, not separately
measured there.)*

### Ruled out by measurement — don't re-litigate

Three plausible-sounding causes were each tested and are **not** responsible:

| Hypothesis | Verdict |
|---|---|
| aws-ofi-nccl plugin build (`v1.9.1-aws` vs `v1.9.1-aws-libfabric-1.22.0`) | ❌ both 36.9–37.0 GB/s (job `7368980`) |
| The 7 extra `FI_CXI_*` knobs (`RX_MATCH_MODE=software`, `RDZV_THRESHOLD=2000`, …) | ❌ 37.07 vs 38.79 GB/s, i.e. noise (job `7368976`) |
| `NCCL_SOCKET_IFNAME=hsn` | ❌ case D above, within noise |

## NCCL environment

From [ALCF's NCCL guide](https://docs.alcf.anl.gov/polaris/applications-and-libraries/libraries/nccl/)
(source: [argonne-lcf/user-guides](https://github.com/argonne-lcf/user-guides)); verified working:

```bash
export NCCL_NET_GDR_LEVEL=PHB
export NCCL_CROSS_NIC=1
export NCCL_COLLNET_ENABLE=1
export NCCL_NET="AWS Libfabric"
export LD_LIBRARY_PATH=/soft/libraries/aws-ofi-nccl/v1.9.1-aws/lib:$LD_LIBRARY_PATH
export LD_LIBRARY_PATH=/soft/libraries/hwloc/lib/:$LD_LIBRARY_PATH
export LD_LIBRARY_PATH=/opt/cray/libfabric/2.2.0rc1/lib64:$LD_LIBRARY_PATH
export FI_CXI_DISABLE_HOST_REGISTER=1
export FI_MR_CACHE_MONITOR=userfaultfd
export FI_CXI_DEFAULT_CQ_SIZE=131072
```

Confirm it took — NCCL should log:

```
NET/OFI Selected Provider is cxi (found 2 nics)
Using network AWS Libfabric
```

`found 2 nics` is the Polaris signature (Delta reports `found 1 nics`).

ALCF documents that `NCCL_COLLNET_ENABLE` and friends cause **hangs/timeouts** with
Megatron-DeepSpeed; if a job hangs at init, try
`unset NCCL_NET_GDR_LEVEL NCCL_CROSS_NIC NCCL_COLLNET_ENABLE NCCL_NET`.

**But know what that fallback costs, and what it does *not* do** — measured at 4 nodes /
16 ranks on the 2.1 GiB RSI gradient (job `7586641`):

| Config | busbw |
|---|---|
| documented block, as above | **34.65 GB/s** |
| `unset NCCL_COLLNET_ENABLE` | 34.57 GB/s (noise — safe to drop if it hangs) |
| `unset NCCL_NET` (+ the others) | **17.61 GB/s** ⬅ half |

Dropping `NCCL_COLLNET_ENABLE` is free, so take that fallback first. Unsetting `NCCL_NET`
is **not** free, and it does not do what it looks like: NCCL still auto-loads
`libnccl-net.so` because the plugin dir is on `LD_LIBRARY_PATH`, so you get the plugin
*unconfigured* rather than no plugin — hence half the bandwidth while still logging
`Using network AWS Libfabric`. To genuinely run without the plugin you must also drop the
plugin dir from `LD_LIBRARY_PATH`.

### Broken conda module variants

| Module | Plugin dir it sets | On disk? |
|---|---|---|
| `conda/2025-09-25-aws-nccl-1.6.0` | `v1.6.0-libfabric-1.22.0` | ✅ (but see below) |
| `conda/2025-09-25-aws-nccl-1.9.1` | `v1.9.1-libfabric-1.22.0` | ❌ **missing** |
| `conda/2025-09-26-aws-nccl-1.9.1` | `v1.9.1-libfabric-1.22.0` | ❌ **missing** |

The `-1.9.1` modules point at a directory that does not exist (the real one is
`v1.9.1-**aws**-libfabric-1.22.0`). Because they also set `NCCL_NET="AWS Libfabric"`, NCCL
**refuses to fall back** and dies with `Failed to initialize any NET plugin` →
`ncclInvalidUsage`. The `-1.6.0` module's plugin also failed to run under the documented
env in job `7368980`.

**Recommendation: don't use the `-aws-nccl-*` modules.** Load plain `conda/2025-09-25` and
export the block above. Worth reporting the broken modulefiles to ALCF.

---

## Single-node PyTorch training bring-up (RSI, verified 2026-09-02)

First end-to-end *training* run of the ai-rossby stack here (job `7586366`:
4x A100, fp32+TF32, activation checkpointing, global batch 4). Everything
below is in `polaris_env.sh` in the RSI tree
(`/eagle/lighthouse-uchicago/members/awikner/physicsnemo-rsi`); source it and
it works. Ten fixes were needed, so read this before repeating them.

**Two corrections to the sections above.** (1) `/opt/cray/libfabric/2.2.0rc1`
**no longer exists** — the system is now `libfabric/2.3.1`, loaded by default;
the hardcoded path in the NCCL block above is stale (drop that one `export`;
the rest of the block is still right). (2) Every
`/soft/libraries/aws-ofi-nccl/*` plugin is still built against libfabric
1.22.0 and none of them bundles its own copy — `ldd` shows all of them
resolving `libfabric.so.1` to the system 2.3.1. Forcing
`NCCL_NET="AWS Libfabric"` **single-node** segfaults rank 0 during init (job
`7586252`), while omitting the block entirely gives a **first-collective
hang** (watchdog 480 s -> SIGABRT, job `7585823`). Resolution: **gate the
plugin block on node count.** It is an inter-node concern; intra-node NCCL
uses NVLink/P2P/shm and needs no net plugin. Single-node leaves NCCL on
defaults; multi-node exports the block (and still needs
`--cpu-bind depth -d 8`).

> **The libfabric-2.3.1 worry does NOT extend to multi-node — measured
> 2026-09-02.** The plugin/2.3.1 ABI mismatch above reads like it should break
> inter-node too. It does not: at 4 nodes / 16 ranks the documented block
> selects `cxi (found 2 nics)`, reports `Using network AWS Libfabric`, and
> all-reduces the 2.1 GiB RSI gradient at **37.29 GB/s busbw with
> `correct=True`** (job `7586669`) — at or above the 36.96 GB/s measured at
> 8 ranks before the libfabric upgrade. Use the block as documented at
> ≥2 nodes.

**Module/env (single node):**
```bash
module use /soft/modulefiles
module load PrgEnv-gnu          # MUST precede conda: conda/2025-09-25
module load conda               #   depends_on gcc-native/14.2, which is gone
module load cray-hdf5-parallel  #   (only /14 exists) -> load fails otherwise
source /soft/applications/conda/2025-09-25/mconda3/etc/profile.d/conda.sh
conda activate base             # Lmod execute{} blocks do NOT fire in
                                # non-interactive shells; without this source
                                # `conda`/`python` are undefined in PBS bodies
export CUDA_HOME=/soft/compilers/cudatoolkit/cuda-13.0.3   # NOT 12.9.1:
export CUDNN_PATH=/soft/libraries/cudnn/cudnn-cuda13-linux-x64-v9.13.0.50
export CUDNN_HOME="$CUDNN_PATH"                # this torch links libcudart.so.13
export NVTE_CUDA_INCLUDE_DIR="$CUDA_HOME/include"
export AI_ROSSBY_NO_CUDNN_SDPA=1               # else SIGABRT at first forward
export LD_LIBRARY_PATH="$RSI_SHIMS:$CUDA_HOME/lib64:$CUDA_HOME/extras/CUPTI/lib64:$CUDNN_PATH/lib:$LD_LIBRARY_PATH"
```

| symptom | cause | fix |
|---|---|---|
| `requires loading gcc-native/14.2 which failed` | conda modulefile names a gcc that no longer exists | load `PrgEnv-gnu` first |
| `conda: command not found` in ssh/PBS | Lmod `execute{}` blocks don't run non-interactively | source `conda.sh` explicitly |
| `libcublas.so.*[0-9] not found in system path` | misleading: real failure is `libcudart.so.13` — torch 2.8.0 links CUDA **13** despite `torch.version.cuda == 12.9` | `CUDA_HOME=.../cuda-13.0.3` + cuda13 cudnn |
| `libmpi_gnu_123.so.12` missing | soname renamed across PE releases (`_123` = gcc-12.3 marker; lib is at `ofi/gnu/12.3/lib/libmpi_gnu.so.12`) | symlink shim dir, first on `LD_LIBRARY_PATH` |
| `libhdf5_parallel_gnu_123.so.200` missing | conda h5py built against an HDF5 that is gone; installed Cray HDF5 is `.so.310` — a **major** ABI break, so do NOT shim | `pip install --ignore-installed h5py` (ALCF-documented) |
| `ldconfig -p \| grep libcudnn.so` returns 1 | `transformer_engine` (inherited via `--system-site-packages`) probes cuDNN, and system `ldconfig` does not index `/soft` | set `CUDNN_PATH`/`CUDNN_HOME` (checked first) |
| `Path(nvidia.__file__)` TypeError | same package: `nvidia` is a namespace pkg here, so `__file__ is None` | set `NVTE_CUDA_INCLUDE_DIR` |
| `SIGABRT` at first forward, NCCL bootstrap fine | torch picks the cuDNN attention backend, no plan at v2 geometries | `AI_ROSSBY_NO_CUDNN_SDPA=1` |
| missing `warp`, `s3fs`, `treelib`, `nvtx`, `zarr`, `netCDF4`, `cftime`, `h5netcdf` | not in conda base | pip into the venv |
| `import muon` pulls h5py / lacks `MuonWithAuxAdam` | PyPI `muon` is an unrelated multi-omics package | `pip install "muon-optimizer @ git+https://github.com/KellerJordan/Muon"` |

**venv** per the ALCF guide: `python -m venv venvs/2025-09-25 --system-site-packages`
(inherits xarray/hydra/omegaconf/einops/wandb from conda base).
**torch cannot be imported on a LOGIN node until the CUDA-13 + MPI-shim fixes
are applied**; with them it imports fine, which makes iteration much faster.

**Measured throughput — A100, fp32+TF32 + activation checkpointing, 4 GPUs,
global batch 4:** **3.36 s/step**, peak **18.2 GB of 40 GB** (44%). So
1 epoch = 12 h, 10 epochs = 123 h, and the `capacity` queue's **168 h ceiling
fits ~13.7 epochs in a single submission** — no checkpoint/resume chaining
needed. Losses match Midway's H100 run at the same step (6.877e3 vs 6.874e3
at batch 0). Without checkpointing fp32 needs 74 GB and does **not** fit.

**Multi-node scaling is essentially free for this model** (job `7586669`,
2026-09-02). 4 nodes / 16 ranks, per-rank batch 1 (global batch 16):
**3.40 s/step** against 3.36 s at 4 ranks — **1% overhead for 4x the
throughput**. Expected from the fabric numbers: the 2.1 GiB gradient
all-reduces in 0.113 s, which DDP overlaps with a backward pass made longer
by activation recompute. `steps_per_epoch` falls 13,143 -> 3,286 as it should
(52,572 windows / 16), so a 24-epoch budget costs **~75 h** at 4 nodes vs
~294 h at 1 node.

Two things this needs that a single-node job does not: the PMI rank shim
(`hpc/scripts/polaris_rank_env.sh` — physicsnemo reads ENV/SLURM/OpenMPI, and
PALS matches none of them) and `--cpu-bind depth -d 8`. `torchrun
--standalone` cannot do multi-node at all; use `mpiexec` per the template
above.

## Job template — multi-node PyTorch

```bash
#!/bin/bash
#PBS -A lighthouse-uchicago
#PBS -q debug                       # ≤2 nodes; debug-scaling for ≤10
#PBS -l select=2:system=polaris
#PBS -l walltime=00:30:00
#PBS -l filesystems=home:eagle      # REQUIRED on Polaris
#PBS -l place=scatter
#PBS -j oe

cd "${PBS_O_WORKDIR}"
NODEFILE=${PBS_NODEFILE}
NNODES=$(wc -l < "${NODEFILE}")
PPN=4

module use /soft/modulefiles
module load conda/2025-09-25
conda activate base
# ... NCCL env block from above ...

export MASTER_ADDR=$(head -n1 "${NODEFILE}")
export MASTER_PORT=29500

mpiexec -n $(( NNODES * PPN )) --ppn ${PPN} --hostfile "${NODEFILE}" \
        --cpu-bind depth -d 8 \
        python your_script.py
```

`-l filesystems=` is mandatory or the job is rejected. `place=scatter` gives one node per
chunk. In Python, derive rank from `PMI_RANK`/`PMI_SIZE`/`PMI_LOCAL_RANK` — Polaris has no
`SLURM_*`. `hpc/scripts/allreduce_probe.py` reads both and is a working reference.

For dataloader-heavy jobs use `-d 16` and `num_workers` 4–8 (ALCF caps useful workers at
16). Set `CUDA_VISIBLE_DEVICES` *before* importing `mpi4py`/`horovod` if you use them.

## Measured performance

All-reduce of the 4.404 GiB SFNO-E3SM `embed_dim=512` gradient, correctly bound:

| | Delta (1 NIC) | Polaris (2 NICs) |
|---|---|---|
| 1 node (NVLink) | 31.2 ms / 227.21 GB/s | 34.4 ms / 206.16 GB/s |
| 2 nodes | 478.8 ms / 17.28 GB/s | **223.9 ms / 36.96 GB/s** |

**Polaris is 2.14× Delta inter-node** — consistent with 2 NICs vs 1.

Projected SFNO-E3SM (`embed_dim=512`, fp32, 1 sample/GPU, `checkpointing=2`). Delta rows
are measured; Polaris rows are projected from identical A100 compute plus the measured
all-reduce:

| | 1 node | 2 nodes | Efficiency |
|---|---|---|---|
| Delta (measured) | 7.62 samples/s | 10.26 samples/s | 67% |
| Polaris (projected) | ~7.6 samples/s | **~14–15 samples/s** | ~95% |

Delta hides ~224 ms of its 479 ms all-reduce behind backward; Polaris' entire 224 ms should
hide, leaving the step compute-bound. **Not yet validated by running the actual model on
Polaris.**

## Running SFNO-E3SM (4 nodes × 4 GPUs = 16 GPUs, global batch 16)

`dataset.batch_size` is **per rank**, so `=1` across 16 ranks gives a global batch of 16.

```bash
# test: 60 iterations, no validation/wandb, prints s/batch  (debug-scaling, 30 min)
AI_ROSSBY_DATA=<zarr-root> qsub -v MODE=test,AI_ROSSBY_DATA \
    hpc/scripts/polaris_train_sfno_e3sm.pbs

# full: preemptable is the ONLY queue that takes 4 nodes for >1 h
AI_ROSSBY_DATA=<zarr-root> qsub -q preemptable -l walltime=48:00:00 \
    -v MODE=full,AI_ROSSBY_DATA hpc/scripts/polaris_train_sfno_e3sm.pbs
```

Defaults to `model=sfno_e3sm_512` (`embed_dim=512`, `checkpointing=2`,
1,182,099,456 params); pass `-v MODEL=sfno_e3sm` for the 256 variant.

**`prod` cannot run this job** — it has a 10-node minimum. `preemptable` jobs can be
killed at any time, so `full` mode sets `checkpoint_save_interval=1`.

`polaris_rank_env.sh` maps PALS' `PMI_*` onto the `RANK`/`WORLD_SIZE`/`LOCAL_RANK` that
physicsnemo's `DistributedManager` expects — it recognises generic-env, SLURM and OpenMPI,
but **not** PALS, and without the shim `initialize_env()` raises on `int(None)`.

## Reproduction scripts

| Script | Purpose |
|---|---|
| `hpc/scripts/smoke_polaris.pbs` | Generic pytest GPU smoke target (`debug` queue) — backs the `polaris-smoke-test` skill |
| `hpc/scripts/polaris_train_sfno_e3sm.pbs` | SFNO-E3SM training, test + full modes |
| `hpc/scripts/polaris_rank_env.sh` | PALS `PMI_*` → torchrun-style rank env shim |
| `hpc/scripts/allreduce_probe.py` | Launcher-agnostic (PMI + SLURM) all-reduce benchmark |
| `hpc/scripts/polaris_topo_probe.pbs` | Node/fabric inventory + 1/2/4-node bandwidth curve |
| `hpc/scripts/polaris_nccl_cause_ab.pbs` | The `--cpu-bind` isolation (job `7368993`) |
| `hpc/scripts/polaris_nccl_plugin_ab.pbs` | Plugin-build isolation (job `7368980`) |
| `hpc/scripts/polaris_nccl_env_ab.pbs` | Env A/B (job `7368976`) — ⚠️ control was invalid |
| `hpc/scripts/delta_allreduce_probe.sbatch` | Delta side of the head-to-head |

## Claude skills

Three skills drive this cluster from the Mac, mirroring the other clusters
(`hpc/mac-setup.md` for the SSH side):

| Skill | Use |
|---|---|
| `polaris-smoke-test` | pytest GPU smoke on `debug` via `hpc/scripts/smoke_polaris.pbs` |
| `polaris-shell` | interactive A100 node via `qsub -I` (login nodes have no GPU) |
| `polaris-cpu-job` | non-GPU batch — but see its warning: Polaris has no CPU-only partition |

---

## Not yet done

- **No E3SM/ERA5 Zarr staged here** — blocked on `/eagle/MDClimSim` capacity. (The AMIP
  daily-avg coarse + boundary stores *are* staged, under `/eagle/lighthouse-uchicago`.)
- **SFNO-E3SM has never actually been trained on Polaris.** `polaris_train_sfno_e3sm.pbs`
  mirrors the validated Delta invocation and its NCCL env / `--cpu-bind` are measured, but
  the script itself has not been executed here — expect to shake out venv and data paths
  on the first `MODE=test` run. The throughput table above is projection.
- Whether `ss11=False` nodes (224 of 560) differ in bandwidth is **untested** — all
  measurements landed in group `g1`/`x3204`.

## Gotchas

- **Missing `--cpu-bind` ⇒ 9.1× slower inter-node.** Silent. See above.
- **The venv has no `pip`** — it was built by `uv`. Install into it with
  `~/.local/bin/uv pip install --python .venv/bin/python <pkg>`, and export
  `http_proxy=https_proxy=http://proxy.alcf.anl.gov:3128` first (needed for
  git/PyPI reachability). `muon` in particular is **not** pulled in by
  `uv sync` and every AMIP diffusion recipe defaults to `optimizer.type: Muon`
  — installed here 2026-08-12 (`muon-optimizer==0.1.0`) after job 7438477
  died on the ImportError.
- **`/eagle` resolves to `/lus/eagle/projects`** — a string prefix check
  against a `/eagle/...` path fails on a correct import (job 7438445).
  Compare `Path(...).resolve()`.
- **`-l filesystems=` is mandatory**; jobs without it are rejected.
- **`prod` has a 10-node minimum** — 3–9-node runs need `debug-scaling` or `preemptable`.
- **Login nodes have no usable GPU** (`nvidia-smi` → `Failed to initialize NVML`).
- **`/soft/pbs/all_reduce_perf`** is a 2023 build needing CUDA 11 — unusable with current
  modules. Use `hpc/scripts/allreduce_probe.py`.
- **ALCF MFA is a single-use token** — the ssh ControlMaster (`ControlPersist yes`) is worth
  more here than on the Duo clusters. `morning-login polaris`. Note this needs **two** entries
  in `~/.ssh/config`: the `polaris` alias *and* `ControlMaster`/`ControlPath` on the
  `Host polaris.alcf.anl.gov` block, because the ~20 compute-node blocks reach Polaris via
  `ProxyJump awikner@polaris.alcf.anl.gov` (the full hostname). Both share one ControlPath, so
  a single master serves all of them. See `hpc/mac-setup.md`.
- **Compute nodes have no direct internet**; the conda module sets
  `http_proxy=http://proxy.alcf.anl.gov:3128`.
