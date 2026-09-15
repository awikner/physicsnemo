---
name: polaris-shell
description: Open an interactive shell on an ALCF Polaris A100 node via `qsub -I` on the debug queue under allocation lighthouse-uchicago (PBS Pro). Use when the user wants to debug a failing smoke test on a real A100, run pytest by hand on a node, or otherwise needs a GPU-attached bash session on Polaris.
---

# polaris-shell

Opens an interactive shell on an ALCF **Polaris** node (4x A100-SXM4-40GB) with PBS's
`qsub -I` under allocation `lighthouse-uchicago`. **Polaris is PBS Pro, not SLURM** — this
is `qsub -I`, not `srun --pty`. Use for *debugging*, not batch verification — that's
`polaris-smoke-test`.

Login nodes have **no usable GPU** (`nvidia-smi` -> `Failed to initialize NVML`), so any
GPU work genuinely requires this skill.

## Defaults (override only when the user asks)

| PBS directive | Default | Notes |
|---|---|---|
| `-A` (allocation) | `lighthouse-uchicago` | Only deviation: user names another |
| `-q` (queue) | `debug` | 1–2 nodes, **1 h cap**, 1 running job per user |
| `-l walltime` | `01:00:00` | The `debug` ceiling; lower for short sessions |
| `-l select` | `1:system=polaris` | Whole node — all 4 A100s, 32 cores, 503 GB |
| `-l filesystems` | `home:eagle` | **Mandatory** |

## What this skill does

1. **Confirm walltime / node count.** Default 1 node, 1 h. Two nodes still fits `debug`
   if the user is chasing an inter-node problem.
2. **Run `qsub -I`** to grab the node:
   ```bash
   qsub -I -A lighthouse-uchicago -q debug \
     -l walltime=01:00:00 -l select=1:system=polaris \
     -l filesystems=home:eagle -l place=scatter
   ```
3. **Hand over the env block.** Once on the node, the user runs:
   ```bash
   module use /soft/modulefiles
   module load PrgEnv-gnu          # MUST precede conda (its gcc-native dep is gone)
   module load conda
   module load cray-hdf5-parallel
   source /soft/applications/conda/2025-09-25/mconda3/etc/profile.d/conda.sh
   conda activate base             # Lmod execute{} blocks don't fire non-interactively

   export CUDA_HOME=/soft/compilers/cudatoolkit/cuda-13.0.3   # NOT 12.9.1
   export CUDNN_PATH=/soft/libraries/cudnn/cudnn-cuda13-linux-x64-v9.13.0.50
   export CUDNN_HOME="$CUDNN_PATH"
   export NVTE_CUDA_INCLUDE_DIR="$CUDA_HOME/include"
   export AI_ROSSBY_NO_CUDNN_SDPA=1
   export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/extras/CUPTI/lib64:$CUDNN_PATH/lib:$LD_LIBRARY_PATH"

   cd /eagle/lighthouse-uchicago/members/awikner/physicsnemo
   source .venv/bin/activate
   ```
4. **Don't drive work inside the shell** — this skill just opens it. For anything
   reproducible use `polaris-smoke-test` so output is captured in a log.

## Why that env block is so long

Ten separate fixes were needed for first bring-up (`hpc/polaris.md` § Single-node
PyTorch training bring-up). The ones that bite hardest:

| Symptom | Cause | Fix |
|---|---|---|
| `requires loading gcc-native/14.2 which failed` | conda modulefile names a gcc that no longer exists | load `PrgEnv-gnu` first |
| `conda: command not found` in ssh/PBS | Lmod `execute{}` doesn't run non-interactively | `source conda.sh` explicitly |
| `libcublas.so.*[0-9] not found` | misleading — real failure is `libcudart.so.13`; this torch links CUDA **13** despite `torch.version.cuda == 12.9` | `CUDA_HOME=.../cuda-13.0.3` + cuda13 cuDNN |
| `ldconfig -p \| grep libcudnn.so` returns 1 | `transformer_engine` probes cuDNN; system `ldconfig` doesn't index `/soft` | set `CUDNN_PATH` / `CUDNN_HOME` |
| `SIGABRT` at first forward, NCCL bootstrap fine | torch picks the cuDNN attention backend | `AI_ROSSBY_NO_CUDNN_SDPA=1` |

`torch` **cannot be imported on a login node** until the CUDA-13 and MPI-shim fixes are
applied; with them it imports fine, which makes iteration much faster.

## Refuse / push back when

- User asks for walltime beyond the `debug` 1 h cap — suggest `preemptable` (72 h) via a
  batch script instead, or `debug-scaling` for <= 1 h across up to 10 nodes.
- User asks for a partial node — Polaris allocates whole nodes only.
- User omits `-l filesystems=` — the job is rejected outright.
- The shell is being used to do what `polaris-smoke-test` already does — recommend it.

## Out-of-scope

- Long-lived sessions — the interactive walltime cap is 1 h on `debug`.
- Reproducible runs — wrap as a pytest smoke test and use `polaris-smoke-test`.
- CPU preprocessing — `polaris-cpu-job`.
- Multi-node DDP bring-up — use the batch template in `hpc/polaris.md`; note
  `torchrun --standalone` cannot do multi-node here at all.
- Any other cluster — its own skill + doc.
