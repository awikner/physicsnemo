---
name: polaris-cpu-job
description: Submit a CPU job (data conversion, climatology computation, normalization stats, .nc-to-Zarr conversion, multiprocessing batch, etc.) on ALCF Polaris under allocation lighthouse-uchicago, using PBS Pro (qsub). Use whenever the user asks to run a data-conversion or non-GPU compute job on Polaris. Pairs with polaris-smoke-test (GPU) and polaris-shell (interactive GPU).
---

# polaris-cpu-job

Submits a non-GPU batch job on ALCF **Polaris** under allocation `lighthouse-uchicago`,
per `hpc/polaris.md`. **Polaris is PBS Pro with the PALS `mpiexec` launcher, not SLURM.**

> **⚠️ Polaris has no CPU-only partition.** Every one of its 560 nodes is a GPU node
> (4x A100 + 1x EPYC 7543P, 32 cores / 64 threads, 4 NUMA domains, 503 GB RAM). A CPU job
> here occupies a whole 4-GPU node and leaves the GPUs idle. **Prefer Delta, Derecho,
> Midway3 or Stampede3 for pure data conversion** — each has a real CPU partition and a
> matching `*-cpu-job` skill. Use Polaris only when the data already lives on `/eagle`
> and moving it would cost more than the wasted GPUs.

Existing CPU-flavoured Polaris jobs to model on: `hpc/scripts/make_sst_climatology_polaris.pbs`,
`bench_amip_chunking_polaris.pbs`, `bench_amip_dailyavg_polaris.pbs`.

## Defaults (override only when the user asks)

| PBS directive | Default | Notes |
|---|---|---|
| `-A` (allocation) | `lighthouse-uchicago` | Only deviation: user names another |
| `-q` (queue) | `preemptable` | 1–10 nodes, **72 h**; jobs can be killed at any time |
| `-l walltime` | `04:00:00` | Raise for full-archive conversions |
| `-l select` | `1:system=polaris` | Whole node: 32 cores / 64 threads usable |
| `-l filesystems` | `home:eagle` | **Mandatory.** Jobs without it are rejected |
| `-l place` | `scatter` | One node per chunk |
| `-N` (name) | `pn-cpu` | Override when running several in parallel |

## Queue choice for CPU work

- `preemptable` — the default. 72 h and 10 concurrent jobs per project, but **preemptible**,
  so the job must be restartable. Checkpoint progress (e.g. skip already-written Zarr
  chunks) or keep individual jobs short.
- `capacity` — 1–4 nodes and the only 168 h wall, but **one running job per PROJECT**. Do
  not park a long conversion here; it blocks every project-mate. A queued job reporting
  `Not Running: Project has reached queue capacity's running limit` means someone else
  holds the slot.
- `debug` — 1 h cap; fine for a smoke run of the conversion on one year of data first.

## What this skill does, step by step

1. **Confirm the work and the paths.** Which script, which input, which output. Data roots
   live under `/eagle/lighthouse-uchicago/physicsnemo-zarr/`; `hpc/data_registry.yaml` is
   the source of truth for what already exists where. Check it before converting anything.
2. **Check `/eagle` capacity before planning a write.** `/eagle/MDClimSim` was **100% full**
   (42 TB free of 7.9 PB, 2026-08-07) — a live blocker for staging there. The group's own
   `/eagle/lighthouse-uchicago` is the correct target. Run `df -h` first.
3. **Pick resources.** Default 1 node / 4 h on `preemptable`. Set `num_workers` /
   multiprocessing pool to <= 32 (physical cores); ALCF caps useful dataloader workers at 16.
4. **Submit via `qsub`**, passing parameters through PBS `-v`:
   ```bash
   AI_ROSSBY_DATA=<zarr-root> qsub -v AI_ROSSBY_DATA hpc/scripts/<script>.pbs
   ```
5. **Block on completion.** Poll `qstat <id>` until the job leaves the queue, then read
   `hpc/scripts/logs/<name>.o<jobid>`. For multi-hour conversions, report progress from the
   log rather than waiting silently.
6. **Report.** On success, state what was written and where, and offer to update
   `hpc/data_registry.yaml` via `tools/data/registry.py scan`. On failure, show the log tail
   and stop.

## Polaris-specific traps

- **`-l filesystems=` is mandatory**; jobs without it are rejected before they queue.
- **`/eagle` resolves to `/lus/eagle/projects`.** A string-prefix check against a
  `/eagle/...` path fails on a correct import (job 7438445). Compare `Path(...).resolve()`.
- **Compute nodes have no direct internet.** The conda module sets
  `http_proxy=http://proxy.alcf.anl.gov:3128`; export it explicitly if you bypass conda.
- **The venv has no `pip`** (built by `uv`). Use
  `~/.local/bin/uv pip install --python .venv/bin/python <pkg>` with the proxy exported.
- **Don't `import physicsnemo` on a login node** to test the script — Warp/CUDA init can
  core-dump. Use `polaris-shell` or a 1 h `debug` job.
- **GPU/NUMA affinity is inverted** (GPU *i* sits on NUMA node *3-i*). Irrelevant for pure
  CPU work, but it matters if the job touches a GPU at all.

## PBS cheatsheet (differs from SLURM)

- Submit: `qsub script.pbs` · Status: `qstat <id>` / `qstat -u awikner` · Cancel: `qdel <id>`
- Job id: `$PBS_JOBID` · Node file: `$PBS_NODEFILE` · CPU count: `$NCPUS`
- Directives cannot expand shell vars.

## Refuse / push back when

- The job is pure data conversion with no reason to be on Polaris — say so and recommend
  `delta-cpu-job`, `derecho-cpu-job`, `midway3-cpu-job` or `stampede3-cpu-job`.
- The user wants a long conversion on `capacity` — it blocks the whole project; push back.
- The target dataset already exists per `hpc/data_registry.yaml` — confirm before redoing it.
- The write target is under `/eagle/MDClimSim` — check `df -h` first; it has been full.
- The job is not restartable but the user wants `preemptable` — flag the mismatch.

## Out-of-scope

- GPU smoke tests — `polaris-smoke-test`.
- Interactive debugging — `polaris-shell`.
- Training runs — `hpc/scripts/polaris_train_sfno_e3sm.pbs`.
- Cross-cluster data movement — `hpc/phase11_globus_runbook.md`,
  `hpc/scripts/replicate_tar.sh`, `tools/data/sync_dataset.py`.
- Any other cluster — its own skill + doc.
