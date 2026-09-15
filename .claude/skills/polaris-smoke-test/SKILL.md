---
name: polaris-smoke-test
description: Submit a pytest target as a GPU smoke test on ALCF Polaris's debug queue (4x A100-40GB per node) under allocation lighthouse-uchicago, using PBS Pro (qsub). Use whenever the user asks to run a smoke test, run GPU tests, or verify a ported physicsnemo feature on Polaris/A100. PBS-aware; blocks until the job finishes and reports the result.
---

# polaris-smoke-test

Runs a pytest smoke target on an ALCF **Polaris** node (4x A100-SXM4-40GB, NVLink NV4
all-pairs) under allocation `lighthouse-uchicago`, per `hpc/polaris.md`. **Polaris is
PBS Pro with the PALS `mpiexec` launcher, not SLURM** — submit with `qsub`, never
`sbatch`/`srun`. Pairs with `polaris-shell` and `polaris-cpu-job`.

Polaris is the group's largest A100 resource and the best multi-node machine measured
for SFNO (2.1x Delta's inter-node all-reduce bandwidth).

## Defaults (override only when the user asks)

| PBS directive | Default | Notes |
|---|---|---|
| `-A` (allocation) | `lighthouse-uchicago` | Only deviation: user names another |
| `-q` (queue) | `debug` | 1–2 nodes, 5 min – 1 h, **1 running job per user** |
| `-l walltime` | `00:30:00` | `debug` caps at 1 h |
| `-l select` | `1:system=polaris` | **Whole nodes only** — 4 A100s come as a unit |
| `-l filesystems` | `home:eagle` | **Mandatory.** Jobs without it are rejected |
| `-l place` | `scatter` | One node per chunk |
| `-N` (name) | `pn-smoke` | Override when running several in parallel |

## What this skill does, step by step

1. **Confirm the target.** A pytest path, `-k` expression, or node-id. If missing, ask.
2. **Choose resources.** Default 1 node / 30 min. Note there is no per-GPU allocation on
   Polaris: a 1-GPU test still occupies a full 4-GPU node. For a 2-node inter-node check,
   `select=2:system=polaris` still fits `debug`.
3. **Submit via `qsub`.** Use the committed script and pass the target through PBS `-v`:
   ```bash
   TARGET=<TARGET> qsub -v TARGET hpc/scripts/smoke_polaris.pbs
   ```
   Ad-hoc overrides go on the `qsub` line (`-l walltime=...`, `-q debug-scaling`, ...)
   and take precedence over the script's directives.
4. **Block on completion.** `qsub` returns a job id immediately, so poll `qstat <id>`
   until the job leaves the queue, then read `hpc/scripts/logs/pn-smoke.o<jobid>`.
   Do not queue-and-walk-away — the user invoked this to see the result.
5. **Report.** On pass, state the test name + wall time. On failure, show the log tail
   (FAILED line + traceback) and stop — do not silently resubmit.

## Queue selection

| Queue | Nodes | Walltime | Limit |
|---|---|---|---|
| `debug` | 1–2 | 5 min – 1 h | 1 running per **user** |
| `debug-scaling` | 1–10 | 5 min – 1 h | 1 queued per **user** |
| `preemptable` | 1–10 | ≤ 72 h | 10 running / 20 queued per project |
| `capacity` | 1–4 | ≤ 168 h | **1 running per PROJECT** |
| `prod` | **10**–496 | ≤ 24 h | 100 queued per project |

Anything 3–9 nodes cannot use `prod` (10-node minimum) — use `debug-scaling` or
`preemptable`. `capacity` runs one job per *project*, so a queued job reporting
`Not Running: Project has reached queue capacity's running limit` is a project-mate's
job holding the slot, not a fault to fix.

## Polaris-specific traps (all documented in `hpc/polaris.md`)

- **Multi-node `mpiexec` must pass `--cpu-bind depth -d 8`.** Omitting it collapses
  inter-node NCCL bandwidth by **9.1x**, silently — no error, warning, or log line.
  The signature is a bandwidth curve that *falls* with message size.
- **Multi-node also needs the PMI rank shim** `hpc/scripts/polaris_rank_env.sh`. PALS
  exports `PMI_RANK`/`PMI_SIZE`/`PMI_LOCAL_RANK`; physicsnemo's `DistributedManager`
  recognises generic-env, SLURM and OpenMPI but **not** PALS, and without the shim
  `initialize_env()` raises on `int(None)`.
- **Single node must NOT export the aws-ofi-nccl plugin block.** Forcing
  `NCCL_NET="AWS Libfabric"` intra-node segfaults rank 0 at init. Gate it on node count;
  at >= 2 nodes export it and expect `NET/OFI Selected Provider is cxi (found 2 nics)`.
- **Do not use the `conda/*-aws-nccl-*` modules** — two point at plugin directories that
  do not exist and die with `Failed to initialize any NET plugin`.
- **`/eagle` resolves to `/lus/eagle/projects`** — string-prefix checks against
  `/eagle/...` fail on a correct import. Compare `Path(...).resolve()`.
- **The venv has no `pip`** (built by `uv`). Install with
  `~/.local/bin/uv pip install --python .venv/bin/python <pkg>` after exporting
  `http_proxy=https_proxy=http://proxy.alcf.anl.gov:3128`.
- **Login nodes have no usable GPU** (`nvidia-smi` -> `Failed to initialize NVML`), so a
  GPU test cannot be shortcut on the login node.

## PBS cheatsheet (differs from SLURM)

- Submit: `qsub script.pbs` · Status: `qstat <id>` / `qstat -u awikner` · Cancel: `qdel <id>`
- Job id: `$PBS_JOBID` · Node file: `$PBS_NODEFILE` · Launcher: PALS `mpiexec`, not `srun`
- Directives cannot expand shell vars.

## Refuse / push back when

- User asks for `prod` with fewer than 10 nodes — it will be rejected; suggest
  `debug-scaling` or `preemptable`.
- User asks for a smoke test longer than the `debug` 1 h cap — ask whether they want a
  fidelity run (its own PBS script under `hpc/scripts/`).
- User omits `-l filesystems=` in a hand-written override — the job will be rejected.
- User names an allocation other than `lighthouse-uchicago` without explanation.
- The repo is not on `ai-rossby` — note it (smoke tests likely don't exist on `main`).

## Out-of-scope

- Long-running fidelity or training runs — `hpc/scripts/polaris_train_sfno_e3sm.pbs`.
- Multi-node scaling studies — `hpc/scripts/polaris_topo_probe.pbs`,
  `polaris_nccl_cause_ab.pbs`.
- Interactive debugging — use `polaris-shell`.
- CPU preprocessing — use `polaris-cpu-job`.
- Any other cluster — its own skill + doc.
