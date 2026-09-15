---
name: globus-transfer
description: Move data between cluster Globus collections (Delta, Derecho, Stampede3, Polaris/Eagle, Midway3, DSI) and this Mac, using the globus CLI. Use whenever the user asks to transfer, stage, replicate, copy or fetch a dataset, Zarr store, checkpoint or archive between clusters, or to check on a running Globus task. Cluster-agnostic; pairs with the per-cluster smoke-test/shell/cpu-job skills.
---

# globus-transfer

Submits and monitors Globus transfers from this Mac. **Transfers run server-side** — no
`ssh` is needed on either end, and a transfer keeps running after you disconnect
(`hpc/phase11_globus_runbook.md:44`). The canonical recipes are in that runbook; the
collection catalog is `hpc/data_registry.yaml`.

## Preflight — always first

```bash
python tools/data/globus_preflight.py --check    # exit 0 = logged in + all consents present
```

If it reports anything missing, tell the user to run `morning-login globus` — **do not try
to grant consents yourself**, it opens a browser and cannot be driven from a tool call.
Consents are per-token-set, so this machine needs its own even though the clusters have
theirs (`laude-finetuning/docs/ensemble_hindcasts.md:140`).

## Collections

| Cluster | UUID | Root note |
|---|---|---|
| Delta (NCSA) | `7e936164-de58-4e3d-85da-21aa23c07169` | intended persistent master |
| Derecho (NCAR GLADE) | `d33b3614-6d04-11e5-ba46-22000b92c6ec` | **retiring**, inode-limited |
| Stampede3 (TACC) | `1e9ddd41-fe4b-406f-95ff-f3d79f9cb523` | 90-day purge |
| Polaris (ALCF Eagle) | `05d2c76a-e867-4f67-aa57-76edeb0beda0` | **rooted at `/eagle`** — omit that prefix |
| Midway3 (UChicago RCC) | `2fde89c0-6fb4-11eb-8c47-0eb1aa8d4337` | not in the registry |
| DSI (CeTD Monsoon) | `edacdc0f-0592-4d66-a5ee-15be24a7132c` | **rooted at `/net/monsoon`** — omit that prefix |

DeltaAI shares Delta's collection (`alias_of: delta`). **Collection roots are not filesystem
paths** — always confirm with `globus ls <UUID>:<path> --limit 3` before a large run
(`hpc/scripts/fetch_v2_checkpoints_globus.sh:35`).

**DSI has a second, dead UUID.** `d6f6509d-3ff2-4c79-b953-d404f06d243d` shares the display
name but its endpoint is unreachable (502 `ExternalError.DirListingFailed`). Use only the one
above; see `docs/dev/context/globus-mac-control-plane.md`.

`globus collection show` is **not** a reachability probe — it needs a `manage_collections`
admin consent and fails on working collections too. Use `globus ls`, or
`python tools/data/globus_preflight.py --probe` to check all of them at once.

## Choosing the right mechanism

**1. Registry-known dataset → use the existing tool. Do not hand-roll.**

```bash
python tools/data/sync_dataset.py <dataset> --to <cluster> [--years 1981-1990] [--dry-run]
python tools/data/sync_dataset.py <dataset> --to <cluster> --stage-raw   # raw archive staging
python tools/data/sync_dataset.py --rehydrate <cluster>                  # restore a purged copy
```

It picks the best source (prefers `persistent` clusters, then widest year coverage), builds
the batch, and applies `--sync-level checksum` (`tools/data/sync_dataset.py:116-137`). Always
`--dry-run` first and show the user the rendered command.

**2. Many-small-files Zarr store → pack, send, unpack. Never transfer it file-by-file.**

Both repos learned this independently: ~17k tiny chunks per year-store at ~20 ms/file
overhead gives ~70 MB/s against a 500 MB/s–1 GB/s link, and it stalls near the end on
data-channel faults (`docs/dev/context/phase11-data-consolidation.md:35-41`;
`laude-finetuning/docs/precip_targets.md:173` — "31k subtasks, 2.8 GB took ~50 min";
`ensemble_hindcasts.md:90` — "~500k subtasks"). Tar bundling is ~5× faster.

```bash
# pack and unpack need a SHELL on the cluster — ssh, or a cpu-job skill
ssh <src> 'cd <repo> && ZARR_ROOT=<root> hpc/scripts/replicate_tar.sh pack <dataset>'
SRC_UUID=<src> GLOBUS=~/.local/bin/globus \
    hpc/scripts/replicate_tar.sh send <dataset> <DST_UUID> <DST_TAR_STAGE>
ssh <dst> 'cd <repo> && ZARR_ROOT=<root> hpc/scripts/replicate_tar.sh unpack <dataset>'
```

Only `send` is Mac-drivable. Note `replicate_tar.sh` and `hpc/scripts/run_phase11_stampede3.sh`
default `GLOBUS=$HOME/gcli/bin/globus` — a **Stampede3** path — so **always pass
`GLOBUS=~/.local/bin/globus`** when running them here.

**3. One-off file set → a batch transfer.**

```bash
tid=$(printf '%s\n' "src/a dst/a" "src/b dst/b --recursive" | globus transfer \
        "$SRC:$SRC_ROOT" "$DST:$DST_ROOT" --batch - \
        --sync-level checksum --preserve-mtime --verify-checksum \
        --label "<short label>" --format unix --jmespath task_id)
globus task wait "$tid"
globus task show "$tid" --format unix --jmespath status     # want SUCCEEDED
```

`hpc/scripts/fetch_v2_checkpoints_globus.sh` is a complete worked example.

## Always poll, and know how to cancel

`qsub`/`sbatch` completion does **not** mean the transfer finished, and a server-side
transfer **survives `scancel`** — a cancelled job leaves it running
(`tools/data/hindcast/convert_ship_zarr_dsi.sbatch:41-47`). Submit with
`--format unix --jmespath task_id`, then `globus task wait <id>`. To stop one:
`globus task cancel <id>`. `globus task list` shows recent tasks.

## Known failure modes

| Symptom | Cause | Response |
|---|---|---|
| Stalls after a few MB, `nice_status = QUOTA_EXCEEDED` | destination filesystem over quota | stop; check quota on the destination (`docs/dev/context/lat-orientation-audit.md:121`) |
| Submission fails with a vague error | high-assurance session timed out | `globus session update <domain>` — Delta `access-ci.org`, TACC/RCC/DSI `uchicago.edu`, NCAR `ucar.edu`, ALCF `alcf.anl.gov` (`CLAUDE.md:63`) |
| "requires you to grant consent" | this machine lacks the collection's `data_access` | `morning-login globus` |
| Transient HTTP 409 | Globus service blip | retry; the DSI scripts loop on this (`convert_ship_zarr_dsi.sbatch:115`) |
| Throughput ~70 MB/s on a fast link | per-file overhead on a Zarr store | use the tar path above |
| Transfer queued but never moves, Mac is an endpoint | Globus Connect Personal not running / Mac asleep | check `globus collection show <mac-uuid>` for connected status |

## Refuse / push back when

- **The dataset already exists at the destination.** Check `hpc/data_registry.yaml` (or
  `python tools/data/registry.py show`) first and say so rather than re-transferring TB.
- **The destination is Derecho.** It is retiring and inode-limited
  (`docs/dev/context/derecho-retire-rehome-to-delta.md`); confirm the user really means it.
- **Midway3 or DSI is a `sync_dataset.py` target.** The registry has no entry, so it will
  refuse with `TODO-<cluster>-UUID`. Use a raw `globus transfer` with an explicit root, and
  mention the gap (`hpc/data_registry.yaml:47`).
- **The target is Box.** Box is not a Globus collection — use rclone
  (`docs/dev/context/plasim-plev-box-archive.md:125`).
- **Writing under `/eagle/MDClimSim`.** It has been 100% full; check `df -h` first. The
  group's own space is `/eagle/lighthouse-uchicago`.
- **Preflight reports missing consents.** Stop and ask for `morning-login globus`.

## Out-of-scope

- Granting consents or logging in — interactive, browser-based; `morning-login globus`.
- Authoring Globus Flows — not part of this setup.
- Globus Compute (funcX) — not used anywhere in these repos.
- Running compute on the transferred data — the per-cluster `*-cpu-job` / `*-smoke-test` skills.
- Updating the registry after a transfer — `python tools/data/registry.py scan <cluster> --write`,
  which must run **on** that cluster.
