<!--
SPDX-FileCopyrightText: Copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES.
SPDX-FileCopyrightText: Copyright (c) 2026 The University of Chicago.
SPDX-FileCopyrightText: All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Globus from the Mac: consents, the DSI collection, and the timer 502

Set up 2026-09-15 on the Mac mini workstation. Closes the Phase-10 deferred item
in `docs/dev/phase9_implementation_plan.md`. Mac-side install steps live in
`hpc/mac-setup.md` § Globus; the transfer recipes are in
`hpc/phase11_globus_runbook.md`.

## Consents are per-token-set — a new machine starts with none

This is the thing that wastes an afternoon. A freshly installed `globus-cli` has
**no** consents even though every cluster collection is fully consented from
another machine: consents attach to the *token set*, not the account. The
symptom is the first `globus transfer` of the day failing mid-call with
*"requires you to grant consent"*.

`tools/data/globus_preflight.py` makes this a preflight rather than a surprise.
It reads collection UUIDs from `hpc/data_registry.yaml` (via `registry.load()`
and `resolve_cluster()`, so `deltaai` folds into `delta`), diffs them against
the consents actually granted, and requests only the gap — as a single
`globus session consent` call with all the `data_access` scopes nested in one
bracket, so one browser round trip covers every collection.

```bash
morning-login globus                                  # login + grant what's missing
python tools/data/globus_preflight.py --check         # non-interactive, exit 1 if incomplete
python tools/data/globus_preflight.py --probe         # authoritative: live `globus ls` per collection
```

`globus` is a `morning-login` target but deliberately **not** in its `CLUSTERS`
array — a bare `morning-login` only prints a one-line advisory and never opens a
browser, so it stays safe in scripts and unattended agent runs.

## The DSI collection: two UUIDs, one of them dead

`tools/data/hindcast/{ship_convert_dsi.sh, convert_ship_dsi.sbatch,
convert_ship_zarr_dsi.sbatch}` all hardcoded
`d6f6509d-3ff2-4c79-b953-d404f06d243d` for "CeTD Group Monsoon Storage". **That
endpoint is dead** — `globus ls` returns

```
HTTP status: 502
code:        ExternalError.DirListingFailed
message:     Error listing directory '/' ... Command Failed: Error (connect)
```

The working collection, same display name, is
**`edacdc0f-0592-4d66-a5ee-15be24a7132c`** — it lists real content
(`Diana/`, `PlaSim/`, `S2S/`, …). `laude-finetuning/docs/ensemble_hindcasts.md:136`
already said as much ("the only functional DSI collection"); physicsnemo's copy
was simply stale. All three scripts were repointed 2026-09-15. Do not
reintroduce the old UUID.

Note `globus collection show` is **not** a usable reachability probe: it needs a
`manage_collections` consent (an admin scope) and fails with `MissingLoginError`
on both UUIDs regardless of whether the endpoint works. Use `globus ls`.

## Globus Timers consent 502s upstream

`globus session consent --timer-data-access <collection>` generates a
doubly-nested scope:

```
https://auth.globus.org/scopes/524230d7-.../timer[urn:globus:auth:scope:transfer.api.globus.org:all[*https://auth.globus.org/scopes/<collection>/data_access]]
```

As of 2026-09-15 `auth.globus.org` returns **502 Bad Gateway** on the
authorization page for that scope shape (observed with the Stampede3
collection). It is upstream, not a config problem.

Timer consents are therefore **opt-in** (`--with-timers`), not part of the
default `--fix`. Two reasons beyond the 502: each collection is a separate
browser round trip (seven of them), and a timer consent is only needed if you
actually schedule recurring transfers. Ordinary `globus transfer` does not touch
it.

## Session identities — measured, not inferred

Run this rather than guessing; it queries each collection's own auth
requirements from the Transfer API and joins them against your session:

```bash
python tools/data/globus_preflight.py --identity-report
```

Result 2026-09-15:

| Cluster | HA | Session timeout | Policy | Backing identity | Mapped `/~/` |
|---|---|---|---|---|---|
| delta | no | 264h | none | `awikner@access-ci.org` | user home |
| deltaai | no | 264h (inherits delta) | none | `awikner@access-ci.org` | shares delta |
| derecho | no | **720h** | none | `awikner@identity.7a577b.6fbd.data.globus.org` | user home |
| stampede3 | no | 264h | none | `awikner@uchicago.edu` | user home (`gcli/` …) |
| midway3 | no | 264h | none | `awikner@uchicago.edu` | user home (`awikner-University of Chicago/` …) |
| dsi | no | 264h | none | `awikner@uchicago.edu` | collection root — group storage, no per-user home |
| this-mac | no | — | none | (local GCP) | `Globus/` |

**The headline: not one of these collections is high-assurance.** All report
`high_assurance: false` and `authentication_policy_id: null`. A collection with
no policy constrains no identity, so any linked identity in the set works and
`globus session update` is effectively moot. The "high-assurance sessions time
out" warning carried in older docs and in
`hpc/scripts/{fetch_v2_checkpoints_globus.sh, run_phase11_stampede3.sh}` does not
currently apply. Treat that as a snapshot, not a law — sites change policy, which
is why this is a command rather than a hardcoded table.

Consequence for the preflight: the stale-session threshold is now taken from each
collection's own `authentication_timeout_mins` (176h–720h) instead of a guessed
8h, which was crying wolf by a factor of 20–90. Aliased clusters inherit their
canonical collection's timeout via `registry.resolve_cluster` (`deltaai` → `delta`).

### NCAR is not `ucar.edu`

`globus get-identities awikner@ucar.edu` → `NO_SUCH_IDENTITY`, likewise
`ncar.ucar.edu` and `cisl.ucar.edu`. NCAR issues identities through a
Globus-hosted OIDC provider ("NCAR OIDC Authentication") whose domain is an
opaque per-IdP subdomain. So `globus session update ucar.edu` could never have
worked; `hpc/scripts/fetch_v2_checkpoints_globus.sh` advised it and was corrected
2026-09-15.

`globus_preflight.py` therefore does **not** hardcode that domain.
`SESSION_IDENTITY` maps each cluster to
`(preferred_domain_or_None, idp_display_name_substring)` and resolves the real
identity at runtime from `globus whoami --linked-identities` — exact domain
first, then IdP display-name match, which is what finds NCAR.

Implementation note: `globus session show` is keyed by identity **UUID** and
carries no username, so a domain can only be recovered by joining against the
linked-identity set. An earlier version of this note claimed Derecho worked "off
a cached token" with no NCAR identity present — wrong; the identity is linked and
in session, the lookup was searching for the wrong domain string.

`awikner@ncsa.illinois.edu` and `awikner@nersc.gov` are linked but usually absent
from the session. Neither matters: Delta maps via `access-ci.org`, and NERSC
collections are not used by this tooling.

### Useful raw probes

```bash
# Does this collection require a particular identity?
globus api transfer GET /v0.10/endpoint/<uuid> --allow-errors   # high_assurance,
#   authentication_timeout_mins, authentication_policy_id
# If a policy IS attached, what does it permit?
globus api auth GET /v2/api/policies/<policy_id> --allow-errors # domain_constraints_include
# Which local account do you map to?
globus ls <uuid>:/~/                                            # your home on that collection
# Is it actually reachable (data_access consent good)?
globus ls <uuid>:/
```

Note `globus collection show` is **not** a reachability probe — it needs a
`manage_collections` admin consent and fails with `MissingLoginError` on working
collections.

## Personal endpoints on this account

Five GCP mapped collections now exist: `Alexander-PC` (Windows desktop),
`Alexanders-PC-wsl` (the retired WSL box), `awikner-DSI-Globus`, `Macbook-Pro`,
and `Alexanders-Mac-Mini` (this machine). **Keep all of them** — per the user
2026-09-15, the older ones stay live even though those machines are retired. Do
not propose deleting them again.

Rather than hardcode a UUID for the Mac mini, `globus_preflight.py:local_gcp()`
reads `~/.globusonline/lta/client-id.txt` — the same file
`globus_sdk.LocalGlobusConnectPersonal()` uses. It stays silent until Globus
Connect Personal is installed and then picks the endpoint up automatically. The
Mac mini's collection is `284aa31d-b139-11f1-bc1b-02ce27bde401`. A GCP collection
needs **no** `data_access` consent (it is not a GCSv5 mapped collection), so the
preflight exempts it — demanding one is a false positive.

### Restricting what GCP exposes is a plist, not `config-paths`

GCP's default is **`$HOME` read-write**, which publishes
`~/Documents/UChicago/repos` and `~/Dropbox` on a network-reachable collection
(`~/.*` and `~/Library` are denied by default, so `.ssh` is incidentally safe).

On macOS the knob is **not** `~/.globusonline/lta/config-paths` — that is the
Linux mechanism and is silently ignored; writing it has no effect. It is the
`GC_RESTRICTED_PATHS` key of
`~/Library/Preferences/org.globusonline.Globus-Connect.plist`, a dict of
`path -> [writable, shareable]`, driven by the GUI's Preferences → Access tab.
Edit it with `defaults export` / `defaults import` (so `cfprefsd` stays in sync),
then **restart GCP** — it only reads the setting at startup.

The generated result is visible in `~/.globusonline/lta/gridftp.conf`:

```
restrict_paths rw/Users/alexander/Globus,n~/.*,n~/Library
```

That file is GCP-generated and marked "do not edit"; it is the thing to check to
confirm a change actually took.
