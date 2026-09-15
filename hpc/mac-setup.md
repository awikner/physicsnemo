# Mac-side setup — one-command-per-day multi-cluster access

The personal Mac is the single place code is written; every HPC cluster in
Phase 9 is reached from here over SSH. This doc is the **canonical, reproducible
record** of the Mac-side configuration: the SSH client config, the
`morning-login` helper, and the ssh-agent / GitHub-key setup.

Nothing here lives in the repo except this file. The actual `~/.ssh/config`,
`~/.ssh/controlmasters/`, and `~/.local/bin/morning-login` are user-local and are
recreated from the templates below.

The design goal: **authenticate once per cluster per day**, then every `ssh`,
`scp`, `rsync`, and `git` operation for the next 24 hours reuses that
connection with no further MFA/DUO prompts. This is what makes
`sync-all-clusters.sh` and the per-cluster Claude skills usable without a
password prompt on every command.

---

## How it works

Two SSH features do the heavy lifting:

- **`ControlMaster` + `ControlPersist 24h`** — the first `ssh <cluster>`
  authenticates and opens a *master* connection whose control socket lives in
  `~/.ssh/controlmasters/`. Every later `ssh <cluster>` (from any process on
  the Mac — including Claude's Bash tool) rides that socket instead of
  re-authenticating. The master lingers 24 h after the last client detaches,
  so one morning login covers a full workday.
- **`ForwardAgent yes`** — the Mac's `ssh-agent` (holding your GitHub key) is
  exposed on the remote host, so `git pull` / `git clone` on a cluster
  authenticates to GitHub with the Mac's key. No per-cluster GitHub key needed.

---

## One-time setup

```bash
# 1. Control-socket directory (private).
mkdir -p ~/.ssh/controlmasters && chmod 700 ~/.ssh/controlmasters

# 2. ~/.local/bin for the morning-login helper.
mkdir -p ~/.local/bin

# 3. (Optional) put ~/.local/bin on PATH so you can type `morning-login` directly.
#    Login shell here is bash, so this goes in ~/.bash_profile:
#      export PATH="$HOME/.local/bin:$PATH"
#    Until then, invoke it by full path: ~/.local/bin/morning-login

# 4. Load the GitHub key into the agent, persisted in the macOS Keychain
#    (survives reboots — only needed once):
ssh-add --apple-use-keychain ~/.ssh/id_ed25519
ssh-add -l                       # should now list your key
```

---

## SSH config (`~/.ssh/config`)

The Phase 9 workflow adds **seven short-name aliases** — `delta`, `deltaai`,
`stampede3`, `derecho`, `midway3`, `dsi`, `polaris` — each carrying the ControlMaster
persistence settings. These aliases are what `morning-login` and
`sync-all-clusters.sh` target.

> **Placement note.** These blocks coexist with any existing full-hostname or
> compute-node entries in your `~/.ssh/config`. Put them **above** the trailing
> `Host *` catch-all so their per-host options win (SSH is first-match-wins per
> option). The short aliases don't collide with full-hostname entries, so both
> forms keep working.

```sshconfig
# ═══ Phase 9 cluster aliases (morning-login / sync-all-clusters.sh) ═══════════
# Short-name aliases with ControlMaster persistence. `ssh <alias>` reuses one
# authenticated connection for 24 h, so MFA/DUO prompts fire once per day.

Host delta
  HostName login.delta.ncsa.illinois.edu
  User awikner
  ForwardAgent yes
  ControlMaster auto
  ControlPath ~/.ssh/controlmasters/%r@%h:%p
  ControlPersist 24h
  ServerAliveInterval 60
  ServerAliveCountMax 3

Host deltaai
  HostName dtai-login.delta.ncsa.illinois.edu
  # NB: login.deltaai.ncsa.illinois.edu has no DNS record; dtai-login is the real login node.
  User awikner
  ForwardAgent yes
  ControlMaster auto
  ControlPath ~/.ssh/controlmasters/%r@%h:%p
  ControlPersist 24h
  ServerAliveInterval 60
  ServerAliveCountMax 3

Host stampede3
  HostName stampede3.tacc.utexas.edu
  User awikner
  ForwardAgent yes
  ControlMaster auto
  ControlPath ~/.ssh/controlmasters/%r@%h:%p
  ControlPersist 24h
  ServerAliveInterval 60
  ServerAliveCountMax 3

Host derecho
  HostName derecho.hpc.ucar.edu
  User awikner
  ForwardAgent yes
  ControlMaster auto
  ControlPath ~/.ssh/controlmasters/%r@%h:%p
  ControlPersist 24h
  ServerAliveInterval 60
  ServerAliveCountMax 3

Host midway3
  HostName midway3.rcc.uchicago.edu
  User awikner
  ForwardAgent yes
  ControlMaster auto
  ControlPath ~/.ssh/controlmasters/%r@%h:%p
  ControlPersist 24h
  ServerAliveInterval 60
  ServerAliveCountMax 3

Host dsi
  HostName login.ds.uchicago.edu
  # fe01/fe02 direct SSH retired 2026-06-08; login.ds.uchicago.edu is the required load balancer.
  User awikner
  ForwardAgent yes
  ControlMaster auto
  ControlPath ~/.ssh/controlmasters/%r@%h:%p
  ControlPersist 24h
  ServerAliveInterval 60
  ServerAliveCountMax 3

Host polaris
  HostName polaris.alcf.anl.gov
  User awikner
  ForwardAgent yes
  ControlMaster auto
  ControlPath ~/.ssh/controlmasters/%r@%h:%p
  # `yes` (persist until closed), NOT 24h: ALCF MFA is a single-use token, so a
  # master expiring mid-day costs another token. See hpc/polaris.md.
  ControlPersist yes
  ServerAliveInterval 60
  ServerAliveCountMax 3
```

**Polaris needs one extra edit.** Roughly twenty compute-node blocks elsewhere in the
config reach Polaris via `ProxyJump awikner@polaris.alcf.anl.gov` — the *full hostname*,
not the alias. Add `ControlMaster auto` + the same `ControlPath` to the
`Host polaris.alcf.anl.gov` block so those jumps reuse the master the `polaris` alias
opened. Without it every `ssh x3006c0s13b1n0` authenticates afresh and burns another
single-use ALCF token:

```sshconfig
Host polaris.alcf.anl.gov
  HostName polaris.alcf.anl.gov
  ForwardX11 yes
  ForwardX11Trusted yes
  User awikner
  ControlMaster auto
  ControlPath ~/.ssh/controlmasters/%r@%h:%p
```

### Per-cluster auth mechanism

| Alias | HostName | First-of-day auth |
|---|---|---|
| `delta` | `login.delta.ncsa.illinois.edu` | NCSA identity + 2FA (Duo) |
| `deltaai` | `dtai-login.delta.ncsa.illinois.edu` | NCSA identity + 2FA (Duo) |
| `stampede3` | `stampede3.tacc.utexas.edu` | TACC: enter `password,TOTP` at the single password prompt (e.g. `mypass,123456`) |
| `derecho` | `derecho.hpc.ucar.edu` | NCAR identity + Duo |
| `midway3` | `midway3.rcc.uchicago.edu` | UChicago CNet + Duo |
| `dsi` | `login.ds.uchicago.edu` | SSH key (first-ever login uses CNet password) |
| `polaris` | `polaris.alcf.anl.gov` | ALCF: password + **single-use** MFA token (Mobile\_Pass / CRYPTOCard) |

---

## `morning-login` script

Establishes the ControlMaster connections for the day. Run it once each
morning; complete each cluster's MFA/DUO as it prompts. After that, all SSH /
SCP / rsync / git-over-SSH traffic to those clusters skips re-authentication
for 24 h.

Save as `~/.local/bin/morning-login`, `chmod +x`:

```bash
#!/usr/bin/env bash
# morning-login — establish ControlMaster connections to all HPC clusters.
# Run once per day. You will be prompted for MFA/DUO per cluster that requires
# it; after that all SSH/SCP/rsync commands skip re-authentication for 24 h.
#
# Usage:  morning-login [cluster …]
#   No args   → connects to all clusters.
#   With args → connects only to the named clusters (e.g. `morning-login deltaai midway3`).

set -euo pipefail
CLUSTERS=(delta deltaai stampede3 derecho midway3 dsi polaris)
targets=("${@:-${CLUSTERS[@]}}")

mkdir -p ~/.ssh/controlmasters

for c in "${targets[@]}"; do
    if ssh -O check "$c" &>/dev/null; then
        echo "[✓] $c — already connected"
    else
        printf "[…] %s — connecting\n" "$c"
        # -fNM: background after auth (-f), no remote command (-N), master (-M).
        # For MFA/DUO clusters the prompt fires before -f backgrounds the process.
        if ssh -fNM "$c"; then
            echo "    → OK"
        else
            echo "    → FAILED (check hostname / credentials)"
        fi
    fi
done
echo "Done."
```

Install (paste the script above into the file, then make it executable):

```bash
$EDITOR ~/.local/bin/morning-login       # paste the text above, save
chmod +x ~/.local/bin/morning-login
```

Typical morning:

```bash
~/.local/bin/morning-login            # all seven; complete each MFA as prompted
# or just the ones you need today:
~/.local/bin/morning-login deltaai midway3
```

---

## GitHub key forwarding

`ForwardAgent yes` makes the Mac's `ssh-agent` available on each cluster, so
`git` operations on a cluster use the Mac's GitHub key — no per-cluster key.

Confirm the key is loaded on the Mac:

```bash
ssh-add -l                        # should show your key
ssh-add --apple-use-keychain ~/.ssh/id_ed25519   # add if missing
```

Test from a cluster (run **on the remote host**, after logging in):

```bash
ssh -T git@github.com             # should say: Hi awikner! You've successfully authenticated…
```

---

## Managing ControlMaster connections

```bash
ssh -O check <alias>     # is the master live?  → "Master running (pid=…)"
ssh -O exit  <alias>     # close the master socket early
ls ~/.ssh/controlmasters # one socket file per live connection
```

If a cluster starts refusing new sessions or a socket goes stale (e.g. after a
laptop sleep / network change), `ssh -O exit <alias>` then re-run
`morning-login <alias>`.

---

## Security note on `ForwardAgent`

Agent forwarding exposes your loaded keys to the remote host's `ssh-agent`
socket while you're connected. That is acceptable for **trusted HPC login
nodes** (the whole point here is convenient GitHub access). **Never** enable
`ForwardAgent` for untrusted or shared jump hosts — a root user on the remote
can use the forwarded agent to authenticate as you elsewhere. The seven clusters
above are trusted; do not extend `ForwardAgent yes` to hosts you don't control
or trust.

---

## Local macOS Python environment

The Mac is where code is written, so it needs a working checkout — but **not** a
CUDA one. `hpc/install.md` covers the clusters only; this is the local recipe.

```bash
brew install uv
cd <repo>
uv sync --extra utils-extras --extra datapipes-extras --group dev
```

Deliberately **no** `cu12`/`cu129`/`cu13` extra: those are CUDA-only, mutually
exclusive via `[tool.uv] conflicts`, and will not resolve on macOS. This gives
the arm64 CPU/MPS build of torch inside the intentional `>=2.10,<2.11` ceiling.

### `sfno-extras` does not work on macOS

Note the command above omits `--extra sfno-extras`, which
`hpc/scripts/sync-all-clusters.sh` *does* pass on every cluster. It cannot be
installed on Apple Silicon:

- `torch-harmonics` >= 0.9.0 publishes **only** `manylinux_x86_64` wheels and
  ships **no source distribution**.
- The last version with an sdist is 0.8.1, but `sfno-extras` requires
  `torch-harmonics>=0.9.0`.

So no version satisfies both the pin and macOS/arm64, at any Python version.

Consequence: `physicsnemo.experimental.models.modulus_sfno.*` and
`physicsnemo.experimental.diffusion._spectral` / `._utils` cannot be **imported**
locally. Editing that code on the Mac is fine; executing it is not. The tests
that need it — `test/diffusion/test_rsi_spectral.py`,
`test_sphere_noise_generator.py`, `test_rsi_gpu_smoke.py`,
`test/tools/data/test_make_rsi_spectrum.py` — must run on a cluster.

Everything else works locally: datapipes, zarr/xarray/netCDF4 analysis, CPU
tests, plotting, notebooks. Training and GPU inference stay on the clusters,
reached via the aliases above.

### Python version

`.python-version` pins **3.12**, matching the `--python 3.12` that
`sync-all-clusters.sh` passes on every cluster. Do not raise it to 3.13:
`torch-harmonics` only has `cp311`/`cp312` ABI tags, so 3.13 cannot resolve the
SFNO stack on any platform.

### cartopy

Used by sibling repos; gated on `platform_machine != 'aarch64'`. Apple Silicon
reports `arm64`, so it *will* install. If a source build kicks in,
`brew install geos proj` first.

---

## Globus

Globus is how data moves between the clusters. Transfers run **server-side**, so the Mac is
a control plane: it submits and polls, and the bytes never pass through it (unless you
target the Mac's own collection — see below).

### One-time install

```bash
uv tool install globus-cli      # lands at ~/.local/bin/globus, already on PATH
globus version                  # note: `globus version`, not --version
globus login
```

`~/.local/bin/globus` is the path `hpc/scripts/fetch_v2_checkpoints_globus.sh` already
defaults to. There is no Homebrew formula or cask for globus-cli.

> Do **not** rely on `laude-finetuning/.venv/bin/globus`. It exists only because that repo
> lists `globus-cli` as a dependency and it vanishes on the next `uv sync`.

### Consents are per-token-set

This is the part that catches you on a new machine. A freshly installed CLI has **no**
consents even though every cluster is fully consented elsewhere — consents attach to the
token set, not the account (`laude-finetuning/docs/ensemble_hindcasts.md:140`). Without
them the first `globus transfer` of the day dies mid-call with *"requires you to grant
consent"*.

```bash
morning-login globus      # login if needed, then grant only what is missing
```

`globus` is a `morning-login` target but deliberately **not** in its `CLUSTERS` array: a
bare `morning-login` only prints a one-line advisory and never opens a browser, so it stays
usable from a script or an unattended agent. The logic lives in
`tools/data/globus_preflight.py`, which reads the collection UUIDs from
`hpc/data_registry.yaml` rather than keeping a second copy.

```bash
python tools/data/globus_preflight.py --check       # non-interactive, exit 1 if incomplete
python tools/data/globus_preflight.py --oneline     # the advisory line
python tools/data/globus_preflight.py --probe       # live `globus ls` against every collection
```

### Globus Timers consent is opt-in, and currently 502s

`globus session consent --timer-data-access <collection>` builds a doubly-nested scope
(`timer[transfer.all[*data_access]]`) and `auth.globus.org` returns **502 Bad Gateway** on
its authorization page as of 2026-09-15. It is upstream, not a config fault.

Timer consents are therefore **not** part of `morning-login globus`; pass `--with-timers`
to `globus_preflight.py` if you actually schedule recurring transfers. Ordinary
`globus transfer` never needs them.

### High-assurance sessions time out

Separate from consents, and the failure most likely to interrupt a long job. Refresh with
the domain that owns the collection:

Measured 2026-09-15 with `globus_preflight.py --identity-report` — **not one of these
collections is high-assurance**, and none has an authentication policy, so none constrains
which identity you use:

| Collection | HA | Session timeout | Policy | Identity it resolves to |
|---|---|---|---|---|
| NCSA Delta / DeltaAI | no | 264h | none | `awikner@access-ci.org` |
| TACC Stampede3 | no | 264h | none | `awikner@uchicago.edu` |
| NCAR GLADE (Derecho) | no | 720h | none | `awikner@identity.7a577b.6fbd.data.globus.org` |
| ALCF Eagle (Polaris) | no | 176h | none | `awikner@alcf.anl.gov` |
| UChicago RCC Midway3 | no | 264h | none | `awikner@uchicago.edu` |
| UChicago DSI | no | 264h | none | `awikner@uchicago.edu` |

So `globus session update` is normally unnecessary here — the "high-assurance sessions time
out" warning in older docs does not currently apply. Don't take that as permanent: sites
change policy, so re-run `--identity-report` rather than trusting this table.

**NCAR is the exception.** There is no `ucar.edu` Globus identity, so
`globus session update ucar.edu` fails outright. NCAR issues identities through a
Globus-hosted OIDC provider ("NCAR OIDC Authentication") whose domain is an opaque
per-IdP subdomain, e.g. `identity.7a577b.6fbd.data.globus.org`. Don't hardcode it —
`globus_preflight.py --check` resolves each cluster's identity by IdP name and prints the
exact `globus session update <domain>` to run.

### Collection roots are not filesystem paths

ALCF Eagle is rooted at `/eagle`, so destination paths **omit** that prefix; DSI's monsoon
collection is rooted at `/net/monsoon`. Confirm with `globus ls <UUID>:<path> --limit 3`
before any large run.

### Scripts that need `GLOBUS=` overridden here

`hpc/scripts/replicate_tar.sh` and `hpc/scripts/run_phase11_stampede3.sh` default to
`$HOME/gcli/bin/globus` — a **Stampede3** path. From the Mac, pass
`GLOBUS=~/.local/bin/globus`. `tools/data/sync_dataset.py` and
`hpc/scripts/stage_amip_dailyavg_to_delta.sh` use bare `globus` from `PATH` and need no
change.

### Globus Connect Personal (the Mac as a collection)

Only needed for local↔cluster transfers; cluster↔cluster needs nothing but the CLI. There
is no Homebrew cask, so:

```bash
globus gcp create mapped "Alexanders Mac mini"   # prints a setup key
```

Then install Globus Connect Personal for macOS from
<https://downloads.globus.org/globus-connect-personal/mac/installers/>, launch it, and paste
the setup key.

**Restrict what it exposes — the default is `$HOME` read-write**, which puts
`~/Documents/UChicago/repos`, `~/Dropbox` and (almost) `~/.ssh` on a network-reachable
collection. On **macOS this is NOT `~/.globusonline/lta/config-paths`** (that is the Linux
mechanism and is silently ignored); it is the `GC_RESTRICTED_PATHS` key in
`~/Library/Preferences/org.globusonline.Globus-Connect.plist`, editable from the GUI's
Preferences → Access tab or with `defaults`:

```bash
osascript -e 'quit app "Globus Connect Personal"'
defaults export org.globusonline.Globus-Connect - > /tmp/gcp.plist
# set GC_RESTRICTED_PATHS to {"/Users/<you>/Globus": [True, False]}   # [writable, shareable]
defaults import org.globusonline.Globus-Connect /tmp/gcp.plist
open -a "Globus Connect Personal"
```

Verify GCP regenerated its config, then confirm the blast radius:

```bash
grep -o 'restrict_paths.*' ~/.globusonline/lta/gridftp.conf
#   want: restrict_paths rw/Users/<you>/Globus,n~/.*,n~/Library
globus ls <mac-uuid>:/~/            # should list ONLY Globus/
globus ls <mac-uuid>:/~/Dropbox/    # should fail
```

GCP only reads this at startup, so it must be restarted for a change to take effect.

Two operational caveats:

- **GCP must be running for a transfer to move.** It is a GUI app; if it is not up, a
  transfer targeting the Mac queues and silently stalls rather than failing fast. Check with
  `globus collection show <mac-uuid>`.
- **The endpoint goes offline when the Mac sleeps.** Set System Settings → Energy to prevent
  sleep before relying on an overnight transfer.

### Driving transfers

The `globus-transfer` Claude skill wraps all of the above, including the rule that a Zarr
store must be tar-bundled rather than transferred file-by-file (~17k tiny chunks per
year-store collapses throughput to ~70 MB/s). See `hpc/phase11_globus_runbook.md` for the
full consolidation recipes.
