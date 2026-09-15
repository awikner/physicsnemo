#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright (c) 2026 The University of Chicago.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Globus preflight — verify (and optionally grant) everything the CLI needs.

Consents in Globus are **per-token-set**, so a freshly installed CLI has none of
them even when another machine is fully consented. Without them the first
``globus transfer`` of the day fails mid-call with *"requires you to grant
consent"*. This checks for that condition up front.

    globus_preflight.py --check      # non-interactive; exit 1 if anything missing
    globus_preflight.py --oneline    # one advisory line for morning-login
    globus_preflight.py --fix        # request only what is missing (opens a browser)

``--check`` never opens a browser, so it is safe to run from an unattended
agent or a login script. Only ``--fix`` authenticates.

Collection UUIDs come from ``hpc/data_registry.yaml`` via ``registry.load()``;
see ``EXTRA_COLLECTIONS`` for the two clusters not yet in the registry.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import registry  # noqa: E402  (load, resolve_cluster)

# --------------------------------------------------------------------------- #
# What "all possible Globus interactions" means here
# --------------------------------------------------------------------------- #
TRANSFER_ALL = "urn:globus:auth:scope:transfer.api.globus.org:all"
# The local Globus Connect Personal collection. GCP is not a GCSv5 mapped
# collection, so it needs NO `data_access` consent — `globus ls` against it works
# on the base transfer scope alone. Demanding one is a false positive.
LOCAL_KEY = "this-mac"
VIEW_CONSENTS = "urn:globus:auth:scope:auth.globus.org:view_consents"
DATA_ACCESS = "https://auth.globus.org/scopes/{uuid}/data_access"

# Collections used by the repo's tooling that are NOT in hpc/data_registry.yaml.
# data_registry.yaml:47 flags this gap ("midway3, dsi — add {data_root,
# globus_collection} when data is placed there"). They live here rather than in
# the registry because a registry entry also wants a data_root, which we do not
# have. Moving them into the registry is the better long-term fix.
EXTRA_COLLECTIONS = {
    # docs/dev/context/plan-2026-07-hindcasts-archesweather.md:538
    "midway3": "2fde89c0-6fb4-11eb-8c47-0eb1aa8d4337",
    # DSI "CeTD Group Monsoon Storage". Confirmed by the user 2026-09-15 and
    # verified with `globus ls`: this UUID lists real content.
    #
    # A second UUID, d6f6509d-3ff2-4c79-b953-d404f06d243d, used to be hardcoded in
    # tools/data/hindcast/{ship_convert_dsi.sh, convert_ship_dsi.sbatch,
    # convert_ship_zarr_dsi.sbatch}. It is a DEAD endpoint — `globus ls` returns
    # HTTP 502 ExternalError.DirListingFailed "Error (connect)". All three were
    # repointed here on 2026-09-15; do not reintroduce it.
    "dsi": "edacdc0f-0592-4d66-a5ee-15be24a7132c",
}

# Which linked identity backs each collection, for `globus session update`.
#
# Do NOT key this on domain alone. NCAR does not issue `ucar.edu` Globus
# identities: it uses a Globus-hosted OIDC provider whose domain is an opaque
# per-IdP subdomain (e.g. identity.7a577b.6fbd.data.globus.org). So each entry is
# (preferred_domain_or_None, idp_display_name_substring) and the real domain is
# resolved at runtime from `globus whoami --linked-identities`.
#
# Sources: CLAUDE.md:63, docs/dev/context/phase11-data-consolidation.md:27-31,
# and the identity set observed on this account 2026-09-15.
SESSION_IDENTITY = {
    "delta": ("access-ci.org", "ACCESS CI"),
    "deltaai": ("access-ci.org", "ACCESS CI"),
    "stampede3": ("uchicago.edu", "University of Chicago"),
    "polaris": ("alcf.anl.gov", "Argonne LCF"),
    # `globus session update ucar.edu` FAILS — there is no such identity.
    # hpc/scripts/fetch_v2_checkpoints_globus.sh used to advise it.
    "derecho": (None, "NCAR"),
    # Inferred: both are UChicago, neither is documented upstream.
    "midway3": ("uchicago.edu", "University of Chicago"),
    "dsi": ("uchicago.edu", "University of Chicago"),
}

# Advisory threshold for high-assurance session age. Not a hard rule: the real
# timeout is set by each collection's authentication policy and is not
# discoverable from here.
DEFAULT_MAX_SESSION_AGE_H = 8


# --------------------------------------------------------------------------- #
# globus CLI plumbing
# --------------------------------------------------------------------------- #
def globus_bin() -> str:
    """Locate the CLI. $GLOBUS wins, matching hpc/scripts/*.sh convention."""
    if os.environ.get("GLOBUS"):
        return os.environ["GLOBUS"]
    found = shutil.which("globus")
    if found:
        return found
    raise SystemExit(
        "globus CLI not found on PATH. Install with:  uv tool install globus-cli\n"
        "(or set GLOBUS=/path/to/globus)"
    )


def run(args: list[str], *, check: bool = False) -> tuple[int, str, str]:
    p = subprocess.run(
        [globus_bin(), *args], capture_output=True, text=True, check=False
    )
    if check and p.returncode != 0:
        raise SystemExit(f"globus {' '.join(args)} failed:\n{p.stderr.strip()}")
    return p.returncode, p.stdout, p.stderr


def run_json(args: list[str]) -> tuple[int, object]:
    rc, out, _ = run([*args, "-F", "json"])
    if rc != 0:
        return rc, None
    try:
        return rc, json.loads(out)
    except json.JSONDecodeError:
        return 1, None


# --------------------------------------------------------------------------- #
# Collections
# --------------------------------------------------------------------------- #
def collections() -> dict[str, str]:
    """cluster -> collection UUID, from the registry plus EXTRA_COLLECTIONS."""
    out: dict[str, str] = {}
    try:
        reg = registry.load()
    except (OSError, KeyError) as e:  # registry absent/unreadable is not fatal
        print(f"warn: could not read data_registry.yaml ({e}); using extras only")
        reg = {"clusters": {}}

    for name in reg.get("clusters", {}):
        canon, info = registry.resolve_cluster(reg, name)
        uuid = info.get("globus_collection")
        # resolve_cluster folds deltaai -> delta, so aliases collapse naturally.
        if uuid and not uuid.startswith("TODO-"):
            out[canon] = uuid
    out.update(EXTRA_COLLECTIONS)
    gcp = local_gcp()
    if gcp:
        out[LOCAL_KEY] = gcp
    return out


def local_gcp() -> str | None:
    """The Globus Connect Personal endpoint UUID for THIS machine, or None.

    GCP writes its endpoint id to ~/.globusonline/lta/client-id.txt; this is the
    same file globus_sdk.LocalGlobusConnectPersonal() reads. Auto-detecting beats
    hardcoding a UUID: it just works once GCP is installed, and stays silent
    until then.
    """
    f = Path.home() / ".globusonline" / "lta" / "client-id.txt"
    try:
        uuid = f.read_text().strip()
    except OSError:
        return None
    return uuid or None


def endpoint_info(uuid: str) -> dict:
    """The collection's own auth requirements, straight from the Transfer API.

    This is the authoritative source for whether a collection is high-assurance,
    how long its session lasts, and whether an authentication policy constrains
    which identity you may use. Measured beats inferred: as of 2026-09-15 every
    collection this repo uses reports high_assurance=False and
    authentication_policy_id=None, with timeouts of 176h-720h -- i.e. none of
    them actually require a `globus session update`.
    """
    rc, out, _ = run(["api", "transfer", "GET", f"/v0.10/endpoint/{uuid}", "--allow-errors"])
    if rc != 0:
        return {}
    try:
        d = json.loads(out)
    except json.JSONDecodeError:
        return {}
    return d if isinstance(d, dict) else {}


def policy_domains(policy_id: str) -> list[str]:
    """Domains an authentication policy permits, if one is attached."""
    rc, out, _ = run(
        ["api", "auth", "GET", f"/v2/api/policies/{policy_id}", "--allow-errors"]
    )
    if rc != 0:
        return []
    try:
        d = json.loads(out)
    except json.JSONDecodeError:
        return []
    pol = d.get("policy", d) if isinstance(d, dict) else {}
    return pol.get("domain_constraints_include") or []


def flow_scopes() -> dict[str, str]:
    """flow title -> its Globus Auth scope, read from the API (never built by hand)."""
    rc, data = run_json(["flows", "list"])
    if rc != 0 or not isinstance(data, dict):
        return {}
    scopes = {}
    for f in data.get("flows", []):
        # The flow object carries its own scope; do not construct it from the id.
        scope = f.get("globus_auth_scope")
        if scope:
            scopes[f.get("title") or f.get("id", "?")] = scope
    return scopes


# --------------------------------------------------------------------------- #
# Consent inspection
# --------------------------------------------------------------------------- #
def _walk_strings(obj) -> list[str]:
    """Collect every string in a nested structure.

    The consents response shape has changed across API versions, so rather than
    relying on a specific key path we harvest all strings and match scopes by
    membership. Over-collecting is harmless here.
    """
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        return [s for v in obj.values() for s in _walk_strings(v)]
    if isinstance(obj, list):
        return [s for v in obj for s in _walk_strings(v)]
    return []


def identity_id() -> str | None:
    rc, data = run_json(["whoami"])
    if rc != 0 or not isinstance(data, dict):
        return None
    for key in ("sub", "id", "identity_id"):
        if data.get(key):
            return data[key]
    return None


def granted_scopes(ident: str) -> tuple[set[str] | None, str]:
    """Return (granted scope strings, note). None means the check was unavailable."""
    rc, out, err = run(
        ["api", "auth", "GET", f"/v2/api/identities/{ident}/consents", "--allow-errors"]
    )
    if rc != 0:
        return None, f"consents API unavailable ({err.strip().splitlines()[-1:] or ''})"
    try:
        data = json.loads(out)
    except json.JSONDecodeError:
        return None, "consents API returned non-JSON"
    if isinstance(data, dict) and data.get("code") in {"FORBIDDEN", "UNAUTHORIZED"}:
        # The SDK notes view_consents is needed for some consent reads.
        return None, f"consents API denied: grant once with\n    globus session consent '{VIEW_CONSENTS}'"
    return set(_walk_strings(data)), ""


def probe_collection(uuid: str) -> tuple[bool, str]:
    """Fallback check: can we actually list this collection? Costs a round trip."""
    rc, _, err = run(["ls", f"{uuid}:/"])  # `globus ls` has no --limit
    if rc == 0:
        return True, "ok"
    low = err.lower()
    if "consent" in low:
        return False, "consent required"
    if "not found" in low or "does not exist" in low:
        return False, "collection not found"
    return False, err.strip().splitlines()[-1] if err.strip() else "unknown error"


# --------------------------------------------------------------------------- #
# Session freshness
# --------------------------------------------------------------------------- #
def session_state(max_age_h: float, timeouts: dict[str, float] | None = None) -> dict:
    """Resolve, per cluster, which identity backs its collection and its state.

    ``globus session show`` is keyed by identity UUID and carries no username, so
    the only way to recover a domain is to join it against
    ``globus whoami --linked-identities``.

    Per cluster the outcome is one of:
      ok          -- a suitable identity is linked and in the session
      stale       -- in session but authenticated longer ago than the threshold
                     (advisory only; the real timeout is per-collection policy)
      not_in_sess -- linked but absent from the session -> `session update <domain>`
      not_linked  -- no identity from that IdP exists at all -> must be linked
                     once, in the web app, before it can ever be used
    """
    rc_i, ids = run_json(["whoami", "--linked-identities"])
    rc_s, sess = run_json(["session", "show"])
    auths = sess.get("authentications", {}) if isinstance(sess, dict) else {}
    if rc_i != 0 or not isinstance(ids, list):
        return {}

    # Build the linked-identity table once.
    linked = []
    for i in ids:
        if not isinstance(i, dict):
            continue
        username = i.get("username") or ""
        if "@" not in username:
            continue
        entry = auths.get(i.get("sub"))
        auth_time = None
        if isinstance(entry, dict):
            try:
                auth_time = float(entry.get("auth_time") or 0) or None
            except (TypeError, ValueError):
                auth_time = None
        linked.append(
            {
                "username": username,
                "domain": username.rsplit("@", 1)[1],
                "idp": i.get("identity_provider_display_name") or "",
                "auth_time": auth_time,
            }
        )

    now = time.time()
    out: dict[str, dict] = {}
    for cluster, (pref_domain, idp_match) in sorted(SESSION_IDENTITY.items()):
        # Exact domain first, then fall back to matching the IdP display name —
        # which is what finds NCAR's opaque OIDC domain.
        cand = [x for x in linked if pref_domain and x["domain"] == pref_domain]
        if not cand:
            cand = [x for x in linked if idp_match.lower() in x["idp"].lower()]
        if not cand:
            out[cluster] = {"state": "not_linked", "idp": idp_match}
            continue
        # Prefer one that is actually in the session, then the freshest.
        cand.sort(key=lambda x: (x["auth_time"] is None, -(x["auth_time"] or 0)))
        best = cand[0]
        if best["auth_time"] is None:
            state = "not_in_sess"
            age = None
        else:
            age = (now - best["auth_time"]) / 3600
            # Prefer the collection's own authentication_timeout_mins over the
            # CLI default: the real windows are 176h-720h, so an 8h guess cries
            # wolf. Fall back to max_age_h only when the API says nothing.
            limit = (timeouts or {}).get(cluster) or max_age_h
            state = "stale" if age > limit else "ok"
        out[cluster] = {
            "state": state,
            "username": best["username"],
            "domain": best["domain"],
            "idp": best["idp"],
            "age_h": age,
            "limit_h": (timeouts or {}).get(cluster) or max_age_h,
        }
    return out


def session_problems(sess: dict) -> dict[str, list[str]]:
    """Group the per-cluster session states into the three reportable buckets."""
    buckets: dict[str, list[str]] = {"not_linked": [], "not_in_sess": [], "stale": []}
    for cluster, st in sess.items():
        if st["state"] in buckets:
            buckets[st["state"]].append(cluster)
    return buckets


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def gather(max_age_h: float, use_probe: bool) -> dict:
    cols = collections()
    ident = identity_id()
    if ident is None:
        return {"logged_in": False, "collections": cols}

    granted, note = granted_scopes(ident)
    flows = flow_scopes()

    required: dict[str, str] = {"transfer": TRANSFER_ALL}
    for cluster, uuid in cols.items():
        if cluster == LOCAL_KEY:
            continue  # GCP: no data_access scope exists for it
        required[f"data_access:{cluster}"] = DATA_ACCESS.format(uuid=uuid)
    for title, scope in flows.items():
        required[f"flow:{title}"] = scope

    missing: list[str] = []
    unknown: list[str] = []
    if granted is not None:
        blob = "\n".join(granted)
        for label, scope in required.items():
            if scope not in blob:
                missing.append(label)
    elif use_probe:
        note += "  falling back to per-collection probes"
        for cluster, uuid in cols.items():
            ok, why = probe_collection(uuid)
            if not ok:
                (missing if why == "consent required" else unknown).append(
                    f"data_access:{cluster} ({why})"
                )
    else:
        unknown = sorted(required)

    timeouts: dict[str, float] = {}
    for cluster, uuid in cols.items():
        if cluster == LOCAL_KEY:
            continue
        mins = endpoint_info(uuid).get("authentication_timeout_mins")
        if isinstance(mins, (int, float)) and mins > 0:
            timeouts[cluster] = mins / 60.0
    # Aliased clusters (deltaai -> delta) share a collection, so they share its
    # timeout; collections() collapses them, leaving the alias without one.
    try:
        reg = registry.load()
        for cluster in SESSION_IDENTITY:
            if cluster in timeouts or cluster not in reg.get("clusters", {}):
                continue
            canon, _ = registry.resolve_cluster(reg, cluster)
            if canon in timeouts:
                timeouts[cluster] = timeouts[canon]
    except (OSError, KeyError, SystemExit):
        pass

    return {
        "logged_in": True,
        "identity": ident,
        "collections": cols,
        "flows": flows,
        "required": required,
        "missing": missing,
        "unknown": unknown,
        "note": note.strip(),
        "session": session_state(max_age_h, timeouts),
    }


def oneline(st: dict) -> str:
    if not st["logged_in"]:
        return "[!] globus — not logged in; run: morning-login globus"
    bits = []
    if st["missing"]:
        bits.append(f"{len(st['missing'])} consent(s) missing")
    if st["unknown"]:
        bits.append(f"{len(st['unknown'])} unverifiable")
    b = session_problems(st["session"])
    if b["not_linked"]:
        bits.append(f"{len(b['not_linked'])} identity(ies) unlinked")
    if b["not_in_sess"]:
        bits.append(f"{len(b['not_in_sess'])} session(s) absent")
    if b["stale"]:
        bits.append(f"{len(b['stale'])} session(s) stale")
    if not bits:
        n = len(st["collections"])
        return f"[✓] globus — logged in, {n} collection(s) consented"
    return "[!] globus — " + ", ".join(bits) + "; run: morning-login globus"


def report(st: dict) -> None:
    if not st["logged_in"]:
        print("globus: NOT LOGGED IN")
        print("  fix:  globus login")
        return
    print(f"globus: logged in as {st['identity']}")
    if st["note"]:
        print(f"  note: {st['note']}")
    print(f"  collections known: {len(st['collections'])}")
    for cluster, uuid in sorted(st["collections"].items()):
        if cluster == LOCAL_KEY:
            print(f"    {cluster:<10} {uuid}  local GCP (no data_access needed)")
            continue
        flag = "MISSING" if f"data_access:{cluster}" in st["missing"] else "ok"
        print(f"    {cluster:<10} {uuid}  {flag}")
    print(f"  flows: {len(st['flows'])}" + (" (none)" if not st["flows"] else ""))
    for title in sorted(st["flows"]):
        flag = "MISSING" if f"flow:{title}" in st["missing"] else "ok"
        print(f"    {title}  {flag}")
    if st["unknown"]:
        print(f"  unverifiable: {', '.join(st['unknown'])}")
    print("  session identities:")
    for cluster, si in sorted(st["session"].items()):
        if si["state"] == "not_linked":
            print(f"    {cluster:<10} NOT LINKED — no '{si['idp']}' identity in your set")
            print("               fix:  link it at https://app.globus.org/account/identities")
        elif si["state"] == "not_in_sess":
            print(f"    {cluster:<10} absent from session  ({si['username']})")
            print(f"               fix:  globus session update {si['domain']}")
        elif si["state"] == "stale":
            print(f"    {cluster:<10} stale {si['age_h']:.1f}h  ({si['username']}) — advisory")
            print(f"               fix:  globus session update {si['domain']}")
        else:
            print(f"    {cluster:<10} ok  {si['username']}  "
                  f"({si['age_h']:.1f}h of {si['limit_h']:.0f}h)")
    print("  " + ("ALL CONSENTS PRESENT" if not st["missing"] else f"{len(st['missing'])} MISSING"))


# --------------------------------------------------------------------------- #
# Fix
# --------------------------------------------------------------------------- #
def consent_string(scopes: list[str]) -> str:
    """transfer.all with dependent data_access scopes, per the documented form at
    hpc/scripts/stage_amip_dailyavg_to_delta.sh:44. One prompt covers all."""
    deps = " ".join(f"*{s}" for s in scopes)
    return f"{TRANSFER_ALL}[{deps}]" if deps else TRANSFER_ALL


def do_fix(st: dict, max_age_h: float, with_timers: bool = False) -> int:
    if not st["logged_in"]:
        print("→ globus login")
        rc, _, err = run(["login"])
        if rc != 0:
            print(err.strip())
            return 1
        st = gather(max_age_h, use_probe=True)

    data_access = [
        st["required"][k] for k in st["missing"] if k.startswith("data_access:")
    ]
    flow_missing = [st["required"][k] for k in st["missing"] if k.startswith("flow:")]
    need_transfer = "transfer" in st["missing"]

    if data_access or need_transfer:
        arg = consent_string(data_access)
        print(f"→ globus session consent '{arg}'")
        rc, _, err = run(["session", "consent", arg])
        if rc != 0:
            print(err.strip())
            return 1

    for scope in flow_missing:
        print(f"→ globus session consent '{scope}'")
        rc, _, err = run(["session", "consent", scope])
        if rc != 0:
            print(err.strip())
            return 1

    b = session_problems(st["session"])
    for cluster in b["not_in_sess"]:
        domain = st["session"][cluster]["domain"]
        print(f"→ globus session update {domain}   (for {cluster})")
        run(["session", "update", domain])
    for cluster in b["not_linked"]:
        idp = st["session"][cluster]["idp"]
        print(f"! {cluster}: no '{idp}' identity linked. Link it once at "
              "https://app.globus.org/account/identities, then re-run.")

    if with_timers:
        # Opt-in: each collection is a SEPARATE browser round trip, and the
        # nested scope this generates -- timer[transfer.all[*data_access]] --
        # has been observed to 502 at auth.globus.org (2026-09-15, Stampede3).
        # Only needed if you actually schedule recurring transfers.
        for cluster, uuid in sorted(st["collections"].items()):
            print(f"→ timer data_access consent for {cluster}")
            rc, _, err = run(["session", "consent", "--timer-data-access", uuid])
            if rc != 0:
                tail = (err.strip().splitlines() or ["?"])[-1]
                print(f"    skipped ({tail})")

    after = gather(max_age_h, use_probe=True)
    report(after)
    return 0 if not after["missing"] else 1


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="non-interactive check (default)")
    mode.add_argument("--fix", action="store_true", help="request missing consents")
    mode.add_argument("--oneline", action="store_true", help="single advisory line")
    ap.add_argument("--identity-report", action="store_true",
                    help="per-collection auth requirements: HA flag, session timeout, "
                         "policy domains, mapped home, and which identity backs it")
    ap.add_argument("--probe", action="store_true",
                    help="live-check every collection with `globus ls` (slower, authoritative)")
    ap.add_argument("--with-timers", action="store_true",
                    help="also consent Globus Timers data_access (one browser flow per "
                         "collection; known to 502 upstream)")
    ap.add_argument("--max-session-age", type=float, default=DEFAULT_MAX_SESSION_AGE_H,
                    metavar="H", help=f"stale-session threshold in hours (default {DEFAULT_MAX_SESSION_AGE_H})")
    args = ap.parse_args()

    if args.identity_report:
        cols = collections()
        sess = session_state(args.max_session_age)
        print(f"{'CLUSTER':<11} {'HA':<6} {'TIMEOUT':<9} {'POLICY DOMAINS':<22} "
              f"{'MAPPED HOME':<14} BACKING IDENTITY")
        for cluster, uuid in sorted(cols.items()):
            info = endpoint_info(uuid)
            ha = info.get("high_assurance")
            mins = info.get("authentication_timeout_mins")
            to = f"{mins/60:.0f}h" if isinstance(mins, (int, float)) else "-"
            pol = info.get("authentication_policy_id")
            doms = ",".join(policy_domains(pol)) if pol else "none (unconstrained)"
            rc, out, _ = run(["ls", f"{uuid}:/~/"])
            home = (out.split("\n")[0][:13] if rc == 0 and out.strip() else "unreadable")
            si = sess.get(cluster, {})
            who = si.get("username", "-") if si.get("state") != "not_linked" else "NOT LINKED"
            print(f"{cluster:<11} {str(ha):<6} {to:<9} {doms[:22]:<22} {home:<14} {who}")
        print()
        print("A collection with no policy and high_assurance=False constrains no identity:")
        print("any linked identity in your set works, and `globus session update` is moot.")
        return 0

    if args.probe:
        rc_all = 0
        for cluster, uuid in sorted(collections().items()):
            ok, why = probe_collection(uuid)
            print(f"  {cluster:<10} {uuid}  {'ok' if ok else 'FAIL: ' + why}")
            rc_all |= 0 if ok else 1
        return rc_all

    # --oneline and --check must never authenticate; only --fix may.
    st = gather(args.max_session_age, use_probe=not args.oneline)

    if args.oneline:
        print(oneline(st))
        return 0
    if args.fix:
        return do_fix(st, args.max_session_age, with_timers=args.with_timers)
    report(st)
    return 0 if st["logged_in"] and not st["missing"] else 1


if __name__ == "__main__":
    sys.exit(main())
