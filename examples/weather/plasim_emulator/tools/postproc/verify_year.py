#!/usr/bin/env python3
"""Verify a regenerated <year>_gaussian.nc against an independent reference.

sim52's raw MOST files are gone, so the gate runs on a PlaSim-DNS year that has
BOTH raw output and a reference NetCDF from the (independent) DNS postprocessing
pipeline, e.g. dataset/sim00/0007_gaussian.nc. Compared per variable (max abs /
max rel diff): pl, tas, pr_6h, evap, lsm, sg, z0, and zg on the 13 plevs.

The sigma-level ta/ua/va/hus have no independent reference anywhere (the DNS
files carry plev fields only), but they take the identical burn7 decode path
with no unit or interpolation step; their axis is checked against sim52's
original sigma_data lev axis instead. sic is checked against the v11 reference
stats (mean 0.12497, std 0.33068).
"""
import argparse
import sys

import numpy as np
import netCDF4

SURFACE_VARS = ["pl", "tas", "pr_6h", "evap", "lsm", "sg", "z0"]
SIM52_REF = "/scratch/09979/awikner/PLASIM/data/2100_year_sims_rerun/sim52/sigma_data/100_gaussian.nc"
SIC_REF_MEAN, SIC_REF_STD = 0.12497, 0.33068


def maxdiff(a, b, nt, chunk=184):
    maxabs = maxrel = 0.0
    for t0 in range(0, nt, chunk):
        t1 = min(t0 + chunk, nt)
        x = np.asarray(a[t0:t1], dtype=np.float64)
        y = np.asarray(b[t0:t1], dtype=np.float64)
        if np.ma.isMaskedArray(y):
            y = np.ma.filled(y, np.nan)
        m = np.isfinite(y)
        d = np.abs(np.where(m, x - y, 0.0))
        maxabs = max(maxabs, float(d.max()))
        scale = np.maximum(np.abs(np.where(m, y, 1.0)), 1e-30)
        maxrel = max(maxrel, float((d / scale).max()))
    return maxabs, maxrel


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--new", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--rtol", type=float, default=1e-4)
    args = ap.parse_args()

    new = netCDF4.Dataset(args.new)
    ref = netCDF4.Dataset(args.ref)
    nt = new.dimensions["time"].size
    assert nt == ref.dimensions["time"].size, "time length differs"

    for ax in ("lat", "lon"):
        assert np.allclose(new[ax][:], ref[ax][:]), f"axis {ax} differs"
    print("axes match (lat, lon)")

    failed = []
    for vn in SURFACE_VARS:
        maxabs, maxrel = maxdiff(new[vn], ref[vn], nt)
        ok = maxrel <= args.rtol or maxabs <= 1e-12
        print(f"{vn:7s} maxabs={maxabs:.3e} maxrel={maxrel:.3e} {'OK' if ok else 'FAIL'}")
        if not ok:
            failed.append(vn)

    # zg: reference plev may be hPa; ours is Pa. Align by value.
    pnew = np.asarray(new["plev"][:], dtype=np.float64)
    pref = np.asarray(ref["plev"][:], dtype=np.float64)
    if pref.max() < 2000.0:
        pref = pref * 100.0
    idx = [int(np.argmin(np.abs(pnew - p))) for p in pref]
    assert np.allclose(pnew[idx], pref), "plev axes not alignable"
    zg_new = new["zg"]
    zg_ref = ref["zg"]
    maxabs = maxrel = 0.0
    for t0 in range(0, nt, 92):
        t1 = min(t0 + 92, nt)
        x = np.asarray(zg_new[t0:t1], dtype=np.float64)[:, idx]
        y = np.asarray(zg_ref[t0:t1], dtype=np.float64)
        d = np.abs(x - y)
        maxabs = max(maxabs, float(d.max()))
        maxrel = max(maxrel, float((d / np.maximum(np.abs(y), 1e-30)).max()))
    ok = maxrel <= args.rtol
    print(f"zg      maxabs={maxabs:.3e} maxrel={maxrel:.3e} ({len(idx)} plevs) {'OK' if ok else 'FAIL'}")
    if not ok:
        failed.append("zg")

    # sigma lev axis vs sim52's original
    s52 = netCDF4.Dataset(SIM52_REF)
    ok = np.allclose(new["lev"][:], s52["lev"][:])
    print(f"lev axis == sim52 original: {'OK' if ok else 'FAIL'}")
    if not ok:
        failed.append("lev")
    s52.close()

    # sic stats vs v11 reference
    sic = np.ma.filled(new["sic"][:], 0.0)
    mean, std = float(sic.mean()), float(sic.std())
    ok = abs(mean - SIC_REF_MEAN) < 0.01 and abs(std - SIC_REF_STD) < 0.02
    print(f"sic     mean={mean:.5f} (ref {SIC_REF_MEAN}) std={std:.5f} (ref {SIC_REF_STD}) "
          f"{'OK' if ok else 'FAIL'}")
    if not ok:
        failed.append("sic")

    if failed:
        sys.exit(f"MISMATCH in: {failed}")
    print("ALL CHECKS PASS")


if __name__ == "__main__":
    main()
