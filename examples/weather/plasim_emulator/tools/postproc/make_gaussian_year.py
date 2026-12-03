#!/usr/bin/env python3
"""Regenerate one sigma_data-style ``<year>_gaussian.nc`` from a raw PlaSim MOST file.

Reproduces (leanly) the pipeline that built sim52's ``sigma_data/<year>_gaussian.nc``
(see those files' CDO ``history`` attributes): burn7 decode of the variables
``tools/pack_plasim.py`` actually reads, plus ``pr_6h = pr * 21600`` (m/s rate ->
m per 6 h accumulation, the same ``pr*3600*6`` as the original recipe), merged
into one NetCDF per year:

    pl, tas [t,lat,lon] ; ta, ua, va, hus [t,lev(10),lat,lon] ;
    zg [t,plev(13),lat,lon] ; pr_6h, evap, lsm, sg, z0 [t,lat,lon]
    (+ sic [t,lat,lon], the forcing channel the modelA generation dropped)

Decode = the AI-RES production burn7 (plasim/postprocessor/burn7/submit_burn.sh),
two passes: sigma_vars.nl (surface + sigma-level) and zg_plev.nl (13 plevs).

Usage:
    python make_gaussian_year.py --most /path/sim66/MOST.0219 \
        --out /path/out/sigma_data/219_gaussian.nc --tmp $TMPDIR/pp219
Requires AIRES_ROOT pointing at an AI-RES checkout (for burn7).
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import netCDF4

HERE = Path(__file__).resolve().parent
AIRES_ROOT = Path(os.environ.get("AIRES_ROOT", ""))
SUBMIT_BURN = AIRES_ROOT / "plasim" / "postprocessor" / "burn7" / "submit_burn.sh"

SURFACE_VARS = ["pl", "tas", "pr_6h", "evap", "lsm", "sg", "z0", "sic"]
SIGMA_VARS = ["ta", "ua", "va", "hus"]


def decode(namelist: Path, most: Path, out_nc: Path) -> None:
    res = subprocess.run(["bash", str(SUBMIT_BURN), str(namelist), str(most), str(out_nc)],
                         capture_output=True, text=True)
    if res.returncode != 0 or not out_nc.exists() or out_nc.stat().st_size == 0:
        raise RuntimeError(f"burn7 failed for {most} with {namelist.name} "
                           f"(rc={res.returncode})\n{res.stderr[-2000:]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--most", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tmp", required=True)
    args = ap.parse_args()

    most = Path(args.most)
    out = Path(args.out)
    tmp = Path(args.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not SUBMIT_BURN.exists():
        sys.exit(f"submit_burn.sh not found at {SUBMIT_BURN}; set AIRES_ROOT")

    sig_nc = tmp / f"{most.name}_sigma.nc"
    zg_nc = tmp / f"{most.name}_zg.nc"
    try:
        decode(HERE / "sigma_vars.nl", most, sig_nc)
        decode(HERE / "zg_plev.nl", most, zg_nc)

        src = netCDF4.Dataset(str(sig_nc))
        zsrc = netCDF4.Dataset(str(zg_nc))
        nt = src.dimensions["time"].size
        nlat, nlon = src.dimensions["lat"].size, src.dimensions["lon"].size
        nlev = src.dimensions["lev"].size
        # burn7's plev output names the axis 'lev' (hPa); the packer expects 'plev' in Pa.
        zlevdim = "plev" if "plev" in zsrc.dimensions else "lev"
        nplev = zsrc.dimensions[zlevdim].size
        assert nlev == 10 and nplev == 13, (nlev, nplev)

        tmp_out = out.with_suffix(".nc.tmp")
        dst = netCDF4.Dataset(str(tmp_out), "w", format="NETCDF4")
        dst.createDimension("time", nt)
        dst.createDimension("lat", nlat)
        dst.createDimension("lon", nlon)
        dst.createDimension("lev", nlev)
        dst.createDimension("plev", nplev)

        for name, dim, srcvar in [("time", "time", src["time"]),
                                  ("lat", "lat", src["lat"]),
                                  ("lon", "lon", src["lon"]),
                                  ("lev", "lev", src["lev"])]:
            v = dst.createVariable(name, "f8", (dim,))
            v[:] = srcvar[:]
            for a in srcvar.ncattrs():
                v.setncattr(a, srcvar.getncattr(a))
        zl = zsrc[zlevdim][:].astype(np.float64)
        if zl.max() < 2000.0:          # hPa -> Pa, matching sim52's plev axis
            zl = zl * 100.0
        v = dst.createVariable("plev", "f8", ("plev",))
        v[:] = zl
        v.units = "Pa"

        def copy_var(name, srcds, srcname, dims):
            sv = srcds[srcname]
            dv = dst.createVariable(name, "f4", dims,
                                    chunksizes=(1,) + tuple(dst.dimensions[d].size for d in dims[1:]))
            for t0 in range(0, nt, 184):   # bounded memory
                t1 = min(t0 + 184, nt)
                dv[t0:t1] = sv[t0:t1]
            for a in sv.ncattrs():
                if a not in ("_FillValue",):
                    dv.setncattr(a, sv.getncattr(a))
            return dv

        copy_var("pl", src, "pl", ("time", "lat", "lon"))
        copy_var("tas", src, "tas", ("time", "lat", "lon"))
        for vn in SIGMA_VARS:
            copy_var(vn, src, vn, ("time", "lev", "lat", "lon"))
        copy_var("zg", zsrc, "zg", ("time", "plev", "lat", "lon"))

        # pr_6h: rate (m/s) -> accumulation over 6 h (m / 6 h), as in the original recipe
        pr = dst.createVariable("pr_6h", "f4", ("time", "lat", "lon"),
                                chunksizes=(1, nlat, nlon))
        sv = src["pr"]
        for t0 in range(0, nt, 184):
            t1 = min(t0 + 184, nt)
            pr[t0:t1] = np.asarray(sv[t0:t1], dtype=np.float32) * 21600.0
        pr.units = "m (6h)-1"
        pr.long_name = "total_precipitation_6h_accumulation"

        for vn in ("evap", "lsm", "sg", "z0", "sic"):
            copy_var(vn, src, vn, ("time", "lat", "lon"))

        dst.history = (f"make_gaussian_year.py: burn7 (AI-RES production) decode of {most} "
                       f"via sigma_vars.nl + zg_plev.nl; pr_6h = pr*21600")
        dst.close()
        src.close()
        zsrc.close()
        os.replace(tmp_out, out)
        print(f"wrote {out}")
    finally:
        for p in (sig_nc, zg_nc):
            if p.exists():
                p.unlink()


if __name__ == "__main__":
    main()
