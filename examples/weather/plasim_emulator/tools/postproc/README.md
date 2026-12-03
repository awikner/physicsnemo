# Raw-MOST postprocessing for window-subset training data

Regenerates `sigma_data/<year>_gaussian.nc` (the packer's input) from raw PlaSim
`MOST.<year>` service files, for sims whose postprocessed trees were pruned.
Built 2026-12 for the six 100-year window subsets (sims 12/14/60/62/66);
verified bit-exact against the independent PlaSim-DNS postprocessing on
sim00 year 7 (all shared variables, incl. pr_6h and 13-plev zg).

| file | role |
|---|---|
| `sigma_vars.nl` | burn7 namelist: pl,tas,ta,ua,va,hus,pr,evap,lsm,sg,z0,sic (sigma) |
| `zg_plev.nl` | burn7 namelist: zg on the 13 pressure levels |
| `make_gaussian_year.py` | one year: 2x burn7 (AI-RES production wrapper) + pr_6h=pr*21600 + merge |
| `verify_year.py` | compare a regenerated year against a DNS reference file |
| `submit_verify_year100.sh` | the verification gate (skx-dev) |
| `submit_postproc_subset.sh` | decode a year range for one sim (N concurrent years/node) |
| `submit_pack_subset.sh` | pack one subset tree (train/valid/test) + compute_stats |

Requires `AIRES_ROOT` pointing at an AI-RES checkout (for
`plasim/postprocessor/burn7/submit_burn.sh`).

## sst/rsdt cycle caches (NOT in git)

`pack_plasim.py` prefers `sst_6h_{leap,nonleap}.npy` / `rsdt_6h_{leap,nonleap}.npy`
in this directory -- the prescribed annual cycles recovered from the sim52 packed
forcing (channels 3-4) after `sim52/boundary_data`'s NetCDFs were lost. They are
~48 MB each and deliberately untracked. To recreate: extract forcing channels 3-4
from any leap + non-leap year of an existing packed tree, or let the packer fall
back to `boundary_data/sst_masked_6h*.nc` + `rsdt_masked_6h_leap.nc` where those
exist. rsdt_6h_nonleap is bit-identical to the original `stats/rsdt_nonleap.npy`.
