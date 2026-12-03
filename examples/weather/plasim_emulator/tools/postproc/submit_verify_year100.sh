#!/bin/bash
# Verification gate: regenerate sim52 year 100 from raw MOST.0100 and compare
# against the surviving original sigma_data/100_gaussian.nc.
#SBATCH -J pp_verify100
#SBATCH -A TG-ATM170020
#SBATCH -p skx-dev
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 02:00:00
#SBATCH -o /work2/11079/aasch/stampede3/physicsnemo/examples/weather/plasim_emulator/logs/pp_verify100.o%j
#SBATCH -e /work2/11079/aasch/stampede3/physicsnemo/examples/weather/plasim_emulator/logs/pp_verify100.o%j
set -euo pipefail

export AIRES_ROOT=/work2/11079/aasch/stampede3/AI-RES-clean
HERE=/work2/11079/aasch/stampede3/physicsnemo/examples/weather/plasim_emulator/tools/postproc
PY=/work2/11114/zhixingliu/stampede3/conda-envs/aires/bin/python
DNS=/scratch/11114/zhixingliu/PlaSim-DNS
OUT=/scratch/11079/aasch/PLASIM/data/pnemo_subsets/_verify

$PY "$HERE/make_gaussian_year.py" --most "$DNS/data/sim00/MOST.0007" \
    --out "$OUT/sim00_7_gaussian.nc" --tmp "${TMPDIR:-/tmp}/pp7"

$PY "$HERE/verify_year.py" --new "$OUT/sim00_7_gaussian.nc" \
    --ref "$DNS/dataset/sim00/0007_gaussian.nc"
