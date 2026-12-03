#!/bin/bash
# Burn7-postprocess a range of raw MOST years into sigma_data-style per-year
# NetCDF for one sim (window subset + valid/test years).
#
#   sbatch [-t ...] submit_postproc_subset.sh <sim_dir> <years> <out_sim_dir> [conc]
#   sbatch submit_postproc_subset.sh \
#       /scratch/09979/awikner/PLASIM/data/2100_year_sims_rerun/sim66 219-338 \
#       /scratch/11079/aasch/PLASIM/data/pnemo_subsets/sim66 12
#
# <years> is e.g. "219-338" or "7-126,1885-2000". Idempotent: years whose
# output exists non-trivially are skipped, so resubmit after a timeout.
#SBATCH -J pp_subset
#SBATCH -A TG-ATM170020
#SBATCH -p skx
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 12:00:00
#SBATCH -o /work2/11079/aasch/stampede3/physicsnemo/examples/weather/plasim_emulator/logs/pp_subset.o%j
#SBATCH -e /work2/11079/aasch/stampede3/physicsnemo/examples/weather/plasim_emulator/logs/pp_subset.o%j
set -uo pipefail

SIM_DIR=${1:?usage: sbatch $0 <sim_dir> <years> <out_sim_dir> [conc]}
YEARS=${2:?}
OUT_SIM=${3:?}
CONC=${4:-12}

export AIRES_ROOT=/work2/11079/aasch/stampede3/AI-RES-clean
HERE=/work2/11079/aasch/stampede3/physicsnemo/examples/weather/plasim_emulator/tools/postproc
PY=/work2/11114/zhixingliu/stampede3/conda-envs/aires/bin/python
LOCAL=${TMPDIR:-/tmp}/pp_$SLURM_JOB_ID
mkdir -p "$OUT_SIM/sigma_data" "$LOCAL"

# expand "a-b,c-d" into one year per line
YEARLIST=$(echo "$YEARS" | tr ',' '\n' | while read -r r; do
    a=${r%-*}; b=${r#*-}; seq "$a" "$b"; done)

echo "Job $SLURM_JOB_ID: $(echo "$YEARLIST" | wc -l) years from $SIM_DIR -> $OUT_SIM (conc=$CONC)"
start=$(date +%s)

run_year() {
    y=$1
    out="$OUT_SIM/sigma_data/${y}_gaussian.nc"
    if [ -s "$out" ] && [ "$(stat -c%s "$out")" -gt 2000000000 ]; then
        echo "skip $y (exists)"; return 0
    fi
    most=$(printf "%s/MOST.%04d" "$SIM_DIR" "$y")
    if [ ! -f "$most" ]; then echo "ERROR year $y: $most missing"; return 1; fi
    $PY "$HERE/make_gaussian_year.py" --most "$most" --out "$out" \
        --tmp "$LOCAL/y$y" > "$LOCAL/y$y.log" 2>&1 \
        || { echo "ERROR year $y:"; tail -5 "$LOCAL/y$y.log"; return 1; }
    echo "done $y"
}

n=0; fails=0
for y in $YEARLIST; do
    run_year "$y" &
    n=$((n+1))
    if [ $((n % CONC)) -eq 0 ]; then wait || fails=$((fails+1)); fi
done
wait || fails=$((fails+1))

echo "Total runtime: $(( $(date +%s) - start )) s"
ls "$OUT_SIM/sigma_data" | grep -c gaussian
grep -h "ERROR" "$LOCAL"/y*.log 2>/dev/null | head || true
