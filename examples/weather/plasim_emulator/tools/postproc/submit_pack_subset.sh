#!/bin/bash
# Pack one window-subset into the {state,forcing,diagnostic}/{train,valid,test}
# HDF5 tree + stats, from the regenerated per-year NetCDF.
#
#   sbatch [--dependency=...] submit_pack_subset.sh <span> <sim_root> <nc_years> \
#          <train> <valid> <test>
#   sbatch submit_pack_subset.sh pr_6h_highest_sim66_0219-0318 \
#       /scratch/11079/aasch/PLASIM/data/pnemo_subsets/sim66 219-338 \
#       219-318 319-328 329-338
#
# Train is split into 4 concurrent chunks; valid/test run alongside (6 procs).
# Idempotent per year-file only at the h5 level is NOT implemented -- rerun
# packs years again (cheap, ~3 min/yr/proc).
#SBATCH -J pack_subset
#SBATCH -A TG-ATM170020
#SBATCH -p skx
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 12:00:00
#SBATCH -o /work2/11079/aasch/stampede3/physicsnemo/examples/weather/plasim_emulator/logs/pack_subset.o%j
#SBATCH -e /work2/11079/aasch/stampede3/physicsnemo/examples/weather/plasim_emulator/logs/pack_subset.o%j
set -uo pipefail

SPAN=${1:?usage: sbatch $0 <span> <sim_root> <nc_years> <train> <valid> <test>}
SIM_ROOT=${2:?}
NC_YEARS=${3:?}
TRAIN=${4:?}
VALID=${5:?}
TEST=${6:?}

CODE=/work2/11079/aasch/stampede3/physicsnemo/examples/weather/plasim_emulator
PY=/work2/11114/zhixingliu/stampede3/conda-envs/aires/bin/python
OUT=/scratch/11079/aasch/PLASIM/data/pnemo_subsets/packed/$SPAN
mkdir -p "$OUT"
LOG=${TMPDIR:-/tmp}/pack_$SLURM_JOB_ID
mkdir -p "$LOG"

# split "a-b" into 6 roughly equal chunks
chunks() {
    a=${1%-*}; b=${1#*-}; n=$((b - a + 1)); per=$(( (n + 5) / 6 ))
    lo=$a
    while [ "$lo" -le "$b" ]; do
        hi=$((lo + per - 1)); [ "$hi" -gt "$b" ] && hi=$b
        echo "$lo-$hi"; lo=$((hi + 1))
    done
}

echo "Job $SLURM_JOB_ID: pack $SPAN from $SIM_ROOT (train $TRAIN, valid $VALID, test $TEST)"
start=$(date +%s)

pids=()
for c in $(chunks "$TRAIN"); do
    $PY "$CODE/tools/pack_plasim.py" --sim-root "$SIM_ROOT" --nc-years "$NC_YEARS" \
        --years "$c" --split train --out "$OUT" > "$LOG/train_$c.log" 2>&1 &
    pids+=($!)
done
$PY "$CODE/tools/pack_plasim.py" --sim-root "$SIM_ROOT" --nc-years "$NC_YEARS" \
    --years "$VALID" --split valid --out "$OUT" > "$LOG/valid.log" 2>&1 &
pids+=($!)
$PY "$CODE/tools/pack_plasim.py" --sim-root "$SIM_ROOT" --nc-years "$NC_YEARS" \
    --years "$TEST" --split test --out "$OUT" --verify > "$LOG/test.log" 2>&1 &
pids+=($!)

fails=0
for p in "${pids[@]}"; do wait "$p" || fails=$((fails+1)); done
if [ "$fails" -ne 0 ]; then
    echo "PACK FAILURES: $fails"; grep -h -i "error\|traceback" "$LOG"/*.log | head -20
    exit 1
fi

$PY "$CODE/tools/compute_stats.py" --out "$OUT" --split train --stride 4 --expect-years 100

echo "Total runtime: $(( $(date +%s) - start )) s"
for s in train valid test; do echo "$s: $(ls "$OUT/state/$s" 2>/dev/null | wc -l) years"; done
du -sh "$OUT"
