#!/bin/bash
#SBATCH --job-name=cwt_pick
#SBATCH --partition=public-cpu,public-bigmem
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=4G
#SBATCH --time=2-00:00:00
#SBATCH --output="outslurm/%x_%J_%a.out"
#SBATCH --array=0-363

# ── Configuration ──────────────────────────────────────────────────────────────
# Pass the YAML config as the first argument to sbatch:
#   sbatch run_picking.slurm configs/geonat.yaml
CONFIG="${1:-}"
CODEDIR="/home/users/h/henrymi/cwt-dispersion-picking"
FILELIST="${CODEDIR}/h5_filelist.txt"
FILES_PER_TASK=100

# ── Run ────────────────────────────────────────────────────────────────────────
cd "$CODEDIR"
mkdir -p outslurm

source activate picking

CONFIG_FLAG=""
if [ -n "$CONFIG" ]; then
    CONFIG_FLAG="--config $CONFIG"
fi

for k in $(seq 0 $((FILES_PER_TASK - 1))); do
    ROW=$(( ${SLURM_ARRAY_TASK_ID} * ${FILES_PER_TASK} + $k + 1 ))
    sfile=$(sed -n "${ROW}p" "$FILELIST")

    if [ -z "$sfile" ]; then
        continue
    fi

    echo "Task ${SLURM_ARRAY_TASK_ID}, file $k: $sfile"
    python3 -u pick_dispersion.py $CONFIG_FLAG "$sfile"
done

echo "Array task ${SLURM_ARRAY_TASK_ID} done."
