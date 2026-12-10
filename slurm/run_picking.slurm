#!/bin/bash
# Defaults only: create_filelist.sh overrides job name, array range,
# partition, time, CPUs and memory on the sbatch command line from the
# YAML `slurm:` block.
#SBATCH --job-name=cwt_pick
#SBATCH --partition=public-cpu,public-bigmem
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=4G
#SBATCH --time=2-00:00:00
#SBATCH --mail-type=BEGIN,FAIL
#SBATCH --mail-user=michail.henry@invert-geoscience.com
#SBATCH --output="outslurm/%x_%A_%a.out"
#SBATCH --array=0-363

# ── Configuration ──────────────────────────────────────────────────────────────
# Recommended: submit through the wrapper, which reads the YAML:
#   bash slurm/create_filelist.sh configs/geonat.yaml --submit
#
# Manual submission (run from the repo dir; outslurm/ must already exist and the
# file list must have been written; --array above must match the list length):
#   sbatch slurm/run_picking.slurm CONFIG [FILELIST] [FILES_PER_TASK] [CONDA_ENV]
CONFIG="${1:-}"
CODEDIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
FILELIST="${2:-${CODEDIR}/h5_filelist.txt}"
FILES_PER_TASK="${3:-100}"
CONDA_ENV="${4:-picking}"

if [ -z "$CONFIG" ]; then
    echo "Error: a YAML config is required as the first argument." >&2
    exit 1
fi

# ── Run ────────────────────────────────────────────────────────────────────────
cd "$CODEDIR" || exit 1

if [ ! -f "$FILELIST" ]; then
    echo "Error: file list not found: $FILELIST" >&2
    exit 1
fi

source activate "$CONDA_ENV"

echo "Code dir: $CODEDIR | config: $CONFIG | filelist: $FILELIST | ${FILES_PER_TASK} files/task | env: $CONDA_ENV"

for k in $(seq 0 $((FILES_PER_TASK - 1))); do
    ROW=$(( ${SLURM_ARRAY_TASK_ID} * ${FILES_PER_TASK} + $k + 1 ))
    sfile=$(sed -n "${ROW}p" "$FILELIST")

    if [ -z "$sfile" ]; then
        continue
    fi

    echo "Task ${SLURM_ARRAY_TASK_ID}, file $k: $sfile"
    python3 -u pick_dispersion.py --config "$CONFIG" "$sfile"
done

echo "Array task ${SLURM_ARRAY_TASK_ID} done."
