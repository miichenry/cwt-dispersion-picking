#!/bin/bash
#SBATCH --job-name=cwt_pick
#SBATCH --partition=public-cpu,public-bigmem
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=4G
#SBATCH --time=2-00:00:00
#SBATCH --output="outslurm/%x_%J_%a.out"
#SBATCH --array=0-11

# ── Configuration ──────────────────────────────────────────────────────────────
FILELIST="h5_filelist.txt"
CODEDIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
FILES_PER_TASK=100

# ── Run ────────────────────────────────────────────────────────────────────────
cd "$CODEDIR"
mkdir -p outslurm

source activate picking

for k in $(seq 0 $((FILES_PER_TASK - 1))); do
    ROW=$(( ${SLURM_ARRAY_TASK_ID} * ${FILES_PER_TASK} + $k + 1 ))
    sfile=$(sed -n "${ROW}p" "$FILELIST")

    if [ -z "$sfile" ]; then
        continue
    fi

    echo "Task ${SLURM_ARRAY_TASK_ID}, file $k: $sfile"
    python3 pick_dispersion.py "$sfile"
done

echo "Array task ${SLURM_ARRAY_TASK_ID} done."
