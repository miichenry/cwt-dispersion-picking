#!/bin/bash
#SBATCH --job-name=cwt_post
#SBATCH --partition=public-cpu,public-bigmem
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --mail-type=BEGIN,FAIL
#SBATCH --mail-user=michail.henry@invert-geoscience.com
#SBATCH --output="outslurm/%x_%J.out"

CONFIG="${1:-}"
CODEDIR="/home/users/h/henrymi/cwt-dispersion-picking"

cd "$CODEDIR"
mkdir -p outslurm
source activate picking

CONFIG_FLAG=""
if [ -n "$CONFIG" ]; then
    CONFIG_FLAG="--config $CONFIG"
fi

# Stop at the first failing step (set after conda activate, whose scripts
# may return non-zero harmlessly).
set -e

echo "=== step1: merge per-pair CSVs ==="
python3 -u step1_merge_picks.py $CONFIG_FLAG

echo "=== step3: post-processing plots ==="
python3 -u step3_post_plots.py $CONFIG_FLAG

echo "=== step4: phase cycle-skip check ==="
python3 -u step4_phase_check.py $CONFIG_FLAG

echo "=== post-processing done ==="
