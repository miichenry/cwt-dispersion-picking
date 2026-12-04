#!/bin/bash
#SBATCH --job-name=cwt_post
#SBATCH --partition=public-cpu,public-bigmem
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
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

python3 -u step3_post_plots.py $CONFIG_FLAG
