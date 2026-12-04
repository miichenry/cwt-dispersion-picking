#!/bin/bash
# Generate a list of all H5 files to process.
# Run this once before submitting the SLURM array job.
#
# Usage:
#   bash create_filelist.sh                          # uses config.py defaults
#   bash create_filelist.sh configs/geonat.yaml      # reads cc_path from YAML

OUTFILE="h5_filelist.txt"

if [ -n "$1" ]; then
    # Read cc_path from the YAML config
    CC_PATH=$(python3 -c "
import yaml, re
with open('$1') as f:
    raw = yaml.safe_load(f)
# resolve \${var} references
resolved = {}
for k in raw:
    v = raw[k]
    if isinstance(v, str):
        v = re.sub(r'\\\$\{(\w+)\}', lambda m: str(resolved.get(m.group(1), m.group(0))), v)
    resolved[k] = v
print(resolved.get('cc_path', ''))
")
    echo "Using cc_path from $1: $CC_PATH"
else
    CC_PATH="/srv/beegfs/scratch/users/h/henrymi/project/GSE/noisepy/GSE_STACK/CFF_phase_only_one_bit/pws"
    echo "Using default cc_path: $CC_PATH"
fi

find "$CC_PATH" -name "*.h5" -type f | sort > "$OUTFILE"

NFILES=$(wc -l < "$OUTFILE")
echo "Found $NFILES H5 files. Written to $OUTFILE"
echo ""

# Suggest array range (100 files per task)
FILES_PER_TASK=100
NTASKS=$(( (NFILES + FILES_PER_TASK - 1) / FILES_PER_TASK ))
echo "Suggested SLURM array: --array=0-$((NTASKS - 1))"
echo "Update run_picking.slurm accordingly."
