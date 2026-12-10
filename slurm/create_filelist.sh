#!/bin/bash
# Build the H5 file list from a YAML config and submit the SLURM array job.
#
# Reads `cc_path` and the `slurm:` block (job_name, partition, time,
# cpus_per_task, mem_per_cpu, files_per_task, filelist, conda_env) from the
# YAML, writes the file list, computes the array size, and prints the sbatch
# command. Nothing is submitted unless --submit is given.
#
# Usage:
#   bash slurm/create_filelist.sh configs/geonat.yaml            # dry run: write list, print sbatch command
#   bash slurm/create_filelist.sh configs/geonat.yaml --submit   # write list and submit
#
# Requires `python3` with pyyaml on PATH (e.g. after `source activate picking`).

set -euo pipefail

usage() {
    sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'
    exit "${1:-1}"
}

CONFIG=""
SUBMIT=0
for arg in "$@"; do
    case "$arg" in
        --submit)  SUBMIT=1 ;;
        --dry-run) SUBMIT=0 ;;
        -h|--help) usage 0 ;;
        -*)        echo "Unknown option: $arg" >&2; usage 1 ;;
        *)
            if [ -n "$CONFIG" ]; then
                echo "Only one config file may be given." >&2; usage 1
            fi
            CONFIG="$arg" ;;
    esac
done

if [ -z "$CONFIG" ]; then
    echo "Error: a YAML config is required." >&2
    usage 1
fi
if [ ! -f "$CONFIG" ]; then
    echo "Error: config file not found: $CONFIG" >&2
    exit 1
fi

# Repo directory: jobs are submitted from here so SLURM_SUBMIT_DIR == code dir.
CODEDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="$(cd "$(dirname "$CONFIG")" && pwd)/$(basename "$CONFIG")"

# ── Read YAML (python 3.7 + pyyaml only) ─────────────────────────────────────
# Emits shell-quoted assignments; ${var} references are resolved the same way
# as config.py (in file order, top-level keys).
YAML_VARS=$(python3 - "$CONFIG" <<'PYEOF'
import re
import shlex
import sys

import yaml

with open(sys.argv[1]) as f:
    raw = yaml.safe_load(f) or {}

resolved = {}


def sub(v):
    if not isinstance(v, str):
        return v
    return re.sub(r'\$\{(\w+)\}',
                  lambda m: str(resolved.get(m.group(1), m.group(0))), v)


for k, v in raw.items():
    resolved[k] = sub(v)

slurm = raw.get('slurm') or {}
if not isinstance(slurm, dict):
    sys.exit("'slurm' in %s must be a mapping" % sys.argv[1])

out = {
    'CC_PATH': resolved.get('cc_path', ''),
    'JOB_NAME': slurm.get('job_name', 'cwt_pick'),
    'PARTITION': slurm.get('partition', ''),
    'TIME_LIMIT': slurm.get('time', ''),
    'CPUS_PER_TASK': slurm.get('cpus_per_task', ''),
    'MEM_PER_CPU': slurm.get('mem_per_cpu', ''),
    'FILES_PER_TASK': slurm.get('files_per_task', 100),
    'FILELIST': slurm.get('filelist', 'h5_filelist.txt'),
    'CONDA_ENV': slurm.get('conda_env', 'picking'),
}
for k, v in out.items():
    v = '' if v is None else sub(str(v))
    print('%s=%s' % (k, shlex.quote(v)))
PYEOF
)
eval "$YAML_VARS"

if [ -z "$CC_PATH" ]; then
    echo "Error: cc_path is not set in $CONFIG" >&2
    exit 1
fi
if [ ! -d "$CC_PATH" ]; then
    echo "Error: cc_path does not exist: $CC_PATH" >&2
    exit 1
fi
case "$FILES_PER_TASK" in
    ''|*[!0-9]*|0) echo "Error: slurm.files_per_task must be a positive integer (got '$FILES_PER_TASK')" >&2; exit 1 ;;
esac

# Relative file-list paths are relative to the code directory.
case "$FILELIST" in
    /*) ;;
    *)  FILELIST="$CODEDIR/$FILELIST" ;;
esac

# ── Build file list ──────────────────────────────────────────────────────────
echo "Config:   $CONFIG"
echo "cc_path:  $CC_PATH"
find "$CC_PATH" -name "*.h5" -type f | sort > "$FILELIST"
NFILES=$(wc -l < "$FILELIST" | tr -d ' ')
echo "Found $NFILES H5 files. Written to $FILELIST"

if [ "$NFILES" -eq 0 ]; then
    echo "Error: no .h5 files under $CC_PATH; nothing to submit." >&2
    exit 1
fi

NTASKS=$(( (NFILES + FILES_PER_TASK - 1) / FILES_PER_TASK ))
echo "$FILES_PER_TASK files/task -> $NTASKS array tasks (--array=0-$((NTASKS - 1)))"

# ── Build sbatch command (CLI options override #SBATCH defaults) ────────────
CMD=(sbatch --job-name="$JOB_NAME" --array="0-$((NTASKS - 1))")
[ -n "$PARTITION" ]     && CMD+=(--partition="$PARTITION")
[ -n "$TIME_LIMIT" ]    && CMD+=(--time="$TIME_LIMIT")
[ -n "$CPUS_PER_TASK" ] && CMD+=(--cpus-per-task="$CPUS_PER_TASK")
[ -n "$MEM_PER_CPU" ]   && CMD+=(--mem-per-cpu="$MEM_PER_CPU")
CMD+=(slurm/run_picking.slurm "$CONFIG" "$FILELIST" "$FILES_PER_TASK" "$CONDA_ENV")

echo ""
echo "cd $(printf '%q' "$CODEDIR") && $(printf '%q ' "${CMD[@]}")"

if [ "$SUBMIT" -eq 1 ]; then
    cd "$CODEDIR"
    # SLURM does not create the --output directory; it must exist at submit time.
    mkdir -p outslurm
    "${CMD[@]}"
else
    echo ""
    echo "Dry run: not submitted. Re-run with --submit to submit."
fi
