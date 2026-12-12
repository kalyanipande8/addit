#!/usr/bin/env bash
# Submit a pipeline job, with email notification when it ends or fails.
#
#   export AKI_EMAIL=you@example.org   # once, or put it in ~/.bashrc
#   bash scripts/aki_ddi/cluster/submit.sh 01_extract_parallel.slurm
#
# The address is taken from the environment rather than written into the job scripts, so a
# shared repository does not carry anyone's email. Without AKI_EMAIL set this still submits,
# just without notifications.
#
# Slurm jobs are detached from your login session: once submitted they run on a compute node
# whether or not you stay connected. Closing PowerShell, losing the VPN, or letting the
# virtual desktop sleep has no effect on a queued or running job. (That is the opposite of the
# login-node download, which does need tmux to survive a disconnect.)
set -euo pipefail

JOB="${1:?usage: submit.sh <script.slurm> [extra sbatch args...]}"
shift || true

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="$HERE/$JOB"
[ -f "$SCRIPT" ] || SCRIPT="$JOB"
[ -f "$SCRIPT" ] || { echo "no such job script: $JOB" >&2; exit 1; }

cd "${AKI_CODE:?run: source scripts/aki_ddi/cluster/env.sh first}"
mkdir -p logs

# sbatch passes this shell's environment to the job, including AKI_DDI_DATASET, which selects
# every raw/cache/output path. A shell left pointing at one dataset will quietly run the other
# dataset's job against the wrong files, so say loudly which one this is.
echo "================================================"
echo "  DATASET: ${AKI_DDI_DATASET:-aki_research}"
echo "  out    : ${AKI_DDI_OUT:-?}"
echo "================================================"

MAIL_ARGS=()
if [ -n "${AKI_EMAIL:-}" ]; then
    # END and FAIL only: BEGIN adds noise, and an array would mail once per task.
    MAIL_ARGS=(--mail-type=END,FAIL --mail-user="${AKI_EMAIL}")
    echo "notifications -> ${AKI_EMAIL}"
else
    echo "AKI_EMAIL not set — submitting without notifications"
fi

ID=$(sbatch --parsable "${MAIL_ARGS[@]}" "$@" "$SCRIPT")
echo "submitted job ${ID} from ${JOB}"
echo
echo "check status :  squeue -u \$USER"
echo "watch log    :  tail -f logs/*${ID%%_*}*.out"
echo "after it ends:  sacct -j ${ID%%_*} --format=JobID,JobName%20,State,Elapsed,MaxRSS,ExitCode"
