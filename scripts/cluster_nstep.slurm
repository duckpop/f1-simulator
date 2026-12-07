#!/bin/bash
# n-step test (2026-12-06): a short stage A run from scratch at one n_step, one job per n_step (the 4 x 2048 networks
# make a run too long for two in one day). n_step 5: 0.5 s of real rewards at 10 Hz decisions (the default); 10: 1 s.
# Compare the runs' evals (lap time, crashes per 100 km) at the same steps: the eval lines of each log.
#
#   cd ~/f1/f1-simulator
#   J=$(sbatch --parsable scripts/cluster_nstep.slurm 5) && sbatch --dependency=afterany:$J scripts/cluster_nstep.slurm 10
#   sbatch --export=ALL,STEPS=300000 scripts/cluster_nstep.slurm 7      # 500k decisions by default (a third of stage A)
#   tail -f runs/nstep/n5.log
#
# Each run's checkpoints and log.jsonl go under runs/nstep/n<k>/middle/stage-a (not the real stage A's folder).
# 15 minutes before the time limit SLURM sends SIGTERM: the trainer stops after its chunk and saves latest.npz.
#SBATCH --job-name=f1-nstep
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --signal=B:TERM@900
#SBATCH --output=runs/slurm-%j.out
#SBATCH --partition=openlab-queue
#SBATCH --account=openlab-korisnici
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
N=${1:-${N:-5}}
PRESET=${PRESET:-cluster}
STEPS=${STEPS:-500000}
OUT=runs/nstep/n$N
mkdir -p runs/nstep
if [ -e "$OUT/middle/stage-a/latest.npz" ]; then echo "$OUT already holds a run: move it away first"; exit 1; fi
export MALLOC_MMAP_THRESHOLD_=131072 MALLOC_ARENA_MAX=2
echo "$(date '+%F %T') n_step $N: $STEPS steps, preset $PRESET, log runs/nstep/n$N.log"
exec .venv/bin/f1sim-train --tracks tracks --preset "$PRESET" --steps "$STEPS" --patience 0 --n-step "$N" --out "$OUT" > "runs/nstep/n$N.log" 2>&1
