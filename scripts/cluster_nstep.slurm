#!/bin/bash
# n-step test (2026-12-06): two short stage A runs from scratch, one after the other in one job (one GPU, the same
# node for both): n_step 5 (0.5 s of real rewards at 10 Hz decisions, the default) and n_step 10 (1 s). Compare their
# evals (lap time, crashes per 100 km) at the same steps: the eval lines of each log.
#
#   cd ~/f1/f1-simulator
#   sbatch scripts/cluster_nstep.slurm                         # 1M decisions each
#   sbatch --export=ALL,STEPS=1500000 scripts/cluster_nstep.slurm
#   tail -f runs/nstep/n5.log runs/nstep/n10.log
#
# Each run's checkpoints and log.jsonl go under runs/nstep/n<k>/middle/stage-a (not the real stage A's folder).
#SBATCH --job-name=f1-nstep
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=runs/slurm-%j.out
#SBATCH --partition=openlab-queue
#SBATCH --account=openlab-korisnici
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
PRESET=${PRESET:-cluster}
STEPS=${STEPS:-1000000}
NSTEPS=${NSTEPS:-"5 10"}
mkdir -p runs/nstep
export MALLOC_MMAP_THRESHOLD_=131072 MALLOC_ARENA_MAX=2
for N in $NSTEPS; do
    OUT=runs/nstep/n$N
    if [ -e "$OUT/middle/stage-a/latest.npz" ]; then echo "$OUT already holds a run: move it away first"; exit 1; fi
    echo "$(date '+%F %T') n_step $N: $STEPS steps, preset $PRESET, log runs/nstep/n$N.log"
    .venv/bin/f1sim-train --tracks tracks --preset "$PRESET" --steps "$STEPS" --patience 0 --n-step "$N" --out "$OUT" > "runs/nstep/n$N.log" 2>&1
done
echo "$(date '+%F %T') done"
