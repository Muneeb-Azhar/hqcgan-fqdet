#!/usr/bin/env bash
# Full Step-1 experiment on any machine with a GPU. Finished runs are skipped, so it is safe to re-launch.
# Usage: bash run_all.sh            (10 seeds)
#        SEEDS="0 1 2" bash run_all.sh   (3-seed pilot)
set -e
SEEDS=${SEEDS:-"0 1 2 3 4 5 6 7 8 9"}
ARMS="classical bottleneck matched hqcgan"

python test_quantum_equivalence.py
[ -f data/train_real.npy ] || python prepare_data.py --out data

# Loop seed-first so a partial run still gives complete same-seed pairs across arms.
for s in $SEEDS; do
  for a in $ARMS; do
    python train.py --arm "$a" --seed "$s" --data-dir data --out runs
  done
done

python evaluate.py --runs runs --data-dir data --out results.csv
python stats.py --results results.csv --runs runs
