#!/bin/bash
# Runs every scan and transition sweep used in the report (2 jobs in parallel).
# eps = -0.3 is the mirror image of eps = +0.3 (Re w -> -Re w), so it is not rerun.
cd "$(dirname "$0")"
mkdir -p data
jobs=()
for d in 0.1 1 10; do
  if [ "$d" = "10" ]; then kmin=0.002; kmax=0.6; else kmin=0.01; kmax=3; fi
  for dU in 1 2 4; do
    for eps in 0 0.3; do
      jobs+=("./ekhi_es scanall $d $dU $eps $kmin $kmax 40 > data/scan_d${d}_dU${dU}_eps${eps}.dat")
    done
  done
done
for dU in 1 2 4; do
  for eps in 0 0.3; do
    jobs+=("./ekhi_es transition $dU $eps 0.01 100 21 28 > data/trans_dU${dU}_eps${eps}.dat")
  done
done
printf '%s\n' "${jobs[@]}" | xargs -P 2 -I{} bash -c '{}'
echo done
