#!/usr/bin/env bash
# Overnight sweep on 1-2 GPUs. Each job is small (~5M params), so we pack JOBS_PER_GPU per card.
# Usage: NGPU=2 JOBS_PER_GPU=3 ./sweep.sh [pilot|main|depth|corrupt]
set -u
NGPU=${NGPU:-2}; JPG=${JOBS_PER_GPU:-3}; STAGE=${1:-main}; OUT=${OUT:-runs}
STEPS=${STEPS:-20000}
mkdir -p $OUT logs
jobs_list() {
  case $STAGE in
    pilot)   # ~15 min: check the 'none' baseline fails and 'trace' succeeds before committing the night
      for c in none trace scrambled; do echo "--condition $c --T 8 --steps 3000 --out $OUT/pilot_${c}_T8"; done ;;
    main)    # headline figure: answer accuracy vs T for every condition
      for T in 2 4 6 8 12 16; do for c in none trace scrambled swapped filler; do
        echo "--condition $c --T $T --steps $STEPS --out $OUT/${c}_T${T}"; done; done ;;
    depth)   # how many layers does answer-only need? (calibrates the 'no reasoning tokens' ceiling)
      for L in 2 4 8 12; do for T in 4 8 12 16; do
        echo "--condition none --T $T --n_layer $L --steps $STEPS --out $OUT/none_T${T}_L${L}"; done; done ;;
    corrupt) # Valmeekam et al. style mixed correct/swapped traces
      for p in 0.25 0.5 0.75 0.9; do for c in trace scrambled; do
        echo "--condition $c --T 8 --corrupt_frac $p --steps $STEPS --out $OUT/${c}_T8_p${p}"; done; done ;;
  esac
}
i=0
jobs_list | while read -r args; do
  name=$(echo "$args" | sed 's/.*--out [^/]*\///'); gpu=$(( i % NGPU )); i=$((i+1))
  [ -f "$OUT/$name/final.json" ] && continue
  echo "CUDA_VISIBLE_DEVICES=$gpu python -m ca_traces.train $args > logs/$name.txt 2>&1"
done | xargs -P $((NGPU*JPG)) -I{} bash -c "{}"
python -m ca_traces.plot summary $OUT
python -m ca_traces.plot curves $OUT
