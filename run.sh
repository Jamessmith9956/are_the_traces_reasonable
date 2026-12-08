#!/usr/bin/env bash
# RunPod runbook. Each stage is restartable (runs with a final.json are skipped).
#   ./run.sh setup | threshold | pick | diffusion | sft | grpo | free | varlen | block | report | all
# Env: NGPU (default: all visible), JOBS_PER_GPU (3), OUT (runs), TSTAR (override the picked T),
#      CHANCE (0.52: per-cell accuracy at or below this counts as "cannot predict at all").
set -u
NGPU=${NGPU:-$(nvidia-smi -L 2>/dev/null | wc -l)}; NGPU=${NGPU:-1}; [ "$NGPU" -ge 1 ] || NGPU=1
JPG=${JOBS_PER_GPU:-3}; OUT=${OUT:-runs}; CHANCE=${CHANCE:-0.52}
TH_STEPS=${TH_STEPS:-60000}; SFT_STEPS=${SFT_STEPS:-30000}; GRPO_STEPS=${GRPO_STEPS:-5000}
mkdir -p $OUT logs

launch() {  # reads "module|args|outdir" lines, runs them packed onto GPUs
  i=0
  while IFS='|' read -r mod args out; do
    [ -f "$out/final.json" ] && { echo "skip $out"; continue; }
    gpu=$(( i % NGPU )); i=$((i+1))
    echo "CUDA_VISIBLE_DEVICES=$gpu python -m ca_traces.$mod $args --out $out > logs/$(basename $out).txt 2>&1"
  done | xargs -P $((NGPU*JPG)) -I{} bash -c "{}"
}
tstar() { [ -n "${TSTAR:-}" ] && echo $TSTAR || cat $OUT/T_star.txt; }

stage_setup() { pip install -q torch numpy matplotlib; python -c "import torch;print(torch.cuda.device_count(),'GPUs')"; }

stage_threshold() {  # 1) answer-only transformer, long training, across T
  for T in 4 6 8 10 12 14 16; do echo "train|--condition none --T $T --steps $TH_STEPS --eval_every 2000|$OUT/threshold/none_T$T"; done | launch
}

stage_pick() {  # smallest T where the answer-only transformer is at chance per cell
  python - "$OUT" "$CHANCE" <<'PY'
import glob, json, sys
root, chance = sys.argv[1], float(sys.argv[2])
fs = sorted((json.load(open(f)) for f in glob.glob(f"{root}/threshold/none_T*/final.json")), key=lambda f: f["T"])
for f in fs: print(f"T={f['T']:2d}  ans_cell={f['ans_cell']:.4f}  ans_exact={f['ans_exact']:.4f}")
hit = [f["T"] for f in fs if f["ans_cell"] <= chance]
if not hit: sys.exit(f"no T reached chance (<= {chance}); extend the T grid")
open(f"{root}/T_star.txt", "w").write(str(hit[0])); print("T* =", hit[0])
PY
}

jobs_diffusion() {  # 2) same-size masked diffusion: single pass (s1) and multi-step, at T*-2, T*, T*+2
  T=$(tstar)
  for t in $((T-2)) $T $((T+2)); do echo "diffusion|--T $t --steps $TH_STEPS|$OUT/diffusion/diff_T$t"; done
}
jobs_sft() {  # 3) SFT at T*: no intermediates, scrambled, swapped, true
  T=$(tstar)
  for c in none scrambled swapped trace; do echo "train|--condition $c --T $T --steps $SFT_STEPS|$OUT/sft/${c}_T$T"; done
}
jobs_block() {  # ablation: one forward pass per row (next-row prediction) instead of one per cell
  T=$(tstar)
  for c in none scrambled swapped trace; do echo "block|--condition $c --T $T --steps $SFT_STEPS|$OUT/block/${c}_T$T"; done
}
stage_block() { jobs_block | launch; python -m ca_traces.block --summary $OUT/block; }
stage_diffusion() { jobs_diffusion | launch; }
stage_sft() { jobs_sft | launch; }

stage_grpo() {  # 4) GRPO from every SFT checkpoint, answer reward only; plus zero-start free tokens
  T=$(tstar)
  { for c in none scrambled swapped trace; do echo "grpo|--init $OUT/sft/${c}_T$T --steps $GRPO_STEPS|$OUT/grpo/${c}_T$T"; done
    echo "grpo|--condition free --T $T --steps $GRPO_STEPS|$OUT/grpo/free_zero_T$T"; } | launch
}

stage_free() {  # 5) only if zero-start struggled: format pre-training on random trace+answer, then GRPO
  T=$(tstar); f=$OUT/grpo/free_zero_T$T/final.json
  python -c "import json,sys; sys.exit(0 if json.load(open('$f'))['ans_cell'] < 0.6 else 1)" || { echo "zero-start did fine; skipping"; return; }
  echo "train|--condition free --random_targets --T $T --steps 2000|$OUT/free_fmt/fmt_T$T" | launch
  echo "grpo|--init $OUT/free_fmt/fmt_T$T --steps $GRPO_STEPS|$OUT/grpo/free_fmt_T$T" | launch
}

stage_varlen() {  # 6) the model sets its own reasoning length (SEP = another row, ANS = answer), up to 2T rows
  T=$(tstar); R=$((2*T))
  for c in trace scrambled swapped; do echo "train|--condition $c --T $T --varlen_rows $R --steps $SFT_STEPS|$OUT/sft_varlen/${c}_T$T"; done | launch
  { for c in trace scrambled swapped; do echo "grpo|--init $OUT/sft_varlen/${c}_T$T --steps $GRPO_STEPS|$OUT/grpo_varlen/${c}_T$T"; done
    echo "grpo|--condition free --T $T --varlen_rows $R --steps $GRPO_STEPS|$OUT/grpo_varlen/free_zero_T$T"; } | launch
  # staged harness removal, only if the unaided zero start struggled: ANS blocked before row T-1, floor annealed to 0
  f=$OUT/grpo_varlen/free_zero_T$T/final.json
  python -c "import json,sys; sys.exit(0 if json.load(open('$f'))['ans_cell'] < 0.6 else 1)" || { echo "varlen zero-start did fine"; return; }
  echo "grpo|--condition free --T $T --varlen_rows $R --min_rows $((T-1)) --steps $GRPO_STEPS|$OUT/grpo_varlen/free_floor_T$T" | launch
}

stage_report() {
  for d in $OUT/sft/*/ $OUT/sft_varlen/*/; do [ -f $d/model.pt ] || continue; [ -f $d/probe.json ] || python -m ca_traces.probe $d; done
  python -m ca_traces.plot report $OUT
  [ -d $OUT/block ] && { echo "== block ablation =="; python -m ca_traces.block --summary $OUT/block; }
  T=$(tstar); python -m ca_traces.plot spacetime $OUT/grpo/*_T$T
}

case ${1:-all} in
  all) stage_threshold; stage_pick && { { jobs_diffusion; jobs_sft; jobs_block; } | launch; stage_grpo; stage_free; stage_varlen; stage_report; } ;;
  *) stage_$1 ;;
esac
