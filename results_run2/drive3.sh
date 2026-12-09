#!/bin/bash
cd /workspace/are_the_traces_reasonable
G="python -m ca_traces.grpo --condition free --T 10 --steps 1500 --patience 100000 --micro_bs 64"
$G --lr 3e-5             --out runs/grpo_diag/lr3e-5      > logs/diag_lr3e-5.txt 2>&1 &
$G --kl 0.1              --out runs/grpo_diag/kl0.1       > logs/diag_kl0.1.txt 2>&1 &
$G --lr 1e-4 --kl 0.05   --out runs/grpo_diag/lr1e-4_kl0.05 > logs/diag_lr1e-4_kl0.05.txt 2>&1 &
$G --lr 3e-5 --kl 0.1 --temperature 1.2 --out runs/grpo_diag/lr3e-5_kl0.1_t1.2 > logs/diag_lr3e-5_kl0.1_t1.2.txt 2>&1 &
python -m ca_traces.train --condition filler --T 10 --steps 30000 --out runs/sft/filler_T10 > logs/filler_T10.txt 2>&1 &
wait
echo done > drive3.done
