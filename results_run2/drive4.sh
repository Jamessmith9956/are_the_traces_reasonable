#!/bin/bash
cd /workspace/are_the_traces_reasonable
G="python -m ca_traces.grpo --patience 100000 --micro_bs 32 --lr 1e-4"
$G --condition free --T 10 --steps 15000 --kl 0.02 --out runs/grpo_long/free_zero_T10_kl0.02 > logs/long_kl0.02.txt 2>&1 &
$G --condition free --T 10 --steps 15000 --kl 0.01 --out runs/grpo_long/free_zero_T10_kl0.01 > logs/long_kl0.01.txt 2>&1 &
$G --condition free --T 4 --steps 3000 --kl 0.02 --out runs/grpo_sanity/free_zero_T4_kl0.02 > logs/sanity_free_T4.txt 2>&1 &
$G --condition none --T 4 --steps 3000 --kl 0.02 --out runs/grpo_sanity/none_zero_T4_kl0.02 > logs/sanity_none_T4.txt 2>&1 &
wait
echo done > drive4.done
