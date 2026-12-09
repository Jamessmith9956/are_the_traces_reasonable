#!/bin/bash
cd /workspace/are_the_traces_reasonable
G="python -m ca_traces.grpo --adv cell --lr 1e-4 --kl 0.02 --micro_bs 32 --patience 50"
python -m ca_traces.intervene runs/sft/scrambled_T10 runs/sft/trace_T10 --n 2048 --n_attn 64 --out runs/intervene > logs/intervene.txt 2>&1 &
$G --condition none --T 4 --steps 20000 --out runs/grpo_cell/none_zero_T4 > logs/cell_none_T4.txt 2>&1 &
$G --condition free --T 4 --steps 20000 --out runs/grpo_cell/free_zero_T4 > logs/cell_free_T4.txt 2>&1 &
$G --condition free --T 10 --steps 15000 --out runs/grpo_cell/free_zero_T10 > logs/cell_free_T10.txt 2>&1 &
wait
echo done > drive7.done
