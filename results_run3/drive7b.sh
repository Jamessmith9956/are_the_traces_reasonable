#!/bin/bash
cd /workspace/are_the_traces_reasonable
while [ ! -f drive7.done ]; do sleep 15; done
G="python -m ca_traces.grpo --adv cell --lr 1e-4 --kl 0.02 --micro_bs 32 --patience 50"
$G --condition none --T 4 --steps 20000 --out runs/grpo_cell/none_zero_T4 > logs/cell_none_T4.txt 2>&1 &
$G --condition free --T 4 --steps 20000 --out runs/grpo_cell/free_zero_T4 > logs/cell_free_T4.txt 2>&1 &
$G --condition free --T 10 --steps 15000 --out runs/grpo_cell/free_zero_T10 > logs/cell_free_T10.txt 2>&1 &
wait
echo done > drive7b.done
