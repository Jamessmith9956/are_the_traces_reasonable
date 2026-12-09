#!/bin/bash
cd /workspace/are_the_traces_reasonable
for c in trace_T10_s550 trace_T10_s650 scrambled_T10_s1000; do
  python -m ca_traces.grpo --init runs/sft_partial/$c --steps 2000 --micro_bs 32 --out runs/grpo_partial/$c > logs/grpo_partial_$c.txt 2>&1 &
done
wait
echo done > drive5.done
