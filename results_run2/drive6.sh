#!/bin/bash
cd /workspace/are_the_traces_reasonable
for p in 0.25 0.5 0.75; do
  python -m ca_traces.train --condition trace --T 10 --corrupt_frac $p --steps 15000 --out runs/sft_corrupt/trace_T10_c$p > logs/corrupt_c$p.txt 2>&1 &
done
wait
echo done > drive6.done
