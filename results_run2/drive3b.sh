#!/bin/bash
cd /workspace/are_the_traces_reasonable
while [ ! -f drive3.done ]; do sleep 30; done
python -m ca_traces.train --condition filler --T 10 --steps 30000 --out runs/sft/filler_T10 > logs/filler_T10.txt 2>&1
echo done > drive3b.done
