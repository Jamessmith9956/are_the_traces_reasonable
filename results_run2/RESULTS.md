# Run 2: zero-start GRPO, filler, partial-checkpoint GRPO, corrupted traces (T* = 10)

Follow-up to `results_run1/`. 1x RTX 4090 (cloud GPU, Secure tier, $0.89/h), 9.66 h, $8.59 (run 1 + run 2 total $13.56).
No training code, reward, model size, T grid or chance threshold was changed. Only CLI flags were used
(`--lr`, `--kl`, `--temperature`, `--patience`, `--micro_bs`, `--steps`, `--corrupt_frac`). The reward is
always the answer only. T=4 runs are diagnostics, not a change to the threshold grid.

Figure: `run2_summary.png`.

## 1. Why the run-1 zero-start run failed
In `results_run1/runs/grpo/free_zero_T10/log.jsonl`, entropy fell from 0.69 to 0.006 by step 100. By step 200,
100% of GRPO groups had zero advantage, so grad_norm was 0. The run was dead, and a longer run at the same
settings would do nothing.

## 2. Anti-collapse sweep (free, T=10, 1500 steps, `runs/grpo_diag/`)
| run | entropy | ans_cell |
|---|---|---|
| lr 3e-5 | collapsed by step 100 (killed) | - |
| kl 0.1 | ~0.69 throughout | 0.499 |
| lr 1e-4, kl 0.05 | ~0.69 throughout | 0.499 |
| lr 3e-5, kl 0.1, temp 1.2 | ~0.69 throughout | 0.498 |

KL to the (near-uniform) initial policy prevents collapse, but at these strengths the policy stays uniform and nothing is learned.

## 3. Long zero-start at T=10 (`runs/grpo_long/free_zero_T10_kl0.02`, lr 1e-4, kl 0.02, 15k steps)
At chance for all 15k steps: ans_cell 0.501, trace rows valid 0.0, probe 0.506.

## 4. Sanity check: can zero-start GRPO learn anything? (`runs/grpo_sanity/`, T=4, same settings)
| run | 3k steps | 20k steps |
|---|---|---|
| none (direct answer) | 0.515 | **0.835** (still rising) |
| free tokens | 0.501 | 0.553 (rows valid ~0.001) |

GRPO from scratch works, but it needs about 10x more steps than SFT, which solves T=4 in under 2k steps.
Adding free intermediate tokens *slows* it down, and the tokens it produces are not a trace.
So the T=10 null is mostly a statement about how weak the RL signal is: the answer-only reward cannot
bootstrap invented tokens at T=10 within this budget.

## 5. Filler at T=10 (`runs/sft/filler_T10`, 30k SFT steps)
ans_cell 0.501, chance. Same length and compute as trace, but no information, so it doesn't help.
Trace and scrambled (run 1) both reach 1.000. The benefit comes from the information or state the tokens carry, not
from extra positions.

## 6. GRPO from partly trained SFT checkpoints (`runs/sft_partial/`, `runs/grpo_partial/`, run-1 GRPO settings)
| init | ans_exact | trace_all_valid | during GRPO |
|---|---|---|---|
| trace, 550 SFT steps | 0.000 (cell 0.573) | 0.000 (rows 0.536) | rows valid -> 0.001 within 100 steps, answer -> chance |
| trace, 650 SFT steps | 0.557 | 0.556 | both dip to ~0.39-0.50, back to 0.56 at 1000 |
| scrambled, 1000 SFT steps | 0.289 | 0.283 | both drift down to ~0.15-0.27 |

`ans_exact|trace_valid` stayed at 1.0 and `ans_exact|trace_invalid` stayed at ~0 throughout: answers are
right only when the trace is valid. GRPO never improved the answer, and it never moved answer accuracy
apart from trace validity. Note: `final.json` evaluates the best checkpoint (step 0 in all three), so read
`log.jsonl` for the trajectories.

## 7. Corrupted training traces (`runs/sft_corrupt/`, trace + `--corrupt_frac`, 15k SFT steps)
corrupt 0.25 / 0.5 / 0.75: all reach ans 1.000 with trace_all_valid 1.000. Swapped rows cannot be predicted
from the input, so they act as label noise, and the model still outputs the true trace. In this setup
this does not produce "right answer, invalid trace".
