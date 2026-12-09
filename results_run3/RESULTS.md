# Run 3: is the scrambled trace causal? + per-cell-advantage zero-start GRPO

Code: branch `claude/followup-scramble-percell` (`ca_traces/intervene.py`, new, analysis only; `ca_traces/grpo.py`
gains `--adv cell`, default unchanged). 1x RTX 4090, 3.65 h, $3.24 (runs 1-3 total $16.80).

## A. Scrambled vs trace: interventions on the T=10 SFT models (`runs/intervene/intervene.json`, n=2048 each)
Force x_0 and rows z_1..z_{k-1}, overwrite row z_k with the encoding of another state x'_k, let the model
generate the rest. "follow" = the answer equals the rollout of x'_k; "orig" = it equals the true answer.

| model | intervention at row k (k=1..9) | follow exact | orig exact | follow on cells where the two differ |
|---|---|---|---|---|
| trace | flip 1 cell / other state / random | 1.00 at every k | 0.00 | 1.00 |
| scrambled | flip 1 cell | 0.93-1.00 | 0.00 | 0.97-1.00 |
| scrambled | other state / random | 0.41-1.00 (1.00 at k=2,3,9) | 0.00 | 0.86-1.00 |
| scrambled | **plain** (true x_k written unscrambled) | same as random | 0.00 | 0.86-1.00 |

x_0 flipped with the original trace forced: the answer follows the trace 100% of the time and the input 0%, for both models.

**Conclusion:** the content of the intermediate tokens is causal, and neither model recomputes from the input.
The scrambled model reads tokens only through its learned cipher: a plain (human-legible) row is decoded as a
different state, so it has no access to the "naive" semantics.

## B. How the rows are read: layer-0 attention lookup (`attention` in intervene.json)
To predict cell i of row k+1, the CA needs the 3 true neighbours of that cell. In the scrambled model they sit
at cipher-permuted positions in row k. Mean attention mass per head (layer 0), compared with a random cell of
row k (~0.005-0.012 each):

| model | left neighbour | centre | right |
|---|---|---|---|
| trace | head 2: 0.37 | heads 6/7: 0.28/0.27 | heads 6/7: 0.26/0.26 |
| scrambled | heads 2/4/6: 0.14/0.19/0.09 | ~0.07-0.08 over heads 1,2,4,6,7 | ~0.06-0.08 over heads 1,2,3,4,6,7 |

Layers 1-3 attend uniformly in both models (relative entropy 1.00), so each CA step is a single layer-0 lookup
followed by MLPs. The scrambled model fetches the true neighbours by their cipher addresses. In other words, it
has learned the permutation and applies Rule 30 to true-state values. With a fixed permutation plus XOR per step,
"learning the scramble" and "unscrambling and then using the CA semantics" are the same computation, and this is
how the model implements it. Its lookups are more diffuse, with more mass on row k-1 and on x_0, which fits its
imperfect following of whole-row replacements at some steps. It never falls back to the original answer.

## C. Zero-start GRPO with per-cell advantage (`runs/grpo_cell/`, lr 1e-4, KL 0.02; compare run 2 `--adv seq`)
| run | --adv cell | --adv seq (run 2) |
|---|---|---|
| none, T=4 | 0.667 @4k, **0.842 @20k** | ~0.53 @4k, 0.835 @20k |
| free, T=4 | **0.754 @20k**, trace rows valid 0.0 | 0.553 @20k, rows valid ~0.0 |
| free, T=10 | 0.501 (plateau stop @6.9k) | 0.501 @15k |

Per-cell advantage speeds up early learning and lifts free T=4 from 0.55 to 0.75. But the free tokens are still
not a trace (validity 0, probe 0.53): the model learns the T=4 answer directly and ignores its tokens. At T=10,
where the direct route is impossible, nothing is learned. Better credit assignment on the answer does not let
answer-only reward bootstrap useful intermediate tokens.

## D. Are invented tokens improving while the answer is still at chance? (`zero_start_curves.png`)
Made with `plot_zero_start.py <dir holding results_run1..3> out.png`. Trend fits (OLS slope per 10k steps, ±95% CI)
for the T=10 zero-start runs:
| run | train reward | eval ans_cell | intermediate == true state |
|---|---|---|---|
| seq adv, 15k steps | +0.0002 ± 0.0005 | -0.0011 ± 0.0008 | -0.0003 ± 0.0002 |
| per-cell adv, 6.9k steps | +0.0008 ± 0.0016 | +0.0016 ± 0.0027 | +0.0026 ± 0.0010 (≈0.002 total, inside the chance band) |

Intermediate-token entropy stays at ~0.69 nats (uniform coin = 0.693) for the whole run. The tokens are sampled almost
at random, so they cannot carry information about the input. There is no sign of a code forming under chance-level
answers. At T=4 the answer does leave chance (seq adv ~11k steps, per-cell ~2.5k), but the intermediate tokens never
match the true state and stay near-uniform: the model learns the T=4 answer directly, as the `none` reference runs do.
