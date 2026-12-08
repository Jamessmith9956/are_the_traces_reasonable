# Are the traces reasonable? A one-night toy demo of intermediate tokens with no meaning, outside LLMs

Motivation: Kambhampati et al., *Stop Anthropomorphizing Intermediate Tokens as Reasoning/Thinking Traces*
(arXiv 2504.09762), and its ref. 74, Valmeekam et al., *Beyond Semantics: The Unreasonable Effectiveness of
Reasonless Intermediate Tokens* (TMLR 2026). That paper used A* traces on mazes.

**Claim tested:** intermediate tokens help because they give the model extra *serial computation* and a place to
store *state*. They do not help because they mean anything to a human. So tokens a human cannot read should help just
as much, and tokens that look right (valid steps) should not need to be the reason the answer is right.

## Task: elementary cellular automaton rollout (Rule 30)

Input: a random binary ring `x_0` of width W (default 32). Output: the row `x_T` after T steps of Rule 30.

Why this task:
* **It needs serial computation.** Rule 30 is chaotic and has no known shortcut. Each cell of `x_T` depends on
  2T+1 input cells. A model with a fixed number of layers can only fit a few steps into each layer, so answering
  directly hits a ceiling that rises with depth. **T is a clean difficulty knob.**
* **It is cheap.** The sequences have about T·(W+1)+W tokens (≈560 at T=16). The model is a 4-layer, d=256 GPT
  (~3M parameters). Data is generated as it is needed, so there is no dataset and no overfitting.
* **It gives partial credit.** Per-cell accuracy (chance is 0.5), exact-row accuracy, and accuracy against T.
* **It is easy to see.** Space-time diagrams show the truth, the model's raw tokens, the decoded tokens, and the errors.
* **Trace validity can be checked exactly,** like A*. Each intermediate row is either a correct CA update of the
  previous row or it is not.

## Conditions (what goes in the T−1 intermediate rows)

| condition   | intermediate tokens                                          | what it tests |
|-------------|--------------------------------------------------------------|---------------|
| `none`      | none: answer straight after the input                        | the fixed-depth baseline |
| `trace`     | the true states `x_1..x_{T-1}`                               | ordinary chain of thought |
| `scrambled` | `x_t[perm_t] XOR mask_t`, a fixed secret cipher per step     | **same information, no human meaning**, spatial locality destroyed |
| `swapped`   | the rollout of an *unrelated* input (as in Valmeekam et al.) | tokens shaped like a trace but carrying no information |
| `filler`    | `FILL` tokens of the same length                             | same compute, no information (pause tokens) |

`--corrupt_frac p` mixes in swapped traces with probability p, to reproduce the mixed correct/swapped sweep.

Evaluation always runs **free**: the model reads back its *own* generated intermediate tokens. We log:
* answer accuracy (exact row and per cell);
* trace validity after decoding, i.e. whether each row is a valid CA step of the model's previous row;
* `ans_exact|trace_valid` and `ans_exact|trace_invalid`, which show how tightly answer correctness depends on trace validity.

## Pilot result (CPU, 0.1M params, W=12, T=6, 2 layers, 2k steps, about 3 minutes)

| cond | answer exact | answer cell | trace fully valid |
|---|---|---|---|
| none | 0.000 | 0.53 | – |
| filler | 0.004 | 0.52 | – |
| swapped | 0.002 | 0.50 | 0.00 (yet 80% of its rows are valid CA steps) |
| trace | **1.000** | 1.00 | 1.00 |
| scrambled | **0.604** (still rising) | 0.93 | 0.60 |

![pilot](pilot_spacetime.png)

Note the `swapped` row. The model learns to generate a *valid-looking Rule-30 rollout* from an invented start.
It looks like reasoning, but it is useless for the answer.

## Running it (1–2× 4090)

```bash
pip install torch numpy matplotlib
NGPU=2 JOBS_PER_GPU=3 ./sweep.sh pilot     # ~15 min sanity check at T=8
NGPU=2 JOBS_PER_GPU=3 ./sweep.sh main      # 5 conditions x T in {2,4,6,8,12,16} = 30 runs (the headline)
NGPU=2 JOBS_PER_GPU=3 ./sweep.sh depth     # optional: layers needed by answer-only
NGPU=2 JOBS_PER_GPU=3 ./sweep.sh corrupt   # optional: mixed swapped-trace sweep
python -m ca_traces.plot spacetime runs/trace_T12 runs/scrambled_T12 runs/swapped_T12 runs/none_T12
```
The sweep skips any run that already has `final.json`, so it can be restarted safely. Outputs: `runs/summary.png`
(accuracy against T per condition), `runs/curves.png`, the table printed to stdout, and `final_samples.npz`
(per-sample arrays for the validity/correctness analysis). Add `--compile` for extra speed.

**Budget guess (not measured on a GPU yet):** about 10–30 minutes per run at 20k steps. The `main` stage should fit
in about 4–6 hours on 2 cards. Run `pilot` first and adjust `STEPS` from its timings.

## What to expect and how to read it
* `none` and `filler` hold up at small T and then fall to chance per cell. Where they fall moves later with depth
  (the `depth` stage).
* `trace` stays near 100% for every T.
* `scrambled` is the key result. If it tracks `trace`, the benefit comes from the computation the tokens allow, not
  from their meaning. It may learn more slowly, because the cipher destroys locality: each scrambled cell needs
  attention to look up its permuted neighbours. That gap is itself worth reporting: "meaning" can matter only
  through how easy the trace is to compute.
* `swapped` matches `none`, while still producing traces that look valid.

## Stretch goals (if time is left)
* **Tokens the model invents itself:** train with only the answer supervised, using REINFORCE/GRPO over K free
  binary tokens, or Coconut-style continuous thoughts with backpropagation through the K steps. Then probe whether
  the learned tokens linearly decode to `x_t`.
* Test other rules (`--rule 110`, `--rule 90`); rule 90 is linear, so a shortcut probably exists.
* Train at one T and test at another T (length generalization).
