# Are the traces reasonable? Intermediate tokens with no meaning, outside LLMs

Motivation: Kambhampati et al., *Stop Anthropomorphizing Intermediate Tokens as Reasoning/Thinking Traces*
(arXiv 2504.09762), and its ref. 74, Valmeekam et al., *Beyond Semantics: The Unreasonable Effectiveness of
Reasonless Intermediate Tokens* (TMLR 2026).

**Hypothesis:** intermediate tokens help because they give the model extra *serial computation* and *state*, not
because they mean anything. If that is right, (a) tokens no human can read should work as well as true ones, and
(b) tokens trained **only** through the answer should become useful without ever having a target.

## Task: Rule-30 cellular automaton rollout

Input: a random binary ring `x_0` of width W=32. Output: the row `x_T` after T steps of Rule 30. Rule 30 is chaotic
and has no known shortcut, so a fixed-depth model can only fit a few steps into each layer. **T is the difficulty knob.**

Every intermediate row has **exactly the same format as the answer**: W binary cells after a delimiter, the same
convention as reasoning traces. `SEP` opens an intermediate row; `ANS` opens the answer (the analogue of `</think>`).
```
BOS x_0[W]  SEP z_1[W] ... SEP z_{T-1}[W]  ANS x_T[W]
```
The harness writes the delimiters. The model chooses only the 0/1 cells, so every condition gets the same compute budget.

| condition   | intermediate rows `z_t`                                    | how they're trained |
|-------------|------------------------------------------------------------|----------|
| `none`      | none: the answer follows the input directly                | – |
| `trace`     | the true states `x_t`                                      | SFT target |
| `scrambled` | `x_t[perm_t] XOR mask_t` (a fixed secret cipher per step)  | SFT target |
| `swapped`   | the true rollout of an **unrelated** input (as in Valmeekam et al.) | SFT target |
| `free`      | whatever the model emits                                   | **never a target** |

## The experiment plan (`run.sh`)

| stage | what it does |
|---|---|
| `threshold` | Answer-only transformer (4 layers, d=256, ~3M params), long training (60k steps) at T ∈ {4,…,16}. |
| `pick` | T* = the smallest T where per-cell accuracy is at chance (≤ 0.52, chance is 0.50). Override with `TSTAR=`. |
| `diffusion` | Masked discrete diffusion with the same backbone (bidirectional) at T*−2, T*, T*+2. Reported for 1 pass and for 2, 4 and W unmasking steps. |
| `sft` | At T*: `none`, `scrambled`, `swapped`, `trace`. |
| `grpo` | GRPO from every SFT checkpoint with an **answer-only reward**, plus `free` from a **random initialization** (zero start). It stops at a plateau (no gain in greedy answer accuracy for 10 evals) or after 5000 steps. |
| `free` | Runs only if the zero-start model stays below 0.6 per-cell accuracy: format pre-training on random intermediate rows and answers, then GRPO. |
| `report` | Produces `threshold.png`, `sft_vs_grpo.png`, `grpo_curves.png`, the per-run `probe.png`, `spacetime.png` and a printed table. |

```bash
git clone <repo> && cd are_the_traces_reasonable && git checkout claude/reasoning-tokens-toy-demo-sppxg4
./run.sh setup
./run.sh all            # or one stage at a time: threshold, pick, diffusion, sft, grpo, free, report
```
Stages can be restarted: any finished run (one with `final.json`) is skipped. Knobs: `NGPU`, `JOBS_PER_GPU` (3),
`TH_STEPS`, `SFT_STEPS`, `GRPO_STEPS`, `CHANCE`, `TSTAR`.
**Timing is not measured on a GPU yet.** My rough guess is 6–8 hours on 2× 4090. Check `logs/` after the first
`threshold` evaluation and reduce `TH_STEPS` if needed.

### GRPO details (`ca_traces/grpo.py`)
* 64 inputs × 8 samples per step at temperature 1. The model reads back its own sampled intermediate rows.
* The reward is the fraction of answer cells correct (`--reward exact` gives a sparse whole-row reward). Advantages
  are standardized within each group of 8 samples.
* The policy gradient applies to **every generated token**, intermediate rows included, but the only reward is the
  answer, so no intermediate token ever has a target. Optional KL penalty: `--kl`. The learning rate is 2e-5 from a
  checkpoint and 3e-4 from scratch.
* Logged quantities: sampled reward, greedy answer accuracy, validity of the model's own trace, entropy of the
  intermediate tokens (to spot collapse or drift), and the fraction of groups with zero advantage.

### Measuring what the tokens mean
* **Validity:** decode the model's own rows (undoing the cipher for `scrambled`) and check that each one is a correct
  CA step from the previous row. Report answer accuracy separately for samples with a valid trace and with an
  invalid one.
* **Linear probes** (`ca_traces/probe.py`): a logistic regression from each generated row `z_k` to each true state
  `x_t`, scored on held-out data, with a baseline from `x_0`. The cipher is affine in the bits, so a correct scrambled
  trace probes at 1.0, the same as a true trace. This is the only meaning metric that also works for `free`.
  `python -m ca_traces.probe <run> 256` runs an MLP probe instead.

## Can "cannot predict at all" be proved instead of measured?
Not for a specific T and model size, so the threshold is found empirically:
* **Light cone:** `x_T[i]` depends on 2T+1 input cells. Rule 30 is `l XOR (c OR r)`, so the left edge of the cone
  enters linearly, but the rest is chaotic.
* **Counting:** the model is translation-equivariant, so it only needs one function of 2T+1 bits, a table of
  2^(2T+1) bits. At ~3M parameters there is no capacity obstruction until T ≈ 12. Below that, failure comes from
  depth and learnability, not from expressiveness.
* **Complexity theory:** fixed-depth transformers sit inside TC0. Predicting some cellular automata (Rule 110) is
  P-complete, so for *growing* T a fixed-depth model fails unless TC0 = P. That is an asymptotic statement and
  gives no concrete T, and Rule 30's own complexity is open.

## Small CPU results so far (W=12, 2 layers, d=64, 0.1M params; checks the pipeline, not the final numbers)
At T=6 and 2k SFT steps the answer was exactly right for: none 0.00, swapped 0.00, filler 0.00, trace 1.00,
scrambled 0.60 (still rising). At T=4 after 60 GRPO steps, the probes scored trace 1.00, scrambled 0.92 and swapped
0.56. The cipher is invisible to a human but obvious to a linear probe.

![pilot](pilot_spacetime.png)

## Caveats
* Because the harness writes the format, a zero-start model already emits rows in the right format. Format
  pre-training on random targets therefore mainly sets the initial token distribution. If zero start fails, the
  more useful help is likely a curriculum over T or the denser reward (already the default).
* The diffusion model diffuses over the answer only. Its multi-step sampling adds serial compute but no scratch
  space.
* The `filler` condition is still in the code but is not part of `run.sh`.
