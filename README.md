## Disclaimer: This is a piece of automated research designed to answer a question I had after seeing Kambhampati discuss distillation on a panel at neurips 2026


# Are the traces reasonable? Intermediate tokens with no meaning, outside LLMs

Motivation: Kambhampati et al., *Stop Anthropomorphizing Intermediate Tokens as Reasoning/Thinking Traces*
(arXiv 2504.09762), and its ref. 74, Valmeekam et al., *Beyond Semantics: The Unreasonable Effectiveness of
Reasonless Intermediate Tokens* (TMLR 2026).

**Hypothesis:** intermediate tokens help because they give the model extra *serial computation* and *state*, not
because they mean anything. If that is right, (a) tokens no human can read should work as well as true ones,
(b) tokens trained **only** through the answer should become useful without ever having a target, and (c) other 
architectures providing additional computational depth should perform at least as well.
(e.g. looped transformers/diffusion models)

## Task: Rule-30 cellular automaton rollout

Input: a random binary ring `x_0` of width W=32. Output: the row `x_T` after T steps of Rule 30. Rule 30 is chaotic
and has no known shortcut, so a fixed-depth model can only fit a few steps into each layer.

As in LLM reasoning SFT we have an open and close tags, in this case `SEP` and `ANS` definine the intermidate rows, while the answer directly follows them.
Answers take the form of a row of tokens, 1 or 0, representing the final answer.
```
BOS x_0[W]  SEP z_1[W] ... SEP z_{T-1}[W]  ANS x_T[W]
```
We use SFT to train several variants to produce answers using various traces, where we have used the true intermediate steps as a proxy for reasoning traces.
By default the harness handles the format, the model only generates the 0/1 outputs.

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
| `varlen` | **The model sets its own reasoning length.** After each row it picks `SEP` (another row) or `ANS` (answer), up to 2T rows. SFT on `trace`/`scrambled`/`swapped` also supervises the delimiters (T−1 rows, like `</think>` in LLM SFT data), then GRPO with the answer-only reward. Plus a zero start; if that stays below 0.6 per-cell accuracy, a run with **staged harness removal**. |
| `report` | Produces `threshold.png`, `sft_vs_grpo.png`, `grpo_curves.png`, the per-run `probe.png`, `spacetime.png` and a printed table. |

```bash
git clone <repo> && cd are_the_traces_reasonable && git checkout claude/reasoning-tokens-toy-demo-sppxg4
./run.sh setup
./run.sh all            # or one stage at a time: threshold, pick, diffusion, sft, grpo, free, report
```
Stages can be restarted: any finished run (one with `final.json`) is skipped. Knobs: `NGPU`, `JOBS_PER_GPU` (3),
`TH_STEPS`, `SFT_STEPS`, `GRPO_STEPS`, `CHANCE`, `TSTAR`.

### GRPO details (`ca_traces/grpo.py`)
* 64 inputs × 8 samples per step at temperature 1. The model reads back its own sampled intermediate rows.
* The reward is the fraction of answer cells correct (`--reward exact` gives a sparse whole-row reward). Advantages
  are standardized within each group of 8 samples.
* Optional KL penalty: `--kl`. The learning rate is 2e-5 from a checkpoint and 3e-4 from scratch.
* Logged quantities: sampled reward, greedy answer accuracy, validity of the model's own trace as a Rule30 rollout, entropy of the
  intermediate tokens, and the fraction of groups with zero advantage.

### Variable length and staged harness removal (`ca_traces/varlen.py`)
This introduces models managing their own reasoning length, as real LLMs do. This is acheived by first training with the harness and then
removing the harness in stages.
* Rows keep the answer's exact format. Only the *number* of rows is free. The cap R=2T plays the role of a context
  limit. A length penalty exists (`--length_penalty`) but is off, as in most LLM RL recipes.
* GRPO updates the model's `SEP`/`ANS` choices with the same answer-only advantage as every other token.
  Log-probabilities use the same restricted choice sets as sampling.
* `--min_rows k`: `ANS` is blocked until k rows exist, and k anneals linearly to 0 over `--anneal_steps`. The
  continue-or-stop decision always belongs to the model, so only the floor is withdrawn. (The first design forced a
  fraction of rollouts to exactly T−1 rows. The model's own stop decision then went untrained and collapsed to
  0 rows once forcing faded.)
* Metrics: `rows_mean`, `rows_eq_T-1`, a histogram of row counts, `chain_valid` (every decoded row is a correct CA
  step, ending in the answer), and answer accuracy split by chain validity. The probes run per row position.
* Caveat with a single T per run this tests whether the model *finds* a useful length, not whether it
  *adapts* length to difficulty.

### Measuring what the tokens mean
* **Validity:** decode the model's own rows (undoing the cipher for `scrambled`) and check that each one is a correct
  CA step from the previous row. Report answer accuracy separately for samples with a valid trace and with an
  invalid one.
* **Linear probes** (`ca_traces/probe.py`): a logistic regression from each generated row `z_k` to each true state
  `x_t`, scored on held-out data, with a baseline from `x_0`. The cipher is affine in the bits, so a correct scrambled
  trace probes at 1.0, the same as a true trace. This is the only meaning metric that also works for `free`.
  `python -m ca_traces.probe <run> 256` runs an MLP probe instead.

## How do we know T steps is enough?
The threshold is found empirically, I could not prove that any given model size lacks the depth to calculate the answer:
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
* In fixed-length mode the harness writes the format, so format pre-training on random targets (stage `free`)
  mainly sets the initial token distribution. The `varlen` floor is the main help. If the zero-start model never
  produces anything useful, the next step is a curriculum over T (not built yet).
* The diffusion model diffuses over the answer only. Its multi-step sampling adds serial compute but no scratch
  space.
* The `filler` condition is still in the code but is not part of `run.sh`.
