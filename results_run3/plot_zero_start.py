import json, sys, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = sys.argv[1]; OUT = sys.argv[2]
runs = {  # (T, label, path, color, dashed)
 "T4": [("none, seq adv (ref)", "results_run2/runs/grpo_sanity/none_zero_T4_kl0.02_long", "#00b894", True),
        ("none, per-cell adv (ref)", "results_run3/runs/grpo_cell/none_zero_T4", "#f2a600", True),
        ("free tokens, seq adv", "results_run2/runs/grpo_sanity/free_zero_T4_kl0.02_long", "#257de0", False),
        ("free tokens, per-cell adv", "results_run3/runs/grpo_cell/free_zero_T4", "#f47230", False)],
 "T10": [("free, run-1 default (collapsed)", "results_run1/runs/grpo/free_zero_T10", "#ee7fac", False),
         ("free tokens, seq adv", "results_run2/runs/grpo_long/free_zero_T10_kl0.02", "#257de0", False),
         ("free tokens, per-cell adv", "results_run3/runs/grpo_cell/free_zero_T10", "#f47230", False)]}
INK, INK2, GRID = "#1a1a1a", "#6b6b6b", "#e6e6e6"
def load(p):
    L = [json.loads(l) for l in open(f"{R}/{p}/log.jsonl")]
    return [r for r in L if "ans_cell" in r], [r for r in L if "reward" in r]
def roll(y, w):
    y = np.asarray(y, float); c = np.convolve(y, np.ones(w) / w, "valid"); return c
rows = [("eval answer per-cell acc (1024 inputs)", "ev", "ans_cell", 0.0055),
        ("train reward = answer per-cell acc\n(512 rollouts, 500-step rolling mean)", "tr", "reward", 0.0039 / np.sqrt(50)),
        ("intermediate cells == true state\n(free tokens only)", "ev", "trace_cell", 0.0018),
        ("intermediate-token entropy (nats)\n(free tokens only; uniform = 0.693)", "tr", "entropy_trace", None)]
fig, axs = plt.subplots(len(rows), 2, figsize=(14, 13), sharex="col")
stats = []
for c, (T, rs) in enumerate(runs.items()):
    for r_i, (title, src, key, sd) in enumerate(rows):
        ax = axs[r_i, c]
        for lab, p, col, dash in rs:
            ev, tr = load(p)
            d = ev if src == "ev" else tr
            d = [x for x in d if key in x and x[key] == x[key]]
            if not d: continue
            x = np.array([x["step"] for x in d]); y = np.array([x[key] for x in d], float)
            if src == "tr" and key == "reward":
                y = roll(y, 50); x = x[49:]
            ax.plot(x, y, color=col, lw=1.6 if not dash else 1.2, ls=(0, (4, 2)) if dash else "-", label=lab)
        if sd is not None:
            ax.axhspan(0.5 - 2 * sd, 0.5 + 2 * sd, color="#bdbdbd", alpha=0.35, lw=0)
            ax.axhline(0.5, color=INK2, lw=0.8, ls=(0, (2, 2)))
        if key in ("ans_cell", "reward") and T == "T10":
            ax.set_ylim(0.485, 0.515)
        if key == "trace_cell": ax.set_ylim(0.49, 0.52) if T == "T10" else ax.set_ylim(0.45, 0.6)
        if key == "entropy_trace": ax.set_ylim(-0.02, 0.72)
        ax.set_title(f"T={T[1:]}: {title}", loc="left", fontsize=9, color=INK)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        for s in ("left", "bottom"): ax.spines[s].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=8); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        if r_i == 0: ax.legend(fontsize=8, frameon=False, loc="upper left")
    axs[-1, c].set_xlabel("GRPO step", fontsize=9, color=INK2)
fig.text(0.5, 0.005, "grey band = 0.5 ± 2σ for a model guessing at chance (cells treated as independent)", ha="center", fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.01, 1, 1)); fig.savefig(OUT, dpi=120)
# trend statistics: OLS slope per 10k steps with 95% CI, eval ans_cell and train reward
for T, rs in runs.items():
    for lab, p, col, dash in rs:
        ev, tr = load(p)
        for name, d, key in (("eval ans_cell", ev, "ans_cell"), ("train reward", tr, "reward"), ("eval trace_cell", ev, "trace_cell")):
            d = [x for x in d if key in x]
            if len(d) < 5: continue
            x = np.array([q["step"] for q in d], float); y = np.array([q[key] for q in d], float)
            A = np.vstack([x, np.ones_like(x)]).T; coef, res, *_ = np.linalg.lstsq(A, y, rcond=None)
            s2 = ((y - A @ coef) ** 2).sum() / (len(x) - 2); se = np.sqrt(s2 / ((x - x.mean()) ** 2).sum())
            print(f"{T:4s} {lab:32s} {name:16s} n={len(x):5d} steps {int(x.min())}-{int(x.max())}  mean={y.mean():.4f}  "
                  f"slope/10k={coef[0]*1e4:+.4f} ± {1.96*se*1e4:.4f}  last10%mean={y[-max(1,len(y)//10):].mean():.4f}")
