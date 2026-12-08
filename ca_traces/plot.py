"""Plots for the sweep.

python -m ca_traces.plot summary runs/            # headline: answer accuracy vs T, per condition
python -m ca_traces.plot curves  runs/            # learning curves
python -m ca_traces.plot spacetime runs/scrambled_T12 [runs/trace_T12 ...]   # model's own trace vs truth
python -m ca_traces.plot report  runs/            # run.sh layout: threshold / diffusion / sft / grpo
"""
import glob, json, sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .data import Task, VOCAB
from .model import GPT

COLORS = {"none": "#7f7f7f", "trace": "#1f77b4", "scrambled": "#d62728", "swapped": "#ff7f0e", "filler": "#2ca02c",
          "free": "#9467bd"}


def load_finals(root):
    return [json.load(open(f)) for f in glob.glob(f"{root}/*/final.json")]


def summary(root):
    fs = [f for f in load_finals(root) if f.get("corrupt_frac", 0) == 0]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for cond in COLORS:
        rs = sorted([f for f in fs if f["condition"] == cond], key=lambda f: f["T"])
        if not rs:
            continue
        T = [r["T"] for r in rs]
        axes[0].plot(T, [r["ans_exact"] for r in rs], "o-", c=COLORS[cond], label=cond)
        axes[1].plot(T, [r["ans_cell"] for r in rs], "o-", c=COLORS[cond], label=cond)
        if "trace_all_valid" in rs[0]:
            axes[2].plot(T, [r["trace_all_valid"] for r in rs], "o-", c=COLORS[cond], label=cond)
    axes[0].set(title="Final row exactly right", xlabel="CA steps T", ylabel="accuracy")
    axes[1].set(title="Final row, per-cell accuracy (chance = 0.5)", xlabel="CA steps T")
    axes[2].set(title="Model's own trace fully valid (decoded)", xlabel="CA steps T")
    for ax in axes:
        ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(f"{root}/summary.png", dpi=150)
    # corruption sweep (U-curve check), if present
    cs = [f for f in load_finals(root) if f["condition"] in ("trace", "scrambled")]
    if len({f.get("corrupt_frac", 0) for f in cs}) > 1:
        fig, ax = plt.subplots(figsize=(5, 4))
        for (cond, T) in sorted({(f["condition"], f["T"]) for f in cs}):
            rs = sorted([f for f in cs if f["condition"] == cond and f["T"] == T], key=lambda f: f["corrupt_frac"])
            if len(rs) > 1:
                ax.plot([r["corrupt_frac"] for r in rs], [r["ans_exact"] for r in rs], "o-", label=f"{cond} T={T}")
        ax.set(xlabel="fraction of swapped traces in training", ylabel="answer exact", title="Trace corruption sweep")
        ax.legend(); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(f"{root}/corruption.png", dpi=150)
    # table
    print(f"{'cond':10s} {'T':>3s} {'L':>2s} {'frac':>4s} {'exact':>6s} {'cell':>6s} {'trValid':>7s} {'ex|val':>6s} {'ex|inv':>6s}")
    for f in sorted(load_finals(root), key=lambda f: (f["condition"], f["T"], f.get("corrupt_frac", 0), f["n_layer"])):
        g = lambda k: f"{f[k]:.3f}" if k in f else "  -  "
        print(f"{f['condition']:10s} {f['T']:3d} {f['n_layer']:2d} {f.get('corrupt_frac',0):4.2f} {g('ans_exact'):>6s} {g('ans_cell'):>6s} "
              f"{g('trace_all_valid'):>7s} {g('ans_exact|trace_valid'):>6s} {g('ans_exact|trace_invalid'):>6s}")


def curves(root):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for d in sorted(glob.glob(f"{root}/*/log.jsonl")):
        args = json.load(open(d.replace("log.jsonl", "args.json")))
        recs = [json.loads(l) for l in open(d) if '"ans_exact"' in l]
        if recs:
            ax.plot([r["step"] for r in recs], [r["ans_cell"] for r in recs],
                    c=COLORS[args["condition"]], alpha=.4 + .6 * args["T"] / 16, label=d.split("/")[-2])
    ax.set(xlabel="step", ylabel="answer per-cell acc", title="Learning curves")
    ax.legend(fontsize=6, ncol=2); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(f"{root}/curves.png", dpi=150)


def spacetime(run_dirs, seed=7):
    """For each run: truth | the model's raw intermediate tokens | those tokens decoded to CA states | errors."""
    fig, axes = plt.subplots(len(run_dirs), 4, figsize=(13, 2.6 * len(run_dirs)), squeeze=False)
    for row, d in enumerate(run_dirs):
        ck = torch.load(f"{d}/model.pt", map_location="cpu")
        a = ck["args"]
        task = Task(W=a["W"], T=a["T"], rule=a["rule"], condition=a["condition"])
        m = GPT(VOCAB, task.L, d=a["d"], n_layer=a["n_layer"], n_head=a["n_head"]); m.load_state_dict(ck["model"])
        m.eval()
        b = task.sample(1, np.random.default_rng(seed))
        pred = m.generate_fixed_layout(torch.from_numpy(b["tokens"]), task.is_gen, int(np.argmax(task.is_gen))).numpy()
        x0, z, y = task.split(pred)
        truth = b["rollout"][0]
        raw = np.concatenate([x0[:, None], z, y[:, None]], 1)[0] if z is not None else np.stack([x0[0], y[0]])
        if z is not None and a["condition"] != "filler":
            dec = np.concatenate([x0[:, None], task.decode_trace(z), y[:, None]], 1)[0]
        else:
            dec = np.full_like(truth, -1); dec[0] = x0[0]; dec[-1] = y[0]
        err = np.where(dec < 0, np.nan, (dec != truth).astype(float))
        raw = np.where(raw > 1, 0.5, raw)  # filler shown grey
        for ax, img, title in zip(axes[row], [truth, raw, np.where(dec < 0, .5, dec), err],
                                  ["ground truth", "model's intermediate tokens (raw)", "decoded to CA states", "errors"]):
            ax.imshow(img, cmap="Reds" if title == "errors" else "binary", vmin=0, vmax=1, interpolation="nearest")
            ax.set_title(f"{a['condition']} T={a['T']}: {title}" if title == "ground truth" else title, fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    out = f"{run_dirs[0]}/../spacetime.png"
    fig.savefig(out, dpi=150); print("wrote", out)


def _j(path):
    try:
        return json.load(open(path))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def report(root):
    import os
    # 1) threshold: answer-only transformer vs same-size diffusion
    th = sorted(filter(None, (_j(f) for f in glob.glob(f"{root}/threshold/*/final.json"))), key=lambda f: f["T"])
    df = sorted(filter(None, (_j(f) for f in glob.glob(f"{root}/diffusion/*/final.json"))), key=lambda f: f["T"])
    tstar = open(f"{root}/T_star.txt").read().strip() if os.path.exists(f"{root}/T_star.txt") else None
    if th or df:
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        if th:
            ax.plot([f["T"] for f in th], [f["ans_cell"] for f in th], "o-", c="k", label="transformer, answer only")
        if df:
            W = df[0]["W"]
            ax.plot([f["T"] for f in df], [f["ans_cell_s1"] for f in df], "s-", c="#9467bd", label="diffusion, 1 pass")
            ax.plot([f["T"] for f in df], [f[f"ans_cell_s{W}"] for f in df], "s--", c="#9467bd", alpha=.6,
                    label=f"diffusion, {W} unmasking steps")
        ax.axhline(.5, c="r", lw=.8, ls=":", label="chance")
        if tstar:
            ax.axvline(int(tstar), c="g", lw=.8, ls="--", label=f"T* = {tstar}")
        ax.set(xlabel="CA steps T", ylabel="answer per-cell accuracy", title="No intermediate tokens: where does it fail?")
        ax.grid(alpha=.3); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(f"{root}/threshold.png", dpi=150)
    for sub in ("grpo", "grpo_varlen"):
        _report_grpo(root, sub)


def _report_grpo(root, sub):
    # 2) SFT vs GRPO table + bars
    rows = []
    for g in sorted(glob.glob(f"{root}/{sub}/*/final.json")):
        name = g.split("/")[-2]
        gr = _j(g); sft = _j(f"{gr['init']}/final.json") if gr.get("init") and "sft" in gr["init"] else None
        sp = _j(f"{gr['init']}/probe.json") if gr.get("init") else None
        rows.append((name, gr, sft, sp))
    if rows:
        print(f"\n== {sub} ==")
        print(f"{'run':18s} {'SFT cell':>8s} {'GRPO cell':>9s} {'SFT exact':>9s} {'GRPO exact':>10s} "
              f"{'SFT valid':>9s} {'GRPO valid':>10s} {'SFT probe':>9s} {'GRPO probe':>10s} {'steps':>5s}")
        f = lambda d, k: f"{d[k]:.3f}" if d and k in d and d[k] == d[k] else "  -  "
        for name, gr, sft, sp in rows:
            print(f"{name:18s} {f(sft,'ans_cell'):>8s} {f(gr,'ans_cell'):>9s} {f(sft,'ans_exact'):>9s} {f(gr,'ans_exact'):>10s} "
                  f"{f(sft,'trace_all_valid'):>9s} {f(gr,'trace_all_valid'):>10s} {f(sp,'diag_mean'):>9s} "
                  f"{f(gr,'probe_diag_mean'):>10s} {gr.get('steps_run', 0):5d}"
                  + (f"  rows SFT {f(sft,'rows_mean')} -> GRPO {f(gr,'rows_mean')}" if "rows_mean" in gr else ""))
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        x = np.arange(len(rows)); w = .38
        for ax, (k_sft, k_gr, title, src_sft) in zip(axes, [
                ("ans_cell", "ans_cell", "answer per-cell accuracy", "final"),
                ("trace_all_valid", "trace_all_valid", "own trace fully valid (decoded)", "final"),
                ("diag_mean", "probe_diag_mean", "linear probe z_t -> x_t (cipher-agnostic)", "probe")]):
            sv = [(r[2] if src_sft == "final" else r[3]) or {} for r in rows]
            ax.bar(x - w / 2, [s.get(k_sft, np.nan) for s in sv], w, label="after SFT", color="#bbbbbb")
            ax.bar(x + w / 2, [r[1].get(k_gr, np.nan) for r in rows], w, label="after GRPO",
                   color=[COLORS.get(r[1]["condition"], "k") for r in rows])
            ax.set_xticks(x, [r[0] for r in rows], rotation=30, fontsize=8); ax.set_title(title); ax.grid(alpha=.3, axis="y")
            ax.set_ylim(0, 1.02)
        axes[0].axhline(.5, c="r", lw=.8, ls=":"); axes[0].legend(fontsize=8)
        fig.tight_layout(); fig.savefig(f"{root}/sft_vs_{sub}.png", dpi=150)
    # 3) GRPO curves
    logs = sorted(glob.glob(f"{root}/{sub}/*/log.jsonl"))
    if logs:
        fig, axes = plt.subplots(1, 5, figsize=(22, 4))
        for lp in logs:
            name = lp.split("/")[-2]; cond = _j(lp.replace("log.jsonl", "args.json"))["condition"]
            recs = [json.loads(l) for l in open(lp)]
            ev = [r for r in recs if "ans_cell" in r]; tr = [r for r in recs if "reward" in r]
            c = COLORS.get(cond, "k"); ls = "--" if "fmt" in name else "-"
            axes[0].plot([r["step"] for r in tr], [r["reward"] for r in tr], ls, c=c, label=name, alpha=.8)
            axes[1].plot([r["step"] for r in ev], [r["ans_cell"] for r in ev], ls, c=c, label=name)
            if ev and "trace_all_valid" in ev[0]:
                axes[2].plot([r["step"] for r in ev], [r["trace_all_valid"] for r in ev], ls, c=c, label=name)
            ek = "entropy_trace" if tr and "entropy_trace" in tr[0] else "entropy_choices"
            if tr and ek in tr[0]:
                axes[3].plot([r["step"] for r in tr], [r[ek] for r in tr], ls, c=c, label=name)
            if tr and "rows_mean" in tr[0]:
                axes[4].plot([r["step"] for r in tr], [r["rows_mean"] for r in tr], ls, c=c, label=name)
        for ax, t in zip(axes, ["train reward (sampled)", "greedy answer per-cell acc", "own trace fully valid",
                                "entropy of generated choices (nats)", "rows written (sampled; varlen only)"]):
            ax.set(title=t, xlabel="GRPO step"); ax.grid(alpha=.3)
        axes[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(f"{root}/{sub}_curves.png", dpi=150)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "summary": summary(sys.argv[2])
    elif cmd == "curves": curves(sys.argv[2])
    elif cmd == "spacetime": spacetime(sys.argv[2:])
    elif cmd == "report": report(sys.argv[2])
