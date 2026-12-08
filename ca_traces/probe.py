"""What do the intermediate tokens encode? Cipher-agnostic linear probes.

For every generated intermediate row z_k and every true state x_t, fit a logistic-regression probe
z_k (W bits) -> x_t (W bits) on held-out data. Permutation + XOR (the 'scrambled' cipher) is affine in
the bits, so a perfect scrambled trace probes at 1.0 just like a true trace. Baseline row: the probe
from the input x_0 itself (what is linearly available with no computation at all).

python -m ca_traces.probe runs/grpo_free_T10        # writes probe.json + probe.png in that dir
"""
import json, sys
import numpy as np
import torch

from .data import Task, VOCAB
from .model import GPT


def fit_probe(Xtr, Ytr, Xte, Yte, hidden=0, iters=400, lr=0.05):
    W_in, W_out = Xtr.shape[1], Ytr.shape[1]
    if hidden:
        net = torch.nn.Sequential(torch.nn.Linear(W_in, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, W_out))
    else:
        net = torch.nn.Linear(W_in, W_out)
    net = net.to(Xtr.device)
    opt = torch.optim.Adam(net.parameters(), lr=lr if not hidden else 3e-3)
    for _ in range(iters if not hidden else 4 * iters):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(Xtr), Ytr)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return float(((net(Xte) > 0).float() == Yte).float().mean())


def probe_model(model, task, device, n=8192, hidden=0, seed=777):
    """Returns dict with acc[k][t] (k = intermediate row 1..T-1, t = true state 1..T) and baseline[t]."""
    if task.n_trace == 0 or task.condition == "filler":
        return None
    model.eval()
    rng = np.random.default_rng(seed)
    zs, rolls = [], []
    for i in range(0, n, 512):
        b = task.sample(512, rng)
        toks = torch.from_numpy(b["tokens"]).to(device)
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pred = model.generate_fixed_layout(toks, task.is_gen, int(np.argmax(task.is_gen))).cpu().numpy()
        _, z, _ = task.split(pred)
        zs.append(z); rolls.append(b["rollout"])
    model.train()
    z = torch.tensor(np.concatenate(zs), dtype=torch.float32, device=device) * 2 - 1   # (N, T-1, W)
    roll = torch.tensor(np.concatenate(rolls), dtype=torch.float32, device=device)     # (N, T+1, W)
    ntr = int(0.75 * len(z))
    acc = np.zeros((task.T - 1, task.T))
    for k in range(task.T - 1):
        for t in range(1, task.T + 1):
            X, Y = z[:, k], roll[:, t]
            acc[k, t - 1] = fit_probe(X[:ntr], Y[:ntr], X[ntr:], Y[ntr:], hidden)
    x0 = roll[:, 0] * 2 - 1
    base = [fit_probe(x0[:ntr], roll[:ntr, t], x0[ntr:], roll[ntr:, t], hidden) for t in range(1, task.T + 1)]
    return {"acc": acc.tolist(), "baseline_from_x0": base,
            "diag_mean": float(np.mean([acc[k, k] for k in range(task.T - 1)]))}


def plot_probe(res, title, out):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    acc = np.array(res["acc"], dtype=float); base = np.array(res["baseline_from_x0"])
    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(np.vstack([base[None], acc]), vmin=0.5, vmax=1, cmap="viridis")
    ax.set_yticks(range(acc.shape[0] + 1), ["x_0 (input)"] + [f"z_{k+1}" for k in range(acc.shape[0])])
    ax.set_xticks(range(acc.shape[1]), [f"x_{t+1}" for t in range(acc.shape[1])], rotation=90)
    ax.set(xlabel="true CA state probed for", ylabel="probe input (model's intermediate row)", title=title)
    fig.colorbar(im, label="held-out linear-probe cell accuracy"); fig.tight_layout(); fig.savefig(out, dpi=150)


def main():
    d = sys.argv[1]
    hidden = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    ck = torch.load(f"{d}/model.pt", map_location="cpu")
    a = ck["args"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    task = Task(W=a["W"], T=a["T"], rule=a["rule"], condition=a["condition"])
    from .varlen import VarLen
    vl = VarLen(task, a["varlen_rows"]) if a.get("varlen_rows") else None
    m = GPT(VOCAB, vl.L if vl else task.L, d=a["d"], n_layer=a["n_layer"], n_head=a["n_head"]).to(device)
    m.load_state_dict(ck["model"])
    res = vl.probe(m, device, hidden=hidden) if vl else probe_model(m, task, device, hidden=hidden)
    if res is None:
        print("no intermediate tokens to probe"); return
    json.dump(res, open(f"{d}/probe{'_mlp' if hidden else ''}.json", "w"))
    plot_probe(res, f"{a['condition']} T={a['T']}", f"{d}/probe{'_mlp' if hidden else ''}.png")
    print(json.dumps({"diag_mean": res["diag_mean"], "baseline_from_x0": res["baseline_from_x0"]}))


if __name__ == "__main__":
    main()
