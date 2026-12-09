"""Are the intermediate tokens causal, and how does the model read them? (analysis only, no training)

1) Counterfactual interventions. Force x_0 and the model's (correct) rows z_1..z_{k-1}, overwrite row z_k with
   the encoding of a DIFFERENT state x'_k, then let the model generate z_{k+1}..z_{T-1} and the answer itself.
     follow : answer == rollout(x'_k)[T-k]   (the tokens drive the answer)
     orig   : answer == true x_T             (the tokens are ignored; recomputed from x_0)
   Interventions on x'_k: flip1 (one cell flipped), state (a random other instance's x_k), random (random bits,
   decoded through the cipher), and for 'scrambled' also plain (the true x_k written WITHOUT the cipher, so
   'follow' means the model read it through its learned cipher, 'orig' that it read the plain semantics). For flip1 we also score only the answer cells where follow/orig disagree.
   Also 'x0flip': flip one input cell but force ALL original trace rows; then the answer can follow either
   the input (orig of the flipped input) or the trace.

2) Attention lookup. For each generated cell of row k+1 (k>=1), the CA needs cells j-1, j, j+1 of x_k, where
   j is the true-state index of that cell. Those sit at token positions inv_perm_k[j-1..j+1] of row k for
   'scrambled' (j-1..j+1 for 'trace'). We report, per layer, the best head's mean attention mass on those
   three positions, versus the same head's mass on three random positions of row k (chance ~3/(row length)).

python -m ca_traces.intervene runs/sft/scrambled_T10 runs/sft/trace_T10 --out runs/intervene
"""
import argparse, json, os
import numpy as np
import torch
import torch.nn.functional as F

from .data import Task, VOCAB, rollout
from .model import GPT


def load(d, device):
    ck = torch.load(f"{d}/model.pt", map_location="cpu", weights_only=False)
    a = ck["args"]
    task = Task(W=a["W"], T=a["T"], rule=a["rule"], condition=a["condition"])
    m = GPT(VOCAB, task.L, d=a["d"], n_layer=a["n_layer"], n_head=a["n_head"]).to(device)
    m.load_state_dict(ck["model"]); m.eval()
    return m, task


def enc_row(task, x, k):
    """encode true state x (B, W) as intermediate row k (1..T-1)"""
    return x[:, task.perm[k - 1]] ^ task.mask[k - 1] if task.condition == "scrambled" else x


def dec_row(task, z, k):
    return (z ^ task.mask[k - 1])[:, task.inv_perm[k - 1]] if task.condition == "scrambled" else z


def row_pos(task, k):
    """token positions of the W cells of intermediate row z_k (k = 1..T-1)"""
    s = task.trace_start + (k - 1) * (task.W + 1) + 1
    return np.arange(s, s + task.W)


@torch.no_grad()
def run_from(model, task, toks, first_gen_pos, device):
    """Generate every is_gen position >= first_gen_pos; everything before is forced."""
    is_gen = task.is_gen.copy(); is_gen[:first_gen_pos] = False
    out = model.generate_fixed_layout(torch.from_numpy(toks).to(device), is_gen, first_gen_pos)
    return out.cpu().numpy()


def interventions(model, task, n, device, seed=0):
    rng = np.random.default_rng(seed)
    T, W = task.T, task.W
    b = task.sample(n, rng)
    toks, roll = b["tokens"], b["rollout"]          # tokens hold the true encoded trace
    ans_sl = slice(task.ans_pos + 1, task.L)
    res = {}
    for k in range(1, T):
        kinds = ("flip1", "state", "random") + (("plain",) if task.condition == "scrambled" else ())
        for kind in kinds:
            xk = roll[:, k].copy()
            if kind == "flip1":
                j = rng.integers(0, W, n); xk[np.arange(n), j] ^= 1
            elif kind == "state":
                xk = rollout(rng.integers(0, 2, (n, W)), T, task.table)[:, k]
            else:
                xk = dec_row(task, rng.integers(0, 2, (n, W)), k)
            zk = enc_row(task, xk, k)
            if kind == "plain":   # write the TRUE state unscrambled; the cipher reads it as dec_row(x_k)
                zk = roll[:, k].copy(); xk = dec_row(task, zk, k)
            t2 = toks.copy(); t2[:, row_pos(task, k)] = zk
            first = row_pos(task, k + 1)[0] if k < T - 1 else task.ans_pos + 1
            y = run_from(model, task, t2, first, device)[:, ans_sl]
            cf = rollout(xk, T - k, task.table)[:, -1]
            r = {"follow_exact": float((y == cf).all(1).mean()), "orig_exact": float((y == roll[:, -1]).all(1).mean()),
                 "follow_cell": float((y == cf).mean()), "orig_cell": float((y == roll[:, -1]).mean())}
            diff = cf != roll[:, -1]
            if diff.any():
                r["follow_on_disagreeing_cells"] = float((y == cf)[diff].mean())
            res[f"k{k}_{kind}"] = r
    # x0 flip with the ORIGINAL trace forced: does the answer follow the input or the trace?
    j = rng.integers(0, W, n); t2 = toks.copy(); t2[np.arange(n), 1 + j] ^= 1
    y = run_from(model, task, t2, task.ans_pos + 1, device)[:, ans_sl]
    x0f = t2[:, 1:1 + W]; cf_in = rollout(x0f, T, task.table)[:, -1]
    diff = cf_in != roll[:, -1]
    res["x0flip_trace_forced"] = {"follows_trace_exact": float((y == roll[:, -1]).all(1).mean()),
                                  "follows_input_exact": float((y == cf_in).all(1).mean()),
                                  "follows_input_on_disagreeing_cells": float((y == cf_in)[diff].mean()) if diff.any() else None}
    return res


@torch.no_grad()
def attention_maps(model, idx):
    """Return list over layers of attention probs (B, H, N, N), recomputed exactly like Block.forward."""
    B, N = idx.shape
    x = model.tok(idx) + model.pos(torch.arange(N))[None]
    maps = []
    causal = torch.ones(N, N, dtype=torch.bool).tril()
    for blk in model.blocks:
        h = blk.ln1(x)
        D = h.shape[-1]
        q, k, v = blk.qkv(h).view(B, N, 3, blk.n_head, D // blk.n_head).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-1, -2)) / (q.shape[-1] ** 0.5)
        att = att.masked_fill(~causal, float("-inf")).softmax(-1)
        maps.append(att)
        a = att @ v
        x = x + blk.proj(a.transpose(1, 2).reshape(B, N, D))
        x = x + blk.mlp(blk.ln2(x))
    return maps


def attention_lookup(model, task, n, seed=1):
    """Per layer and head, averaged over every generated cell of rows 2..T-1 (query = the position that predicts it):
    mass on the left/centre/right true neighbour (at their cipher positions in row k), on 3 random cells of row k,
    on all of row k, on row k-1, and on the input x_0; plus the attention entropy relative to uniform."""
    rng = np.random.default_rng(seed)
    b = task.sample(n, rng)
    maps = attention_maps(model, torch.from_numpy(b["tokens"]))
    T, W = task.T, task.W
    scr = task.condition == "scrambled"
    x0 = np.arange(1, 1 + W)
    out = []
    for L, att in enumerate(maps):                       # (B, H, N, N)
        H = att.shape[1]
        acc = {key: torch.zeros(H) for key in ("left", "centre", "right", "random3", "row_k", "row_k_minus_1", "x0", "rel_entropy")}
        cnt = 0
        for k in range(2, T - 1):                          # predict row k+1 from row k (k>=2 so row k-1 is a trace row)
            src, prev, dst = row_pos(task, k), row_pos(task, k - 1), row_pos(task, k + 1)
            for i in range(W):
                j = task.perm[k][i] if scr else i
                nb = [(j - 1) % W, j, (j + 1) % W]
                pos = [src[task.inv_perm[k - 1][c]] if scr else src[c] for c in nb]
                q = dst[i] - 1
                a = att[:, :, q, :q + 1]                    # (B, H, q+1)
                for key, p in zip(("left", "centre", "right"), pos):
                    acc[key] += a[:, :, p].mean(0)
                acc["random3"] += a[:, :, src[rng.choice(W, 3, replace=False)]].sum(-1).mean(0)
                acc["row_k"] += a[:, :, src].sum(-1).mean(0)
                acc["row_k_minus_1"] += a[:, :, prev].sum(-1).mean(0)
                acc["x0"] += a[:, :, x0].sum(-1).mean(0)
                ent = -(a.clamp_min(1e-12).log() * a).sum(-1).mean(0)
                acc["rel_entropy"] += ent / np.log(q + 1)
                cnt += 1
        out.append({"layer": L, **{key: [round(float(v / cnt), 3) for v in val] for key, val in acc.items()}})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--n_attn", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    allres = {}
    for d in a.runs:
        m, task = load(d, device)
        name = f"{task.condition}_T{task.T}"
        r = {"interventions": interventions(m, task, a.n, device)}
        if task.condition in ("trace", "scrambled"):
            r["attention"] = attention_lookup(m.cpu(), task, a.n_attn); m.to(device)
        allres[name] = r
        print(name, json.dumps(r)[:2000], flush=True)
    json.dump(allres, open(f"{a.out}/intervene.json", "w"), indent=1)


if __name__ == "__main__":
    main()
