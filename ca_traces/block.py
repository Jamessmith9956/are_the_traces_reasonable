"""Ablation: row-by-row (block) generation. One forward pass per row instead of one per cell.

Next-row prediction: block k of the input holds row k (x_0, z_1, ..., z_{T-1}); every position in block k
predicts the same cell of row k+1. Attention is block-causal (full within a block and to earlier blocks), so
training is one teacher-forced pass and generation needs exactly one pass per row. With condition 'none'
this is a single pass x_0 -> x_T (the same compute shape as 1-step diffusion).

python -m ca_traces.block --condition scrambled --T 10 --out runs/block/scrambled_T10
python -m ca_traces.block --summary runs/block
"""
import argparse, glob, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

from .data import Task, VOCAB, ca_step
from .model import GPT


def rows_of(task, toks):  # (B, n_rows, W): x_0, intermediate rows, answer
    x0, z, y = task.split(toks)
    return np.concatenate([x0[:, None]] + ([z] if z is not None else []) + [y[:, None]], 1)


@torch.no_grad()
def generate(model, x0, n_steps, mask):
    """x0: (B, W). Appends one predicted row per forward pass; returns (B, n_steps + 1, W)."""
    rows = x0[:, None]
    for _ in range(n_steps):
        n = rows.shape[1] * rows.shape[2]
        logits, _ = model(rows.flatten(1), attn_mask=mask[:n, :n])
        rows = torch.cat([rows, logits[:, -x0.shape[1]:, :2].argmax(-1)[:, None]], 1)
    return rows


def evaluate(model, task, n, device, mask, seed=999):
    model.eval()
    b = task.sample(n, np.random.default_rng(seed))
    x0 = torch.from_numpy(b["tokens"][:, 1:1 + task.W]).to(device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        rows = generate(model, x0, task.n_trace + 1, mask).cpu().numpy()
    model.train()
    y, roll = rows[:, -1], b["rollout"]
    out = {"ans_exact": float((y == roll[:, -1]).all(1).mean()), "ans_cell": float((y == roll[:, -1]).mean())}
    if task.n_trace:
        z = task.decode_trace(rows[:, 1:-1])
        prev = np.concatenate([rows[:, :1], z], 1)
        ok = (ca_step(prev, task.table) == np.concatenate([z, y[:, None]], 1)).all((1, 2))
        out["trace_all_valid"] = float(ok.mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", choices=["none", "trace", "scrambled", "swapped"], default="trace")
    ap.add_argument("--T", type=int, default=8)
    ap.add_argument("--W", type=int, default=32)
    ap.add_argument("--n_layer", type=int, default=4)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--n_head", type=int, default=8)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--out")
    ap.add_argument("--summary")
    a = ap.parse_args()
    if a.summary:
        for f in sorted(glob.glob(f"{a.summary}/*/final.json")):
            print(json.dumps(json.load(open(f))))
        return
    os.makedirs(a.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    task = Task(W=a.W, T=a.T, condition=a.condition)
    n_in = task.n_trace + 1                                   # input blocks: x_0 and the intermediate rows
    blk = torch.arange(n_in * a.W, device=device) // a.W
    mask = blk[None, :] <= blk[:, None]                       # block-causal
    model = GPT(VOCAB, n_in * a.W, d=a.d, n_layer=a.n_layer, n_head=a.n_head, causal=False).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * s / a.steps)))
    rng, log, t0 = np.random.default_rng(0), open(f"{a.out}/log.jsonl", "a"), time.time()
    for step in range(a.steps + 1):
        if step % a.eval_every == 0 or step == a.steps:
            rec = {"step": step, **evaluate(model, task, 512, device, mask)}
            print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
        if step == a.steps:
            break
        rows = torch.from_numpy(rows_of(task, task.sample(a.bs, rng)["tokens"])).to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, _ = model(rows[:, :-1].flatten(1), attn_mask=mask)
        loss = F.cross_entropy(logits.float()[..., :2].reshape(-1, 2), rows[:, 1:].flatten())
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
    torch.save({"model": model.state_dict(), "args": vars(a)}, f"{a.out}/model.pt")
    final = {"model": "block", "condition": a.condition, "T": a.T,
             **evaluate(model, task, 4096, device, mask, seed=4242), "minutes": (time.time() - t0) / 60}
    json.dump(final, open(f"{a.out}/final.json", "w"), indent=1)
    print("FINAL", json.dumps(final), flush=True)


if __name__ == "__main__":
    main()
