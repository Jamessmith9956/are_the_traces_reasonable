"""Masked discrete diffusion baseline (MDLM / MaskGIT style), same backbone size as the transformer.

A bidirectional transformer sees   BOS x_0[W] ANS y[W]   with some answer cells replaced by MASK,
and predicts the masked cells. Training masks each answer cell with probability r ~ U(0,1].
Sampling starts from an all-MASK answer and unmasks the most confident cells over S steps.

S = 1 is a single parallel pass: the fair "no intermediate computation" comparison. Larger S gives the
denoiser some serial computation, but only through the answer cells themselves (no scratch space).

python -m ca_traces.diffusion --T 8 --out runs/diff_T8
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F

from .data import Task, VOCAB, MASK
from .model import GPT


def masked_batch(task, B, rng, device):
    b = task.sample(B, rng)
    toks = torch.from_numpy(b["tokens"]).to(device)
    ans = torch.from_numpy(task.is_ans_cell).to(device)
    r = torch.rand(B, 1, device=device).clamp_min(1.0 / task.W)
    m = (torch.rand(B, task.L, device=device) < r) & ans[None]
    m[:, task.ans_pos + 1] |= ~m.any(1)  # at least one masked cell
    inp = toks.masked_fill(m, MASK)
    return inp, toks, m


@torch.no_grad()
def sample(model, toks, task, steps):
    """Confidence-ordered unmasking of the answer row in `steps` passes."""
    W = task.W
    a0 = task.ans_pos + 1
    x = toks.clone()
    x[:, a0:] = MASK
    done = torch.zeros(x.shape[0], W, dtype=torch.bool, device=x.device)
    for s in range(steps):
        n_target = math.ceil(W * (s + 1) / steps)  # cells unmasked after this step
        logits, _ = model(x)
        p = torch.softmax(logits[:, a0:, :2].float(), -1)
        conf, pred = p.max(-1)
        conf = conf.masked_fill(done, -1.0)
        k = n_target - int(done[0].sum())
        idx = conf.topk(k, dim=1).indices
        sel = torch.zeros_like(done).scatter_(1, idx, True)
        x[:, a0:] = torch.where(sel, pred, x[:, a0:])
        done |= sel
    return x[:, a0:]


def evaluate(model, task, n, device, steps_list, seed=999, bs=512):
    model.eval()
    rng = np.random.default_rng(seed)
    out = {}
    for steps in steps_list:
        ex, cell = [], []
        for i in range(0, n, bs):
            b = task.sample(min(bs, n - i), rng)
            toks = torch.from_numpy(b["tokens"]).to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                y = sample(model, toks, task, steps).cpu().numpy()
            tgt = b["rollout"][:, -1]
            ex.append((y == tgt).all(1)); cell.append((y == tgt).mean(1))
        out[f"ans_exact_s{steps}"] = float(np.concatenate(ex).mean())
        out[f"ans_cell_s{steps}"] = float(np.concatenate(cell).mean())
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=8)
    ap.add_argument("--W", type=int, default=32)
    ap.add_argument("--rule", type=int, default=30)
    ap.add_argument("--n_layer", type=int, default=4)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--n_head", type=int, default=8)
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--n_eval", type=int, default=1024)
    ap.add_argument("--n_final_eval", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(f"{a.out}/args.json", "w"), indent=1)
    torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    task = Task(W=a.W, T=a.T, rule=a.rule, condition="none")
    model = GPT(VOCAB, task.L, d=a.d, n_layer=a.n_layer, n_head=a.n_head, causal=False).to(device)
    nparam = sum(p.numel() for p in model.parameters())
    print(f"diffusion seq_len={task.L} params={nparam/1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1, s / a.steps))))
    rng = np.random.default_rng(a.seed)
    steps_list = sorted({1, 2, 4, a.W})
    log = open(f"{a.out}/log.jsonl", "a")
    t0 = time.time()
    for step in range(a.steps + 1):
        if step % a.eval_every == 0 or step == a.steps:
            rec = {"step": step, "time": time.time() - t0, **evaluate(model, task, a.n_eval, device, steps_list)}
            print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
        if step == a.steps:
            break
        inp, tgt, m = masked_batch(task, a.bs, rng, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, _ = model(inp)
        loss = F.cross_entropy(logits[m].float()[:, :2], tgt[m])
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 200 == 0:
            log.write(json.dumps({"step": step, "loss": loss.item()}) + "\n"); log.flush()
    torch.save({"model": model.state_dict(), "args": vars(a)}, f"{a.out}/model.pt")
    final = evaluate(model, task, a.n_final_eval, device, steps_list, seed=4242)
    final.update(model="diffusion", T=a.T, W=a.W, n_layer=a.n_layer, params=nparam,
                 train_minutes=(time.time() - t0) / 60)
    json.dump(final, open(f"{a.out}/final.json", "w"), indent=1)
    print("FINAL", json.dumps(final), flush=True)


if __name__ == "__main__":
    main()
