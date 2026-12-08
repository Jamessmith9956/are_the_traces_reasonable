"""Train one (condition, T) cell of the sweep.

python -m ca_traces.train --condition scrambled --T 8 --out runs/scrambled_T8
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F

from .data import Task, VOCAB, CONDITIONS, ca_step
from .model import GPT
from .varlen import VarLen


def evaluate(model, task, n, device, seed=999, bs=512, corrupt_frac=0.0):
    """Free-running greedy decoding: the model consumes its OWN intermediate tokens."""
    model.eval()
    rng = np.random.default_rng(seed)
    is_gen = task.is_gen
    start = int(np.argmax(is_gen))
    res = {k: [] for k in ("ans_exact", "ans_cell", "trace_cell", "trace_rows_valid", "trace_all_valid")}
    for i in range(0, n, bs):
        b = task.sample(min(bs, n - i), rng, corrupt_frac=corrupt_frac)
        toks = torch.from_numpy(b["tokens"]).to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pred = model.generate_fixed_layout(toks, is_gen, start).cpu().numpy()
        x0, z, y = task.split(pred)
        roll = b["rollout"]
        res["ans_exact"].append((y == roll[:, -1]).all(1))
        res["ans_cell"].append((y == roll[:, -1]).mean(1))
        if z is not None and task.condition != "filler":
            dz = task.decode_trace(z)  # model's intermediate rows mapped back to CA states
            res["trace_cell"].append((dz == roll[:, 1:-1]).mean((1, 2)))
            # step validity of the model's own trace: is each row a correct CA update of the previous one?
            prev = np.concatenate([x0[:, None], dz[:, :-1]], 1)
            valid = (ca_step(prev, task.table) == dz).all(2)
            # and is the answer a valid update of the last trace row?
            last_ok = (ca_step(dz[:, -1], task.table) == y).all(1)
            res["trace_rows_valid"].append(valid.mean(1))
            res["trace_all_valid"].append(valid.all(1) & last_ok)
    model.train()
    out = {}
    for k, v in res.items():
        if v:
            a = np.concatenate(v).astype(np.float64)
            out[k] = float(a.mean())
            out["_" + k] = a
    if "_trace_all_valid" in out:  # the paper's question: is answer correctness tied to trace validity?
        tv, ae = out["_trace_all_valid"].astype(bool), out["_ans_exact"].astype(bool)
        out["ans_exact|trace_valid"] = float(ae[tv].mean()) if tv.any() else float("nan")
        out["ans_exact|trace_invalid"] = float(ae[~tv].mean()) if (~tv).any() else float("nan")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", choices=CONDITIONS, default="trace")
    ap.add_argument("--T", type=int, default=8)
    ap.add_argument("--W", type=int, default=32)
    ap.add_argument("--rule", type=int, default=30)
    ap.add_argument("--corrupt_frac", type=float, default=0.0)
    ap.add_argument("--varlen_rows", type=int, default=0,
                    help="R>0: the model chooses SEP/ANS itself (up to R rows); delimiters are supervised in SFT")
    ap.add_argument("--random_targets", action="store_true", help="format pre-training for 'free': random trace+answer")
    ap.add_argument("--n_layer", type=int, default=4)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--n_head", type=int, default=8)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--n_eval", type=int, default=512)
    ap.add_argument("--n_final_eval", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(f"{a.out}/args.json", "w"), indent=1)
    torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    task = Task(W=a.W, T=a.T, rule=a.rule, condition=a.condition, corrupt_frac=a.corrupt_frac,
                random_targets=a.random_targets)
    vl = VarLen(task, a.varlen_rows) if a.varlen_rows else None
    model = GPT(VOCAB, vl.L if vl else task.L, d=a.d, n_layer=a.n_layer, n_head=a.n_head).to(device)
    nparam = sum(p.numel() for p in model.parameters())
    print(f"seq_len={task.L} params={nparam/1e6:.2f}M device={device}", flush=True)
    fmodel = torch.compile(model) if a.compile else model
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1, s / a.steps))))
    rng = np.random.default_rng(a.seed)
    if vl:
        m = vl.pad_fixed(task.sample(1, np.random.default_rng(0))["tokens"])[1]
        lm = torch.from_numpy(m[1:]).to(device)
        ans_m = torch.from_numpy(np.pad(task.is_ans_cell, (0, vl.L - task.L))[1:]).to(device)
        run_eval = lambda n, seed=999: vl.evaluate(model, n, device, seed=seed)
    else:
        lm = torch.from_numpy(task.loss_mask[1:]).to(device)  # mask over targets
        ans_m = torch.from_numpy(task.is_ans_cell[1:]).to(device)
        run_eval = lambda n, seed=999: evaluate(model, task, n, device, seed=seed)
    log = open(f"{a.out}/log.jsonl", "a")
    t0 = time.time()
    for step in range(a.steps + 1):
        if step % a.eval_every == 0 or step == a.steps:
            ev = run_eval(a.n_eval)
            rec = {"step": step, "time": time.time() - t0, **{k: v for k, v in ev.items() if not k.startswith("_")}}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
        if step == a.steps:
            break
        toks = task.sample(a.bs, rng)["tokens"]
        if vl:
            toks = vl.pad_fixed(toks)[0]
        toks = torch.from_numpy(toks).to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, _ = fmodel(toks[:, :-1])
        loss_tok = F.cross_entropy(logits.float().reshape(-1, VOCAB), toks[:, 1:].reshape(-1), reduction="none")
        loss_tok = loss_tok.view(a.bs, -1)
        loss = (loss_tok * lm).sum() / (lm.sum() * a.bs)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 200 == 0:
            ans_loss = ((loss_tok * ans_m).sum() / (ans_m.sum() * a.bs)).item()
            rec = {"step": step, "loss": loss.item(), "ans_loss_tf": ans_loss, "lr": sched.get_last_lr()[0]}
            log.write(json.dumps(rec) + "\n"); log.flush()

    torch.save({"model": model.state_dict(), "args": vars(a)}, f"{a.out}/model.pt")
    ev = run_eval(a.n_final_eval, seed=4242)
    np.savez(f"{a.out}/final_samples.npz", **{k[1:]: v for k, v in ev.items() if k.startswith("_")})
    final = {k: v for k, v in ev.items() if not k.startswith("_")}
    final.update(condition=a.condition, T=a.T, W=a.W, n_layer=a.n_layer, corrupt_frac=a.corrupt_frac,
                 varlen_rows=a.varlen_rows,
                 params=nparam, train_minutes=(time.time() - t0) / 60)
    json.dump(final, open(f"{a.out}/final.json", "w"), indent=1)
    print("FINAL", json.dumps(final), flush=True)


if __name__ == "__main__":
    main()
