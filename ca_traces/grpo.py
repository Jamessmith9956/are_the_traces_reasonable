"""GRPO with the answer as the ONLY reward signal.

Every generated token (intermediate rows and answer) is updated by the policy gradient, but no
intermediate token ever has a target: it is reinforced only insofar as its rollout's answer scored well.

From an SFT checkpoint:   python -m ca_traces.grpo --init runs/sft_scrambled_T10 --out runs/grpo_scrambled_T10
Zero start (free tokens): python -m ca_traces.grpo --condition free --T 10 --out runs/grpo_free_T10
  (optionally --init a checkpoint from `train --condition free --random_targets` = format pre-training)
"""
import argparse, copy, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F

from .data import Task, VOCAB, CONDITIONS
from .model import GPT
from .train import evaluate
from .probe import probe_model, plot_probe
from .varlen import VarLen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default=None, help="run dir with model.pt (SFT or format pre-training)")
    ap.add_argument("--condition", choices=CONDITIONS, default=None, help="needed only without --init")
    ap.add_argument("--T", type=int, default=None)
    ap.add_argument("--W", type=int, default=32)
    ap.add_argument("--rule", type=int, default=30)
    ap.add_argument("--n_layer", type=int, default=4)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--n_head", type=int, default=8)
    ap.add_argument("--steps", type=int, default=5000, help="max GRPO steps")
    ap.add_argument("--prompts", type=int, default=64, help="distinct inputs per step")
    ap.add_argument("--group", type=int, default=8, help="samples per input (GRPO group)")
    ap.add_argument("--lr", type=float, default=None, help="default 2e-5 from a checkpoint, 3e-4 from scratch")
    ap.add_argument("--micro_bs", type=int, default=128, help="sequences per backward pass (memory only)")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--reward", choices=["cell", "exact"], default="cell",
                    help="cell = fraction of answer cells right (dense); exact = whole row right (sparse)")
    ap.add_argument("--adv", choices=["seq", "cell"], default="seq",
                    help="seq = one group-normalised advantage per rollout; cell = answer cell j gets its own "
                         "group-normalised advantage from whether cell j was right (intermediate tokens keep the "
                         "sequence advantage). The reward is still only answer correctness.")
    ap.add_argument("--kl", type=float, default=0.0, help="KL penalty to the initial policy (0 = off)")
    ap.add_argument("--varlen_rows", type=int, default=0,
                    help="R>0: model chooses its own number of rows (SEP/ANS), up to R. Inherited from --init")
    ap.add_argument("--min_rows", type=int, default=0,
                    help="varlen staged harness removal: ANS is blocked before this many rows; annealed linearly to 0")
    ap.add_argument("--anneal_steps", type=int, default=None, help="varlen: steps to anneal min_rows to 0 (default steps/2)")
    ap.add_argument("--length_penalty", type=float, default=0.0, help="varlen: reward -= this * rows / R (default off)")
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--n_eval", type=int, default=1024)
    ap.add_argument("--patience", type=int, default=10, help="evals without improvement before stopping")
    ap.add_argument("--min_delta", type=float, default=0.002)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    if a.init:
        ck = torch.load(f"{a.init}/model.pt", map_location="cpu")
        for k in ("condition", "T", "W", "rule", "n_layer", "d", "n_head"):
            setattr(a, k, ck["args"][k])
        a.varlen_rows = ck["args"].get("varlen_rows", 0)
    assert a.condition and a.T, "give --init, or --condition and --T"
    assert a.adv == "seq" or (a.reward == "cell" and not a.varlen_rows), "--adv cell needs --reward cell, fixed layout"
    lr = a.lr if a.lr is not None else (2e-5 if a.init else 3e-4)
    os.makedirs(a.out, exist_ok=True)
    json.dump({**vars(a), "lr": lr}, open(f"{a.out}/args.json", "w"), indent=1)

    task = Task(W=a.W, T=a.T, rule=a.rule, condition=a.condition)  # corrupt_frac 0: rewards use the truth
    vl = VarLen(task, a.varlen_rows) if a.varlen_rows else None
    anneal = a.anneal_steps or a.steps // 2
    model = GPT(VOCAB, vl.L if vl else task.L, d=a.d, n_layer=a.n_layer, n_head=a.n_head).to(device)
    if a.init:
        model.load_state_dict(ck["model"])
    ref = copy.deepcopy(model).eval() if a.kl > 0 else None
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=0.0)
    is_gen = torch.from_numpy(task.is_gen).to(device)
    gen_m = is_gen[1:].float()                       # targets at positions 1..L-1
    trace_m = torch.from_numpy(task.is_trace_cell[1:]).to(device) & is_gen[1:]
    ans_m = torch.from_numpy(task.is_ans_cell[1:]).to(device)
    start = int(np.argmax(task.is_gen))
    rng = np.random.default_rng(a.seed)
    log = open(f"{a.out}/log.jsonl", "a")
    best, bad, t0 = -1.0, 0, time.time()
    ac = lambda: torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")

    for step in range(a.steps + 1):
        if step % a.eval_every == 0 or step == a.steps:
            ev = vl.evaluate(model, a.n_eval, device) if vl else evaluate(model, task, a.n_eval, device)
            ev = {k: v for k, v in ev.items() if not k.startswith("_")}
            rec = {"step": step, "time": time.time() - t0, **ev}
            print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
            if ev["ans_cell"] > best + a.min_delta:
                best, bad = ev["ans_cell"], 0
                torch.save({"model": model.state_dict(), "args": {**vars(a), "lr": lr}}, f"{a.out}/model.pt")
            else:
                bad += 1
            annealing = vl is not None and a.min_rows > 0 and step < anneal
            if (bad >= a.patience and not annealing) or step == a.steps:
                print(f"stopping at step {step} (plateau={bad >= a.patience})", flush=True)
                break

        # ---- rollouts: G samples per input, model consumes its own sampled intermediate tokens ----
        b = task.sample(a.prompts, rng)
        toks = torch.from_numpy(np.repeat(b["tokens"], a.group, 0)).to(device)
        target = torch.from_numpy(np.repeat(b["rollout"][:, -1], a.group, 0)).to(device)
        model.eval()
        with torch.no_grad(), ac():
            if vl:
                floor = int(round(a.min_rows * max(0.0, 1 - step / anneal)))
                seq, allowed = vl.generate(model, toks[:, :1 + a.W], temperature=a.temperature, min_rows=floor)
            else:
                seq = model.generate_fixed_layout(toks, task.is_gen, start, temperature=a.temperature)
        model.train()
        if vl:
            _, nrows, ans = vl.parse(seq.cpu().numpy())
            right = (torch.from_numpy(ans).to(device) == target).float()
        else:
            right = (seq[:, task.ans_pos + 1:] == target).float()
        r = right.mean(1) if a.reward == "cell" else right.all(1).float()
        if vl and a.length_penalty:
            r = r - a.length_penalty * torch.from_numpy(nrows).to(device).float() / vl.R
        rg = r.view(a.prompts, a.group)
        adv = ((rg - rg.mean(1, keepdim=True)) / (rg.std(1, keepdim=True) + 1e-4)).view(-1)
        if a.adv == "cell":  # per-answer-cell advantages, normalised within each group, cell by cell
            cg = right.view(a.prompts, a.group, -1)
            adv_cell = ((cg - cg.mean(1, keepdim=True)) / (cg.std(1, keepdim=True) + 1e-4)).view(-1, cg.shape[-1])

        # ---- policy gradient on every generated token (token-level normalisation), micro-batched ----
        n_tok = ((allowed[:, 1:].sum(-1) > 1).sum() if vl else gen_m.sum() * seq.shape[0]).clamp_min(1)
        opt.zero_grad(set_to_none=True)
        ent_sum = {"choices": 0.0, "answer": 0.0, "trace": 0.0}
        for i in range(0, seq.shape[0], a.micro_bs):
            s_, a_ = seq[i:i + a.micro_bs], adv[i:i + a.micro_bs]
            with ac():
                logits, _ = model(s_[:, :-1])
            if vl:
                al_ = allowed[i:i + a.micro_bs]
                logp, choice, logp_all, _ = VarLen.choice_logp(logits, s_, al_)
                gm = choice.float()
            else:
                logp_all = F.log_softmax(logits.float()[..., :2], -1)
                tgt = s_[:, 1:].clamp(max=1)
                logp = logp_all.gather(-1, tgt[..., None])[..., 0]
                gm = gen_m.expand_as(logp)
            at = a_[:, None].expand_as(logp)
            if a.adv == "cell":
                at = at.clone(); at[:, ans_m] = adv_cell[i:i + a.micro_bs]
            loss = -(at * logp * gm).sum() / n_tok
            if ref is not None:
                with torch.no_grad(), ac():
                    rl, _ = ref(s_[:, :-1])
                rlogp = VarLen.choice_logp(rl, s_, al_)[0] if vl else \
                    F.log_softmax(rl.float()[..., :2], -1).gather(-1, tgt[..., None])[..., 0]
                kl = torch.exp(rlogp - logp) - (rlogp - logp) - 1  # k3 estimator
                loss = loss + a.kl * (kl * gm).sum() / n_tok
            loss.backward()
            with torch.no_grad():
                ent = -(logp_all.exp() * logp_all.clamp_min(-1e4)).sum(-1)
                ent_sum["choices"] += (ent * gm).sum().item()
                if not vl:
                    ent_sum["answer"] += (ent * ans_m).sum().item()
                    ent_sum["trace"] += (ent * trace_m).sum().item()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 10 == 0:
            B = seq.shape[0]
            rec = {"step": step, "reward": r.mean().item(), "reward_exact": right.all(1).float().mean().item(),
                   "frac_zero_adv_groups": (rg.std(1) < 1e-6).float().mean().item(), "grad_norm": gn.item()}
            if vl:
                rec.update(rows_mean=float(nrows.mean()), min_rows=floor,
                           entropy_choices=ent_sum["choices"] / n_tok.item())
            else:
                rec["entropy_answer"] = ent_sum["answer"] / (task.W * B)
                if trace_m.any():
                    rec["entropy_trace"] = ent_sum["trace"] / (trace_m.sum().item() * B)
            log.write(json.dumps(rec) + "\n"); log.flush()

    # ---- final: best checkpoint -> big eval + probes ----
    model.load_state_dict(torch.load(f"{a.out}/model.pt", map_location=device)["model"])
    ev = vl.evaluate(model, 4096, device, seed=4242) if vl else evaluate(model, task, 4096, device, seed=4242)
    final = {k: v for k, v in ev.items() if not k.startswith("_")}
    final.update(condition=a.condition, T=a.T, stage="grpo", init=a.init, steps_run=step,
                 varlen_rows=a.varlen_rows, minutes=(time.time() - t0) / 60)
    pr = vl.probe(model, device) if vl else probe_model(model, task, device)
    if pr:
        json.dump(pr, open(f"{a.out}/probe.json", "w"))
        plot_probe(pr, f"GRPO {a.condition} T={a.T}", f"{a.out}/probe.png")
        final["probe_diag_mean"] = pr["diag_mean"]
    json.dump(final, open(f"{a.out}/final.json", "w"), indent=1)
    print("FINAL", json.dumps(final), flush=True)


if __name__ == "__main__":
    main()
