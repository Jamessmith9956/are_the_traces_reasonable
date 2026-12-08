"""Variable-length reasoning: the model decides how many intermediate rows to write.

Layout:  BOS x_0[W]  (SEP z[W])*  ANS y[W]  FILL...
Each intermediate row keeps exactly the answer's format (W binary cells). At every row boundary the model
chooses SEP (write another row) or ANS (answer now), up to max_rows (the analogue of a context limit).
SFT data has T-1 rows, so SFT teaches where to put ANS (like </think> in LLM SFT data); GRPO may change it.

min_rows: the harness blocks ANS until this many rows exist (SEP vs ANS is still the model's own sampled choice
beyond it). Annealing min_rows from T-1 to 0 removes the harness gradually without ever taking the
continue/stop decision away from the policy. force_rows (per sample, -1 = free) forces an exact count.
"""
import numpy as np
import torch
import torch.nn.functional as F

from .data import Task, VOCAB, SEP, ANS, FILL, ca_step
from .probe import fit_probe


class VarLen:
    def __init__(self, task: Task, max_rows: int):
        assert task.n_trace > 0 and task.condition != "filler", "variable length needs intermediate rows"
        self.task, self.R, self.W = task, max_rows, task.W
        self.L = 1 + self.W + max_rows * (self.W + 1) + 1 + self.W

    # ---------- SFT: fixed-layout data padded to L; delimiters are supervised decisions ----------
    def pad_fixed(self, toks):
        B, Lf = toks.shape
        out = np.full((B, self.L), FILL, dtype=np.int64)
        out[:, :Lf] = toks
        m = np.zeros(self.L, bool)
        m[:Lf] = self.task.loss_mask
        m[self.W + 1:Lf] |= np.isin(toks[0, self.W + 1:Lf], [SEP, ANS])
        return out, m

    # ---------- generation with a per-sample state machine ----------
    @torch.no_grad()
    def generate(self, model, prompt, temperature=0.0, force_rows=None, min_rows=0):
        """prompt: (B, 1+W) = BOS x_0. Returns seq (B, L) and allowed (B, L, VOCAB) (the choice set at each step)."""
        B, dev, W, R, L = prompt.shape[0], prompt.device, self.W, self.R, self.L
        seq = torch.full((B, L), FILL, dtype=torch.long, device=dev)
        seq[:, :1 + W] = prompt
        allowed = torch.zeros(B, L, VOCAB, dtype=torch.bool, device=dev)
        phase = torch.zeros(B, dtype=torch.long, device=dev)  # 0 = trace, 1 = answer, 2 = done
        in_row = torch.zeros(B, dtype=torch.bool, device=dev)
        cnt = torch.zeros(B, dtype=torch.long, device=dev)
        rows = torch.zeros(B, dtype=torch.long, device=dev)
        logits, caches = model(seq[:, :1 + W])
        for p in range(1 + W, L):
            cell = ((phase == 0) & in_row) | (phase == 1)
            bnd = (phase == 0) & ~in_row
            can_sep, can_ans = bnd & (rows < R), bnd & (rows >= min(min_rows, R))
            if force_rows is not None:
                f = force_rows >= 0
                can_sep &= ~f | (rows < force_rows)
                can_ans &= ~f | (rows >= force_rows)
            al = torch.zeros(B, VOCAB, dtype=torch.bool, device=dev)
            al[:, 0] = cell; al[:, 1] = cell
            al[:, SEP] = can_sep; al[:, ANS] = can_ans
            al[:, FILL] = phase == 2
            lg = logits[:, -1].float().masked_fill(~al, float("-inf"))
            if temperature > 0:
                tok = torch.multinomial(torch.softmax(lg / temperature, -1), 1)[:, 0]
            else:
                tok = lg.argmax(-1)
            seq[:, p] = tok
            allowed[:, p] = al
            trace_cell = (phase == 0) & in_row
            cnt = torch.where(cell, cnt + 1, cnt)
            in_row = in_row & ~(trace_cell & (cnt == W))
            ans_done = (phase == 1) & (cnt == W)
            took_sep, took_ans = bnd & (tok == SEP), bnd & (tok == ANS)
            in_row = in_row | took_sep
            rows = rows + took_sep.long()
            cnt = torch.where(took_sep | took_ans, torch.zeros_like(cnt), cnt)
            phase = torch.where(took_ans, torch.ones_like(phase), phase)
            phase = torch.where(ans_done, torch.full_like(phase, 2), phase)
            if bool((phase == 2).all()):
                break
            logits, caches = model(seq[:, p:p + 1], caches, pos0=p)
        return seq, allowed

    @staticmethod
    def choice_logp(logits, seq, allowed):
        """log-prob of each sampled token under the same restricted choice sets used for sampling.
        Returns (logp, choice_mask) over target positions 1..L-1 (forced positions are masked out)."""
        al = allowed[:, 1:]
        choice = al.sum(-1) > 1
        al = al | ~al.any(-1, keepdim=True)  # avoid all -inf rows where nothing was generated
        lp = F.log_softmax(logits.float().masked_fill(~al, float("-inf")), -1)
        logp = lp.gather(-1, seq[:, 1:, None])[..., 0]
        return torch.where(choice, logp, torch.zeros_like(logp)), choice, lp, al

    # ---------- parsing and metrics ----------
    def parse(self, seq):
        W = self.W
        rows, n, ans = [], [], []
        for s in seq:
            p, rs = 1 + W, []
            while p < len(s) and s[p] == SEP:
                rs.append(s[p + 1:p + 1 + W]); p += W + 1
            ans.append(s[p + 1:p + 1 + W] if p < len(s) and s[p] == ANS else np.full(W, -1))
            n.append(len(rs)); rows.append(np.array(rs, dtype=np.int64).reshape(-1, W))
        return rows, np.array(n), np.stack(ans)

    def decode_rows(self, r):
        """Undo the condition's encoding for as many rows as the cipher covers (scrambled has T-1 keys)."""
        t = self.task
        if t.condition != "scrambled":
            return r, len(r)
        k = min(len(r), t.T - 1)
        if k == 0:
            return r[:0], 0
        return t.decode_trace(r[None, :k])[0], k

    def evaluate(self, model, n, device, seed=999, bs=512):
        model.eval()
        t, rng = self.task, np.random.default_rng(seed)
        ex, cell, nrows, chain, full = [], [], [], [], []
        for i in range(0, n, bs):
            b = t.sample(min(bs, n - i), rng)
            prompt = torch.from_numpy(b["tokens"][:, :1 + self.W]).to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                seq, _ = self.generate(model, prompt)
            rows, nr, ans = self.parse(seq.cpu().numpy())
            tgt = b["rollout"][:, -1]
            ex.append((ans == tgt).all(1)); cell.append((ans == tgt).mean(1)); nrows.append(nr)
            for j, r in enumerate(rows):
                d, k = self.decode_rows(r)
                ok = k == len(r)
                prev = b["rollout"][j, 0]
                for row in d:
                    ok &= bool((ca_step(prev, t.table) == row).all()); prev = row
                ok &= bool((ca_step(prev, t.table) == ans[j]).all())
                chain.append(ok); full.append(ok and len(r) == t.T - 1)
        model.train()
        ex, nrows, chain = np.concatenate(ex), np.concatenate(nrows), np.array(chain)
        out = {"ans_exact": float(ex.mean()), "ans_cell": float(np.concatenate(cell).mean()),
               "rows_mean": float(nrows.mean()), "rows_eq_T-1": float((nrows == t.T - 1).mean()),
               "rows_hist": np.bincount(nrows, minlength=self.R + 1).tolist(),
               # chain_valid: every (decoded) row is a correct CA step from the previous one, ending in the answer.
               # With fewer than T-1 rows a valid chain is impossible, so it also tests "did it skip steps".
               "chain_valid": float(chain.mean()), "trace_all_valid": float(np.mean(full))}
        out["ans_exact|chain_valid"] = float(ex[chain].mean()) if chain.any() else float("nan")
        out["ans_exact|chain_invalid"] = float(ex[~chain].mean()) if (~chain).any() else float("nan")
        return out

    def probe(self, model, device, n=8192, hidden=0, seed=777, min_count=256):
        """Linear probes from the k-th generated row (when it exists) to every true state x_1..x_T."""
        model.eval()
        t, rng = self.task, np.random.default_rng(seed)
        R, W = self.R, self.W
        Z = np.zeros((n, R, W)); has = np.zeros((n, R), bool); roll = []
        for i in range(0, n, 512):
            b = t.sample(512, rng)
            prompt = torch.from_numpy(b["tokens"][:, :1 + W]).to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                seq, _ = self.generate(model, prompt)
            rows, _, _ = self.parse(seq.cpu().numpy())
            for j, r in enumerate(rows):
                Z[i + j, :len(r)] = r; has[i + j, :len(r)] = True
            roll.append(b["rollout"])
        model.train()
        roll = torch.tensor(np.concatenate(roll), dtype=torch.float32, device=device)
        Zt = torch.tensor(Z, dtype=torch.float32, device=device) * 2 - 1
        acc = np.full((R, t.T), np.nan)
        for k in range(R):
            idx = np.where(has[:, k])[0]
            if len(idx) < min_count:
                continue
            ntr = int(0.75 * len(idx)); tr, te = idx[:ntr], idx[ntr:]
            for s in range(1, t.T + 1):
                acc[k, s - 1] = fit_probe(Zt[tr, k], roll[tr, s], Zt[te, k], roll[te, s], hidden)
        x0 = roll[:, 0] * 2 - 1; ntr = int(0.75 * n)
        base = [fit_probe(x0[:ntr], roll[:ntr, s], x0[ntr:], roll[ntr:, s], hidden) for s in range(1, t.T + 1)]
        diag = [acc[k, k] for k in range(min(R, t.T)) if not np.isnan(acc[k, k])]
        return {"acc": [[None if np.isnan(v) else v for v in row] for row in acc], "baseline_from_x0": base,
                "diag_mean": float(np.mean(diag)) if diag else float("nan")}
