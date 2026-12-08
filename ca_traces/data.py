"""Rule-30 (or any elementary CA) rollout task with different intermediate-token conditions.

Sequence layout (fixed length for a given W, T, condition):
    BOS x_0[W]  (SEP z_1[W]) ... (SEP z_{T-1}[W])  ANS x_T[W]
where z_t is the "intermediate token" row whose content depends on the condition:

    none       no z rows at all (answer directly after the input)
    trace      z_t = x_t                       (the true, human-legible intermediate state)
    scrambled  z_t = x_t[perm_t] XOR mask_t    (same information, fixed secret cipher per step:
                                                bijective, so it is checkable, but has no human semantics
                                                and destroys spatial locality)
    swapped    z_t = rows of an unrelated instance's rollout (bib74-style "swapped traces")
    filler     z_t = FILL tokens               (compute-matched pause tokens, no information)
    free       z_t = whatever the model generates; never supervised (zero-start / answer-reward only).
               With random_targets=True the trace AND answer are random bits (format pre-training).

Every intermediate row has exactly the same format as the answer row (W binary cells after a delimiter);
SEP opens an intermediate row, ANS opens the answer (the analogue of </think>).

`corrupt_frac` p: each training sample's trace is replaced by a swapped one with probability p
(reproduces the mixed correct/swapped sweep from Valmeekam et al.).
"""
import numpy as np

ZERO, ONE, BOS, SEP, ANS, FILL, MASK = 0, 1, 2, 3, 4, 5, 6
VOCAB = 7
CONDITIONS = ("none", "trace", "scrambled", "swapped", "filler", "free")


def rule_table(rule: int) -> np.ndarray:
    return np.array([(rule >> i) & 1 for i in range(8)], dtype=np.int64)


def ca_step(x: np.ndarray, table: np.ndarray) -> np.ndarray:
    """x: (..., W) of {0,1}; periodic boundary."""
    l = np.roll(x, 1, axis=-1)
    r = np.roll(x, -1, axis=-1)
    return table[4 * l + 2 * x + r]


def rollout(x0: np.ndarray, T: int, table: np.ndarray) -> np.ndarray:
    """Returns (B, T+1, W): rows x_0..x_T."""
    rows = [x0]
    for _ in range(T):
        rows.append(ca_step(rows[-1], table))
    return np.stack(rows, axis=1)


class Task:
    def __init__(self, W=32, T=8, rule=30, condition="trace", corrupt_frac=0.0, cipher_seed=1234,
                 random_targets=False):
        assert condition in CONDITIONS, condition
        self.W, self.T, self.condition, self.corrupt_frac = W, T, condition, corrupt_frac
        self.random_targets = random_targets
        self.table = rule_table(rule)
        self.n_trace = 0 if condition == "none" else T - 1
        crng = np.random.default_rng(cipher_seed)
        self.perm = np.stack([crng.permutation(W) for _ in range(max(T - 1, 1))])  # (T-1, W)
        self.inv_perm = np.argsort(self.perm, axis=1)
        self.mask = crng.integers(0, 2, size=(max(T - 1, 1), W))
        # layout
        self.trace_start = 1 + W  # index of first SEP
        self.ans_pos = 1 + W + self.n_trace * (W + 1)  # index of ANS token
        self.L = self.ans_pos + 1 + W
        self._build_masks()

    def _build_masks(self):
        W = self.W
        L = self.L
        is_trace_cell = np.zeros(L, bool)
        for t in range(self.n_trace):
            s = self.trace_start + t * (W + 1) + 1
            is_trace_cell[s:s + W] = True
        is_ans_cell = np.zeros(L, bool)
        is_ans_cell[self.ans_pos + 1:] = True
        self.is_trace_cell = is_trace_cell
        self.is_ans_cell = is_ans_cell
        # positions the model must generate at eval (everything else is forced/structural)
        gen = is_ans_cell.copy()
        if self.condition != "filler":
            gen |= is_trace_cell
        self.is_gen = gen
        self.loss_mask = gen.copy()  # supervise exactly what is generated
        if self.condition == "free" and not self.random_targets:
            self.loss_mask = is_ans_cell.copy()  # intermediate tokens never get a target

    # ----- encoding / decoding of the intermediate rows -----
    def encode_trace(self, rows: np.ndarray) -> np.ndarray:
        """rows: (B, T-1, W) true intermediate states -> token rows for this condition."""
        if self.condition == "scrambled":
            g = np.take_along_axis(rows, np.broadcast_to(self.perm[None], rows.shape), axis=2)
            return g ^ self.mask[None]
        return rows

    def decode_trace(self, z: np.ndarray) -> np.ndarray:
        """Inverse of encode_trace (for checking trace validity)."""
        if self.condition == "scrambled":
            g = z ^ self.mask[None]
            return np.take_along_axis(g, np.broadcast_to(self.inv_perm[None], g.shape), axis=2)
        return z

    def sample(self, B: int, rng: np.random.Generator, corrupt_frac=None):
        """Returns dict with tokens (B, L) int64 and ground-truth rollout (B, T+1, W)."""
        p = self.corrupt_frac if corrupt_frac is None else corrupt_frac
        W, T = self.W, self.T
        x0 = rng.integers(0, 2, size=(B, W))
        roll = rollout(x0, T, self.table)
        toks = np.empty((B, self.L), dtype=np.int64)
        toks[:, 0] = BOS
        toks[:, 1:1 + W] = x0
        swapped = np.zeros(B, bool)
        if self.n_trace:
            if self.condition == "filler":
                z = np.full((B, T - 1, W), FILL)
            elif self.condition == "free":  # placeholder (always overwritten by the model's own samples),
                z = rng.integers(0, 2, size=(B, T - 1, W))  # or the random targets of format pre-training
            else:
                inner = roll[:, 1:T]
                if self.condition == "swapped":
                    swapped[:] = True
                else:
                    swapped = rng.random(B) < p
                if swapped.any():
                    other = rollout(rng.integers(0, 2, size=(int(swapped.sum()), W)), T, self.table)
                    inner = inner.copy()
                    inner[swapped] = other[:, 1:T]
                z = self.encode_trace(inner)
            for t in range(T - 1):
                s = self.trace_start + t * (W + 1)
                toks[:, s] = SEP
                toks[:, s + 1:s + 1 + W] = z[:, t]
        toks[:, self.ans_pos] = ANS
        toks[:, self.ans_pos + 1:] = roll[:, T]
        if self.random_targets:
            toks[:, self.ans_pos + 1:] = rng.integers(0, 2, size=(B, W))
        return {"tokens": toks, "rollout": roll, "swapped": swapped}

    def split(self, toks: np.ndarray):
        """Extract (x0, z rows (B,T-1,W) or None, answer) from token array."""
        W = self.W
        x0 = toks[:, 1:1 + W]
        z = None
        if self.n_trace:
            idx = np.where(self.is_trace_cell)[0].reshape(self.n_trace, W)
            z = toks[:, idx]
        y = toks[:, self.ans_pos + 1:]
        return x0, z, y
