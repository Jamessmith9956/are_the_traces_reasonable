"""Minimal decoder-only transformer with a KV cache (pre-LN, learned absolute positions)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, d, n_head, causal=True):
        super().__init__()
        self.n_head, self.causal = n_head, causal
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, cache=None, attn_mask=None):
        B, N, D = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).view(B, N, 3, self.n_head, D // self.n_head).permute(2, 0, 3, 1, 4)
        if cache is not None and cache[0] is not None:
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)
            assert N == 1, "incremental decoding is one token at a time"
            a = F.scaled_dot_product_attention(q, k, v)
        else:
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=self.causal and attn_mask is None)
        x = x + self.proj(a.transpose(1, 2).reshape(B, N, D))
        x = x + self.mlp(self.ln2(x))
        return x, (k, v)


class GPT(nn.Module):
    def __init__(self, vocab, max_len, d=256, n_layer=4, n_head=8, causal=True):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList([Block(d, n_head, causal) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.apply(self._init)
        for n, p in self.named_parameters():
            if n.endswith("proj.weight") or n.endswith("mlp.2.weight"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx, caches=None, pos0=0, attn_mask=None):
        B, N = idx.shape
        pos = torch.arange(pos0, pos0 + N, device=idx.device)
        x = self.tok(idx) + self.pos(pos)[None]
        new = []
        for i, blk in enumerate(self.blocks):
            x, c = blk(x, None if caches is None else caches[i], attn_mask)
            new.append(c)
        return self.head(self.ln_f(x)), new

    @torch.no_grad()
    def generate_fixed_layout(self, toks, is_gen, start, temperature=0.0):
        """Decoding on a fixed layout. toks: (B, L) holding the ground truth;
        positions where is_gen is True are replaced by the model's own predictions (greedy if
        temperature == 0, else sampled), all other positions (input, separators, filler) are forced.
        Cells are binary, so the model chooses between tokens 0 and 1 only."""
        out = toks.clone()
        logits, caches = self(out[:, :start])
        for p in range(start, out.shape[1]):
            if is_gen[p]:
                lg = logits[:, -1, :2].float()
                if temperature > 0:
                    nxt = torch.multinomial(torch.softmax(lg / temperature, -1), 1)[:, 0]
                else:
                    nxt = lg.argmax(-1)
                out[:, p] = nxt
            logits, caches = self(out[:, p:p + 1], caches, pos0=p)
        return out
