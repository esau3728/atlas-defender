"""Shared GPT model code. Every script imports from here, so the layer
shapes always match the saved weights.

IMPORTANT: saved weights only load into a model built with the SAME settings.
The 23M model we trained used: vocab=4096, d=512, heads=8, layers=6, block=256.
"""
import torch, torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, d, heads, drop=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(),
                                 nn.Linear(4 * d, d), nn.Dropout(drop))

    def forward(self, x, mask):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + a                      # residual connection
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, vocab, d=512, heads=8, layers=6, block=256, drop=0.1):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)      # token id -> vector
        self.pos = nn.Embedding(block, d)      # position -> vector
        self.drop = nn.Dropout(drop)
        self.blocks = nn.ModuleList([Block(d, heads, drop) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)        # one score per vocabulary piece

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.drop(self.tok(idx) + self.pos(torch.arange(T, device=idx.device)))
        # causal mask: a position may not look at later positions
        mask = torch.triu(torch.ones(T, T, device=idx.device, dtype=torch.bool), 1)
        for b in self.blocks:
            x = b(x, mask)
        logits = self.head(self.ln(x))
        loss = None
        if targets is not None:
            # targets equal to -100 are ignored (used to mask the question in chat tuning)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(),
                                   targets.view(-1), ignore_index=-100)
        return logits, loss


# The settings of the model we trained. Change here, retrain from scratch.
CONFIG = dict(d=512, heads=8, layers=6, block=256, drop=0.1)
