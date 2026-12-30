"""Medformer (Wang et al. 2024), rewritten from the official code (github.com/DL4mHealth/Medformer) with its settings for EEG:
patches 8, 8, 8, 16, 16, 16; augmentation none or dropout 0.25; six layers, dimension 128, feed-forward 256, eight heads, dropout 0.1.
"""

import math, random, torch, torch.nn as nn, torch.nn.functional as F


def pe(n, d):
    p = torch.zeros(n, d)
    t = torch.arange(n).float()[:, None]
    w = torch.exp(torch.arange(0, d, 2).float() * -(math.log(10000.0) / d))
    p[:, 0::2] = torch.sin(t * w)
    p[:, 1::2] = torch.cos(t * w)[:, : d // 2]
    return p[None]


class Attention(nn.Module):

    def __init__(s, d, h, p):
        super().__init__()
        s.q, s.k, s.v, s.o = [nn.Linear(d, d) for _ in range(4)]
        s.h, s.p = (h, p)

    def forward(s, x):
        B, L, D = x.shape
        q, k, v = [f(x).view(B, L, s.h, -1).transpose(1, 2) for f in (s.q, s.k, s.v)]
        return s.o(
            F.scaled_dot_product_attention(q, k, v, dropout_p=s.p if s.training else 0.0)
            .transpose(1, 2)
            .reshape(B, L, D)
        )


class Layer(nn.Module):

    def __init__(s, n, d, ff, h, p):
        super().__init__()
        s.intra = nn.ModuleList((Attention(d, h, p) for _ in range(n)))
        s.inter = Attention(d, h, p)
        s.a, s.b = (nn.Linear(d, ff), nn.Linear(ff, d))
        s.n1, s.n2 = (nn.LayerNorm(d), nn.LayerNorm(d))
        s.d = nn.Dropout(p)

    def forward(s, x):
        z = [f(a) for f, a in zip(s.intra, x)]
        r = s.inter(torch.cat([a[:, -1:] for a in z], 1))
        z = [torch.cat([a[:, :-1], r[:, i : i + 1]], 1) for i, a in enumerate(z)]
        x = [s.n1(a + s.d(b)) for a, b in zip(x, z)]
        return [s.n2(a + s.d(s.b(s.d(F.gelu(s.a(a)))))) for a in x]


class Medformer(nn.Module):

    def __init__(s, C, T=1000, out=2, d=128, ff=256, h=8, L=6, p=0.1, patch=(8, 8, 8, 16, 16, 16), drop=0.25):
        super().__init__()
        s.patch = patch
        s.val = nn.ModuleList((nn.Conv2d(1, d, (C, q), stride=(1, q), bias=False) for q in patch))
        [nn.init.kaiming_normal_(c.weight, mode="fan_in", nonlinearity="leaky_relu") for c in s.val]
        s.register_buffer("ce", pe(C, T))
        s.register_buffer("po", pe(5000, d))
        s.aug = nn.Dropout(drop)
        s.emb = nn.ParameterList((nn.Parameter(torch.randn(1, d)) for _ in patch))
        s.lap = nn.ModuleList((Layer(len(patch), d, ff, h, p) for _ in range(L)))
        s.norm = nn.LayerNorm(d)
        s.d = nn.Dropout(p)
        s.out = nn.Linear(d * len(patch), out)

    def forward(s, x):
        z = []
        for q, c, e in zip(s.patch, s.val, s.emb):
            a = s.aug(x) if random.random() < 0.5 else x
            a = F.pad(a + s.ce, (0, q), mode="replicate")[:, None]
            a = c(a).squeeze(2).transpose(1, 2)
            z.append(a + e + s.po[:, : a.shape[1]])
        for l in s.lap:
            z = l(z)
        return s.out(s.d(F.gelu(s.norm(torch.cat([a[:, -1:] for a in z], 1)))).flatten(1))
