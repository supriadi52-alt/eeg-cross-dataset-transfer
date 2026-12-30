"""Step 6. Training and testing of EEGNet, EEG Conformer, Medformer and LaBraM. One result file per run; finished runs are skipped.

Usage: python deep.py GPU model[,model] task[,task] seed[,seed] [matched] [timing]"""

import sys, os, time, types, re, argparse, random

os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[1]
import importlib, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
from splits import *
from splits_matched import matched_splits
from config import LABRAM
from medformer import Medformer

torch.set_num_threads(2)
torch.backends.cudnn.benchmark = True
TIMING = "timing" in sys.argv
MATCHED = "matched" in sys.argv
O = Path("runs")
O.mkdir(exist_ok=True)
SETTINGS = dict(
    EEGNet=dict(lr=0.001, b=64, ep=100, patience=20),
    Conformer=dict(lr=0.0002, b=72, ep=100, patience=20),
    Medformer=dict(lr=0.0001, b=32, ep=100, patience=10),
    LaBraM=dict(lr=0.0005, b=64, ep=50, patience=50),
)


def load_labram():
    t, a, b, c = [types.ModuleType(n) for n in ("timm", "timm.models", "timm.models.layers", "timm.models.registry")]
    b.drop_path = lambda x, p=0.0, tr=False: (
        x
        if p == 0.0 or not tr
        else x * (torch.rand((x.shape[0],) + (1,) * (x.ndim - 1), device=x.device) >= p) / (1 - p)
    )
    b.to_2tuple = lambda x: (x, x)
    b.trunc_normal_ = nn.init.trunc_normal_
    c.register_model = lambda f: f
    [sys.modules.__setitem__(m.__name__, m) for m in (t, a, b, c)]
    sys.path.insert(0, str(LABRAM))
    import modeling_finetune as L

    txt = (LABRAM / "utils.py").read_text()
    std = eval(re.search("standard_1020 = (\\[.*?\\n\\])", txt, re.S).group(1))
    import numpy

    torch.serialization.add_safe_globals(
        [
            argparse.Namespace,
            (numpy._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
            numpy.dtype,
            type(numpy.dtype("float64")),
            type(numpy.dtype("int64")),
        ]
    )
    s = torch.load(LABRAM / "checkpoints/labram-base.pth", map_location="cpu", weights_only=True)["model"]
    return (L, std, {k[8:]: v for k, v in s.items() if k.startswith("student.")} or s)


LB = load_labram() if "LaBraM" in sys.argv[2] else None


class LaBraMClassifier(nn.Module):

    def __init__(s, ch):
        super().__init__()
        L, std, w = LB
        s.m = L.labram_base_patch200_200(
            num_classes=2, init_values=0.1, use_mean_pooling=True, qkv_bias=False, drop_path_rate=0.1
        )
        r = s.m.load_state_dict(
            {"fc_norm." + k[5:] if k.startswith("norm.") else k: v for k, v in w.items()}, strict=False
        )
        assert set(r.missing_keys) == {"head.weight", "head.bias"}, r.missing_keys
        s.ic = [0] + [std.index(c.upper()) + 1 for c in ch]

    def forward(s, x):
        x = torch.fft.irfft(torch.fft.rfft(x.float())[..., :401], n=800) * 0.8 * 0.1
        return s.m(x.reshape(len(x), -1, 4, 200), input_chans=s.ic)


def layer_index(n):
    n = n[2:]
    return (
        0
        if n.split(".")[0] in ("cls_token", "pos_embed", "time_embed", "patch_embed")
        else int(n.split(".")[1]) + 1 if n.startswith("blocks") else 13
    )


def build(n, ch):
    K = len(ch)
    if n == "EEGNet":
        return importlib.import_module("braindecode.models.eegnet").EEGNet(
            n_chans=K,
            n_outputs=2,
            n_times=1000,
            sfreq=250,
            F1=8,
            D=2,
            F2=16,
            kernel_length=125,
            depthwise_kernel_length=31,
            drop_prob=0.25,
        )
    if n == "Conformer":
        return importlib.import_module("braindecode.models.eegconformer").EEGConformer(
            n_chans=K, n_outputs=2, n_times=1000, sfreq=250
        )
    return Medformer(K) if n == "Medformer" else LaBraMClassifier(ch)


def build_optimizer(n, m, lr):
    if n == "LaBraM":
        return torch.optim.AdamW(
            [
                dict(
                    params=[p],
                    lr=lr * 0.65 ** (13 - layer_index(k)),
                    sk=0.65 ** (13 - layer_index(k)),
                    weight_decay=0.0 if p.ndim < 2 or (layer_index(k) == 0 and "patch" not in k) else 0.05,
                )
                for k, p in m.named_parameters()
                if p.requires_grad
            ],
            fused=True,
        )
    return torch.optim.Adam(m.parameters(), lr, betas=(0.5, 0.999) if n == "Conformer" else (0.9, 0.999), fused=True)


def train(n, X, start, nw, yo, L, tr, va, test_sets, seed, ch, max_epochs=None):
    a = SETTINGS[n]
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    m = build(n, ch).cuda()
    o = build_optimizer(n, m, a["lr"])
    G = torch.Generator("cuda").manual_seed(seed)
    ac = lambda: torch.autocast("cuda", torch.bfloat16)
    sel = [torch.as_tensor(q.index.to_numpy(), device="cuda") for _, q in L.loc[tr].groupby(["ds", "y"])]
    nmax = max(map(len, sel))
    tab = torch.stack([F.pad(q, (0, nmax - len(q)), value=-1) for q in sel])
    ns = torch.tensor([len(q) for q in sel], device="cuda")
    step = max(1, int(L.nw[tr].sum()) // a["b"])
    T_ = a["ep"] * step
    W0 = 5 * step
    wv = np.zeros(int(L.index.max()) + 1)
    [wv.__setitem__(q.index.to_numpy(), 1 / len(q)) for _, q in L.loc[va].groupby(["ds", "y"])]
    wv = torch.as_tensor(wv, device="cuda").float()
    swa = {k: v.detach().clone().float() for k, v in m.state_dict().items()} if n == "Medformer" else None
    ns_ = 0
    m2 = build(n, ch).cuda() if swa else m

    def pred(mm, I):
        mm.eval()
        w = torch.cat([torch.arange(start[i], start[i] + nw[i]) for i in I]).cuda()
        gi = torch.repeat_interleave(torch.arange(len(I)), torch.as_tensor([nw[i] for i in I])).cuda()
        with torch.no_grad(), ac():
            p = torch.cat([mm(X[q].float()).float().softmax(1) for q in w.split(512)])
        return (p, gi)

    def person_probability(mm, I):
        p, gi = pred(mm, I)
        return (torch.zeros(len(I), device="cuda").index_add_(0, gi, p[:, 1]) / torch.bincount(gi)).cpu().numpy()

    best = (9000000000.0, 0, None)
    st = 0
    t0 = time.time()
    history = []
    for ep in range(max_epochs or a["ep"]):
        m.train()
        tot = 0.0
        for _ in range(step):
            c = torch.randint(len(sel), (a["b"],), device="cuda", generator=G)
            r = torch.rand(2, a["b"], device="cuda", generator=G)
            i = tab[c, (r[0] * ns[c]).long()]
            w = start[i] + (r[1] * nw[i]).long()
            if n == "LaBraM":
                f = st / W0 if st < W0 else 0.5 * (1 + np.cos(np.pi * (st - W0) / (T_ - W0)))
                [gr.__setitem__("lr", a["lr"] * gr["sk"] * f) for gr in o.param_groups]
            st += 1
            with ac():
                z = m(X[w].float())
            l = F.cross_entropy(z.float(), yo[i])
            o.zero_grad()
            l.backward()
            if n in ("Medformer", "LaBraM"):
                nn.utils.clip_grad_norm_(m.parameters(), 4.0 if n == "Medformer" else 3.0)
            o.step()
            tot += l.detach()
        if swa:
            ns_ += 1
            [swa[k].add_((v.float() - swa[k]) / ns_) for k, v in m.state_dict().items()]
            m2.load_state_dict(swa)
        p, gi = pred(m2, va)
        vi = torch.as_tensor(va, device="cuda")[gi]
        W = wv[vi] / nw[vi]
        v = float((-torch.log(p.gather(1, yo[vi][:, None]).squeeze(1).clamp_min(1e-07)) * W).sum() / W.sum())
        history.append((float(tot) / step, v))
        if v < best[0]:
            best = (v, ep + 1, {k: q.detach().clone() for k, q in m2.state_dict().items()})
        elif ep + 1 - best[1] >= a["patience"]:
            break
    if max_epochs:
        return ((time.time() - t0) / max_epochs, step)
    m2.load_state_dict(best[2])
    return (
        [person_probability(m2, I) if len(I) else np.array([]) for I in test_sets],
        best[:2],
        np.array(history),
        time.time() - t0,
    )


for n in sys.argv[2].split(","):
    for task in sys.argv[3].split(","):
        z = np.load(f"data_{task}.npz")
        L = load_persons()
        L = L[(L.task == task) & L.condition.isin(["main", "OFF"])]
        ok = np.isin(z["g"], L.index)
        g = z["g"][ok]
        X = torch.from_numpy(z["X"][ok]).cuda()
        ch = list(map(str, z["ch"]))
        N = int(L.index.max()) + 1
        start = torch.zeros(N, dtype=torch.long).cuda()
        nw = torch.zeros(N, dtype=torch.long).cuda()
        yo = torch.zeros(N, dtype=torch.long).cuda()
        si = np.unique(g)
        start[si] = torch.as_tensor(np.searchsorted(g, si)).cuda()
        nw[si] = torch.as_tensor(np.bincount(g)[si]).cuda()
        yo[L.index.to_numpy()] = torch.as_tensor(L.y.to_numpy()).cuda()
        assert (nw[L.index.to_numpy()].cpu().numpy() == L.nw.to_numpy()).all()
        for seed in map(int, sys.argv[4].split(",")):
            for setting, d, k, tr, te, off in matched_splits(task, L, seed) if MATCHED else splits(task, L):
                aperiodic_fit = O / f"{n}_{task}_{setting}_{d}_{k}_{seed}.npz"
                if aperiodic_fit.exists():
                    continue
                a, va = tr if MATCHED else hold_out_validation(L, tr, seed)
                assert not set(a) & set(te) and (not set(va) & set(te)) and (not set(a) & set(va))
                if TIMING:
                    print(
                        n,
                        task,
                        setting,
                        d,
                        "seconds per epoch %.1f, %d steps"
                        % train(n, X, start, nw, yo, L, a, va, [te, off], seed, ch, 2),
                        "param",
                        sum((p.numel() for p in build(n, ch).parameters())),
                        "mem %.1f GB" % (torch.cuda.max_memory_allocated() / 1000000000.0),
                        flush=True,
                    )
                    break
                P, b, history, dt = train(n, X, start, nw, yo, L, a, va, [te, off], seed, ch)
                tmp = str(aperiodic_fit)[:-4] + ".tmp.npz"
                np.savez(
                    tmp,
                    id=te,
                    p=P[0],
                    y=L.y[te].to_numpy(),
                    id_off=off,
                    p_off=P[1],
                    val=b[0],
                    epoch=b[1],
                    history=history,
                    seconds=dt,
                )
                os.replace(tmp, aperiodic_fit)
                print(
                    n,
                    task,
                    setting,
                    d,
                    k,
                    seed,
                    "epoch",
                    b[1],
                    "val %.3f" % b[0],
                    "acc %.3f" % ((P[0] >= 0.5) == L.y[te]).mean(),
                    "%.0fs" % dt,
                    flush=True,
                )
print("DONE", sys.argv[1:], flush=True)
