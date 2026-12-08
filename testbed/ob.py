"""ob.py: lb.py plus three bed flags (--restart, --freeze, --gmult) for the optimizer-failure beds (idea-opt-restart / -unfreeze / -group-lr).
Shared test bed for optimizer update-rule ideas (session: optimizer update rules, 2026-11-15).
Tiny modern transformer: RMSNorm, RoPE, QK-norm, SwiGLU, no biases, untied head.
Muon (Nesterov, 5 Newton-Schulz steps) on block matrices, Adam on embedding, head and norm gains.
Block matrices are stacked per type as (layers, out, in) tensors so per-layer, per-head and cross-layer rules are easy.
One run = one JSON line appended to --out.
usage: nice -n 20 python3 opt.py --threads 1 --out ../idea-x/results.jsonl --tag base
"""
import argparse, json, math, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--width", type=int, default=64); p.add_argument("--layers", type=int, default=4); p.add_argument("--heads", type=int, default=4)
p.add_argument("--V", type=int, default=2000); p.add_argument("--L", type=int, default=64); p.add_argument("--batch", type=int, default=16)
p.add_argument("--steps", type=int, default=300)
p.add_argument("--lr", type=float, default=0.02, help="Muon rate"); p.add_argument("--elr", type=float, default=0.01, help="Adam rate")
p.add_argument("--beta", type=float, default=0.95, help="Muon momentum"); p.add_argument("--ab1", type=float, default=0.9); p.add_argument("--ab2", type=float, default=0.95)
p.add_argument("--eps", type=float, default=1e-8, help="Adam epsilon")
p.add_argument("--warm", type=float, default=0.05); p.add_argument("--cool", type=float, default=0.3)
p.add_argument("--wd", type=float, default=0.0, help="decoupled weight decay on Muon matrices (multiplied by lr)")
p.add_argument("--data", default="tok", help="tok (GPT-2 tokens, top-V) | bytes")
# ---- idea flags ----
p.add_argument("--rule", default="muon", help="update rule on block matrices; see Opt.direction")
p.add_argument("--k", type=float, default=0.0, help="strength knob of the rule")
p.add_argument("--k2", type=float, default=0.0, help="second knob of the rule")
p.add_argument("--wdrule", default="plain", help="weight-decay form; see Opt.decay")
p.add_argument("--diag", type=int, default=0)
p.add_argument("--bal", type=int, default=0, help="function-preserving rebalance every N steps (0 off): up rows vs down cols, v rows vs o cols")
p.add_argument("--balk", type=float, default=1.0, help="fraction of the way to equal norms (in log space)")
p.add_argument("--balmom", type=int, default=0, help="1: transform momentum like the gradient under the rescale")
p.add_argument("--balpairs", default="mlp,attn")
p.add_argument("--epochs", type=int, default=1, help="repeat 1/epochs of the unique rows this many times (data-constrained)")
p.add_argument("--distill", type=float, default=0.0, help="weight of soft-target loss from an EMA teacher of the model itself")
p.add_argument("--tdecay", type=float, default=0.98, help="EMA decay of the teacher")
p.add_argument("--dstart", type=float, default=0.0, help="fraction of training before distillation starts (e.g. 1/epochs = only repeated passes)")
p.add_argument("--save", default="", help="save best of final/EMA weights here")
p.add_argument("--teacher", default="", help="fixed teacher weights (offline self-distillation); needs --distill")
p.add_argument("--ls", type=float, default=0.0, help="label smoothing (control for soft targets)")
p.add_argument("--ema", default="", help="comma list of EMA decays; each EMA copy of all weights is evaluated at the end (reported as ema)")
p.add_argument("--emarescale", default="none", help="none | fro (each block matrix's EMA rescaled per layer to the current weight's Frobenius norm) | sv (EMA singular vectors with current singular values)")
p.add_argument("--emastart", type=float, default=0.0, help="fraction of training after which EMA starts (copies weights then)")
p.add_argument("--ub", type=int, default=0, help="unique budget in batches: the first ub*batch rows of the stream, cycled (reshuffled per pass) for --steps")
p.add_argument("--ewd", type=float, default=0.0, help="decoupled weight decay on embedding and head (multiplied by Adam rate)")
p.add_argument("--cwd", type=float, default=0.0, help="count-scaled row decay: emb/head row r decays by ewd*(cbar/(c_r+1))^cwd, c_r = count in unique rows, cbar = token-weighted mean count; capped at --cwdmax x ewd")
p.add_argument("--cwdmax", type=float, default=20.0)
p.add_argument("--rnoise", type=float, default=0.0, help="after pass 1, add N(0, (rnoise*elr*sc)^2 / (c_r+1)) noise to emb/head rows (relative to row rms)")
p.add_argument("--drop", type=float, default=0.0, help="dropout on embedding output and both residual branches")
p.add_argument("--b0", type=int, default=0, help="batch ramp: first --rampf of the rows at batch b0, then --batch (same total rows)")
p.add_argument("--inner", type=int, default=1, help="oracle: K optimizer steps (fresh gradients) on each batch before moving on")
p.add_argument("--micro", type=int, default=1, help="split each batch into K micro-batches whose gradients are all taken at the same weights")
p.add_argument("--mmode", default="seq", help="seq: K consecutive optimizer steps with the stale micro-gradients | mix: Adam (emb/head/norms) steps per micro-gradient, Muon once on the mean")
p.add_argument("--mlr", type=float, default=1.0, help="lr multiplier on the micro-steps")
p.add_argument("--rampf", type=float, default=0.1)
p.add_argument("--rlr", type=float, default=0.5, help="small-batch steps use lr x (b0/batch)^rlr")
p.add_argument("--bdiag", type=int, default=0, help="1 (or N>1 = bin by counts in the first N batches of the stream): val loss by target's count in the unique train rows, plus train loss on unique rows")
p.add_argument("--restart", type=float, default=0.0, help="warm restart: first schedule ends (cooldown to 0) at this fraction of steps, then warms up again to the peak")
p.add_argument("--rewarm", type=float, default=0.05, help="warmup fraction (of all steps) after the restart")
p.add_argument("--rpeak", type=float, default=1.0, help="peak lr multiplier of the segment after the restart")
p.add_argument("--rcool1", type=float, default=-1, help="cooldown share of the first segment only")
p.add_argument("--rcool", type=float, default=-1, help="cooldown fraction of each segment (default = --cool)")
p.add_argument("--freeze", default="", help="group frozen (zero gradient) until --ffrac: emb | head | l0 | l<i> | attn | mlp")
p.add_argument("--ffrac", type=float, default=0.5)
p.add_argument("--framp", type=float, default=0.0, help="after the unfreeze, the group's step change ramps from 0 to 1 over this fraction of steps (gradual unfreezing)")
p.add_argument("--gmult", default="", help="per-group step multipliers, e.g. emb=10,head=0.3,attn=1,mlp=1,norm=1 (applied to each step's weight change)")
p.add_argument("--hd", type=float, default=0.0, help="per-group hypergradient multipliers (Baydin 1703.04782, multiplicative): mu_g *= exp(-hd * cos(grad_g, last change_g))")
p.add_argument("--hdg", default="emb,head,norm,attn,mlp")
p.add_argument("--out", default="results.jsonl"); p.add_argument("--tag", default="")
p.add_argument("--threads", type=int, default=1); p.add_argument("--dev", default="cpu")
a = p.parse_args()
torch.set_num_threads(a.threads); torch.manual_seed(0); DEV = torch.device(a.dev)
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, "data"); EOT = 50256
MATS = ["q", "k", "v", "o", "gate", "up", "down"]

# ---------------- data ----------------
if a.data == "bytes":
    train_tok = np.load(os.path.join(DATA, "fineweb_train_000001_bytes.npy")).astype(np.int64)
    val_tok = np.load(os.path.join(DATA, "fineweb_val_000000_bytes.npy")).astype(np.int64)
    V = 256; look = np.arange(256)
else:
    ld = lambda n: np.fromfile(os.path.join(DATA, n), dtype=np.uint16, offset=1024).astype(np.int64)
    train_tok, val_tok = ld("fineweb_train_000001.slice"), ld("fineweb_val_000000.slice")
    counts = np.bincount(train_tok, minlength=65536)
    keep = np.unique(np.concatenate([np.argsort(counts)[-(a.V - 2):], [EOT]])); V = len(keep) + 1; UNK = V - 1
    look = np.full(65536, UNK, np.int64); look[keep] = np.arange(len(keep))
need = (a.ub if a.ub else a.steps) * a.batch * a.L
assert need <= len(train_tok), "not enough tokens"
rows = look[train_tok[:need].reshape(-1, a.L)]
rows = rows[np.random.default_rng(0).permutation(len(rows))]
if a.epochs > 1:                                   # data-constrained: 1/epochs of the rows, each epoch reshuffled
    u = rows[:len(rows) // a.epochs]; g = np.random.default_rng(1)
    rows = np.concatenate([u[g.permutation(len(u))] for _ in range(a.epochs)])
if a.ub:                                           # fixed unique set across arms; passes reshuffled
    u = rows; g = np.random.default_rng(1); npass = -(-a.steps // a.ub)
    rows = np.concatenate([u[g.permutation(len(u))] for _ in range(npass)])[:a.steps * a.batch]
UNIQ = rows[:a.ub * a.batch] if a.ub else (u if a.epochs > 1 else rows)
val = look[np.stack([val_tok[x:x + a.L] for x in np.linspace(0, len(val_tok) - a.L - 1, 400).astype(np.int64)])]


def rope(x):
    t, d = x.shape[-2], x.shape[-1]
    f = 1.0 / 10000 ** (torch.arange(0, d, 2, device=x.device).float() / d); ang = torch.outer(torch.arange(t, device=x.device).float(), f)
    c, s = ang.cos(), ang.sin(); x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2)


class Model(nn.Module):
    def __init__(s, V, d, nl, H):
        super().__init__(); s.d, s.nl, s.H, s.dk = d, nl, H, d // H
        f = int(8 * d / 3) // 8 * 8; s.shape = dict(q=(d, d), k=(d, d), v=(d, d), o=(d, d), gate=(f, d), up=(f, d), down=(d, f))
        s.emb = nn.Embedding(V, d); nn.init.normal_(s.emb.weight, std=d ** -0.5)
        s.n1, s.n2 = nn.Parameter(torch.ones(nl, d)), nn.Parameter(torch.ones(nl, d))
        s.qn, s.kn = nn.Parameter(torch.ones(nl, s.dk)), nn.Parameter(torch.ones(nl, s.dk))
        s.norm = nn.RMSNorm(d); s.head = nn.Linear(d, V, bias=False)
        P = {}
        for m in MATS:
            o, i = s.shape[m]; w = torch.randn(nl, o, i) * i ** -0.5
            if m in ("o", "down"): w.mul_(0.5)
            P[m] = nn.Parameter(w)
        s.P = nn.ParameterDict(P)

    def forward(s, ids):
        D = (lambda z: F.dropout(z, a.drop, s.training)) if a.drop > 0 else (lambda z: z)
        x = D(s.emb(ids)); b, t, d = x.shape; P = s.P
        sp = lambda z: z.view(b, t, s.H, s.dk).transpose(1, 2)
        for i in range(s.nl):
            h = F.rms_norm(x, (d,), s.n1[i])
            q = rope(F.rms_norm(sp(F.linear(h, P["q"][i])), (s.dk,), s.qn[i])); k = rope(F.rms_norm(sp(F.linear(h, P["k"][i])), (s.dk,), s.kn[i]))
            y = F.scaled_dot_product_attention(q, k, sp(F.linear(h, P["v"][i])), is_causal=True)
            x = x + D(F.linear(y.transpose(1, 2).reshape(b, t, d), P["o"][i])); h = F.rms_norm(x, (d,), s.n2[i])
            x = x + D(F.linear(F.silu(F.linear(h, P["gate"][i])) * F.linear(h, P["up"][i]), P["down"][i]))
        return s.head(s.norm(x))

    def body_params(s): return s.nl * sum(o * i for o, i in s.shape.values())


def ns(G, steps=5):
    """Newton-Schulz on a batch of matrices (..., o, i)."""
    A, B, C = 3.4445, -4.7750, 2.0315; X = G / (G.norm(dim=(-2, -1), keepdim=True) + 1e-7); tr = G.shape[-2] > G.shape[-1]
    if tr: X = X.transpose(-2, -1)
    for _ in range(steps): M = X @ X.transpose(-2, -1); X = A * X + (B * M + C * M @ M) @ X
    return X.transpose(-2, -1) if tr else X


fro = lambda G: G.flatten(1).norm(dim=1)[:, None, None]


class Opt:
    def __init__(s, model):
        s.m = model; s.P = model.P; s.t = 0; s.sc = 1.0
        s.mom = {k: torch.zeros_like(w) for k, w in s.P.items()}
        s.st = {k: {} for k in s.P}; s.diag = []

    def svd(s, u):
        U, S, Vh = torch.linalg.svd(u.detach().float().cpu(), full_matrices=False)
        return U, S, Vh

    def direction(s, k, w, G, mo):
        """Update direction before rate and shape scale. Baseline = Muon: NS(G + beta*mo)."""
        b = a.beta; R = a.rule
        if R in ("muon", "srestart", "erestart", "gnorm"): return ns(G + b * mo)
        if R == "blend":                                                        # (1-k) NS(u) + k * Adam-normalized u, matched Frobenius size
            st = s.st[k]; u = G + b * mo; v = st.get("v"); v = G * G if v is None else a.ab2 * v + (1 - a.ab2) * G * G; st["v"] = v
            o = ns(u); ad = u / (v.sqrt() + 1e-12); ad = ad * (fro(o) / (fro(ad) + 1e-12)); return (1 - a.k) * o + a.k * ad
        if R == "bandmom":                                                      # fast momentum (beta) in the top-r left subspace of the slow one (k), slow in the tail
            st = s.st[k]; ms = st.get("ms"); ms = G.clone() if ms is None else a.k * ms + G; st["ms"] = ms
            uf, us = G + b * mo, G + a.k * ms
            U, S, Vh = s.svd(ms); r = max(1, int(a.k2 * S.shape[-1])); Ur = U[..., :r].to(G.device)
            top = lambda x: Ur @ (Ur.transpose(-2, -1) @ x)
            if a.diag and s.t % 50 == 0: s.diag.append([s.t, k, round(float((S[..., :r] ** 2).sum() / (S ** 2).sum()), 3)])
            return ns(top(uf) + us - top(us))
        if R == "gainns":                                                       # orthogonalize in effective space W diag(g), g = preceding norm gain
            u = G + b * mo
            g = {"q": s.m.n1, "k": s.m.n1, "v": s.m.n1, "gate": s.m.n2, "up": s.m.n2}.get(k)
            if g is None: return ns(u)
            gi = (g.detach().abs() + 1e-3).pow(-a.k)[:, None, :]                 # k=1 exact effective-space step; k<1 partial
            O = ns(u * gi) * gi; return O / (O.flatten(1).norm(dim=1)[:, None, None] / ns(u).flatten(1).norm(dim=1)[:, None, None])
        if R == "ropeband":                                                     # q/k: separate NS per RoPE frequency band (k bands), across heads
            u = G + b * mo
            if k not in ("q", "k"): return ns(u)
            L, d, i = u.shape; H, dk = s.m.H, s.m.dk; nb = int(a.k)
            band = (torch.arange(dk, device=u.device) // 2) // (dk // 2 // nb)            # band of each in-head dim
            idx = torch.cat([(torch.arange(H, device=u.device)[:, None] * dk + torch.nonzero(band == j).flatten()[None]).flatten() for j in range(nb)])
            O = torch.empty_like(u); O[:, idx] = ns(u[:, idx].view(L, nb, d // nb, i)).reshape(L, d, i); return O
        if R == "postmom":                                                      # momentum of orthogonalized gradients (k = its beta), Nesterov form
            st = s.st[k]; o = ns(G); ob = st.get("ob"); ob = (1 - a.k) * o if ob is None else a.k * ob + (1 - a.k) * o; st["ob"] = ob
            st["c"] = a.k * st.get("c", 0.0) + (1 - a.k); return (a.k * ob + (1 - a.k) * o) / st["c"]
        if R == "powns":                                                        # emphasize large elements: u |u|^k, then orthogonalize
            u = G + b * mo; u = u / (u.pow(2).mean(dim=(-2, -1), keepdim=True).sqrt() + 1e-12); return ns(u * u.abs().pow(a.k))
        if R == "signns": return ns(torch.sign(G + b * mo))                     # orthogonalize the sign pattern
        if R == "clipns":                                                       # clip elementwise outliers at k x RMS, then orthogonalize
            u = G + b * mo; r = u.pow(2).mean(dim=(-2, -1), keepdim=True).sqrt() * a.k; return ns(torch.maximum(torch.minimum(u, r), -r))
        if R.startswith("snr"):                       # noise-subtracted Muon: two half-batch momenta
            st = s.st[k]; G1 = s.g1[k]; G2 = G - G1
            if "m1" not in st: st["m1"] = torch.zeros_like(G); st["m2"] = torch.zeros_like(G)
            st["m1"].mul_(b).add_(G1); st["m2"].mul_(b).add_(G2)
            u1 = G1 + b * st["m1"]; u2 = G2 + b * st["m2"]; u = u1 + u2; d = (u1 - u2).float().cpu()
            U, S, Vh = s.svd(u); e = a.k2 or 0.9
            if R == "snriso":                          # one noise level per matrix
                nz = d.flatten(1).pow(2).mean(1)
                st["nz"] = nz if "nz" not in st else e * st["nz"] + (1 - e) * nz
                n = st["nz"][:, None].expand_as(S)
            else:                                      # Kronecker noise model per singular direction
                A = d @ d.transpose(-2, -1); B = d.transpose(-2, -1) @ d
                st["A"] = A if "A" not in st else e * st["A"] + (1 - e) * A
                st["B"] = B if "B" not in st else e * st["B"] + (1 - e) * B
                tr = st["A"].diagonal(dim1=-2, dim2=-1).sum(-1)[:, None]
                nu = torch.einsum("lai,lab,lbi->li", U, st["A"], U); nv = torch.einsum("lia,lab,lib->li", Vh, st["B"], Vh)
                n = nu * nv / tr.clamp_min(1e-30)
            r = (1 - a.k * n / S.pow(2).clamp_min(1e-30)).clamp(0, 1)
            if a.diag and s.t % 50 == 0: s.diag.append([s.t, k, round(float(r.mean()), 3), round(float((r * S).sum() / S.sum()), 3)])
            out = (U * r[:, None, :]) @ Vh
            return out.to(G.device)
        u = G + b * mo
        if R in ("damp", "stm", "scaut", "svdmuon"):
            U, S, Vh = s.svd(u); smax = S[:, :1]
            if R == "svdmuon": r = torch.ones_like(S)
            elif R == "damp": r = (1 - (a.k * smax).pow(2) / S.pow(2).clamp_min(1e-30)).clamp(0, 1)
            elif R == "stm": r = (S / (a.k * smax)).clamp(max=1)
            else:                                      # spectral cautious: drop directions the current gradient opposes
                ref = G if a.k2 == 0 else mo
                c = torch.einsum("lai,lab,lib->li", U, ref.float().cpu(), Vh)
                r = (c > 0).float()
                if a.k > 0: r = r * (r.shape[1] / r.sum(1, keepdim=True).clamp_min(1)) ** (0.5 * a.k)
                if a.diag and s.t % 50 == 0: s.diag.append([s.t, k, round(float((c > 0).float().mean()), 3)])
            return ((U * r[:, None, :]) @ Vh).to(G.device)
        if R == "mult":                                # multiplicative Muon: dW = W * polar(W^T u) or polar(u W^T) * W (smaller side)
            o, i = w.shape[1], w.shape[2]
            if o >= i: return w @ ns(w.transpose(-2, -1) @ u)
            return ns(u @ w.transpose(-2, -1)) @ w
        if R == "rprop":                               # Rprop gains on Muon's update, renormalized to mean 1 per matrix
            O = ns(u); st = s.st[k]
            if "g" not in st: st["g"] = torch.ones_like(O); st["prev"] = O.sign()
            agree = O.sign() * st["prev"]
            st["g"].mul_(torch.where(agree > 0, 1 + a.k, 1 - a.k)).clamp_(0.1, 10)
            st["g"].div_(st["g"].mean(dim=(-2, -1), keepdim=True)); st["prev"] = O.sign()
            if a.k2 > 0: return O * st["g"] / (O * st["g"]).norm(dim=(-2, -1), keepdim=True) * O.norm(dim=(-2, -1), keepdim=True)
            return O * st["g"]
        if R == "ecaut":                               # elementwise cautious mask on the Muon output (published idea)
            O = ns(u); msk = (O * G > 0).float()
            return O * msk / msk.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-3)
        raise ValueError(R)

    def decay(s, k, w, lr, O=None):
        if a.wd <= 0: return
        if a.wdrule == "plain": w.mul_(1 - lr * a.wd); return
        if a.wdrule == "prod":                     # decay the product o@v and down@up; other matrices get plain decay (k2 = their share)
            pr = {"v": ("o", 0), "o": ("v", 1), "up": ("down", 0), "down": ("up", 1)}.get(k)
            if pr is None: w.mul_(1 - lr * a.wd * a.k2); return
            p_ = s.P[pr[0]]
            if pr[1] == 0: g = p_.transpose(-2, -1) @ (p_ @ w); n = p_.pow(2).sum((-2, -1), keepdim=True) / p_.shape[-1]   # w = A (inner), p_ = B
            else: g = (w @ p_) @ p_.transpose(-2, -1); n = p_.pow(2).sum((-2, -1), keepdim=True) / p_.shape[-2]           # w = B (outer), p_ = A
            w.sub_(lr * a.wd * g / n); return
        if a.wdrule == "ecaut":                    # Cautious Weight Decay (2510.12402): decay only where update and weight share a sign
            w.sub_(lr * a.wd * w * (O * w > 0)); return
        if a.wdrule == "scaut":                    # spectral version: decay singular direction i only if the update also shrinks it
            U, S, Vh = s.svd(w); c = torch.einsum("lai,lab,lib->li", U, O.float().cpu(), Vh)
            keep = (c > 0).float() if a.k2 == 0 else torch.sigmoid(c / (a.k2 * c.abs().mean(1, keepdim=True)))
            dS = lr * a.wd * S * keep; w.sub_(((U * dS[:, None, :]) @ Vh).to(w.device))
            if a.diag and s.t % 50 == 0: s.diag.append([s.t, k, round(float(keep.mean()), 3)])
            return
        if a.wdrule == "mean":                     # decay toward the mean of this matrix type across layers (k2 = share of plain decay toward 0)
            m = w.mean(0, keepdim=True); w.sub_(lr * a.wd * ((w - m) + a.k2 * m)); return
        U, S, Vh = s.svd(w)
        c = S.mean(1, keepdim=True)
        if a.wdrule == "polar": S2 = S - lr * a.wd * (S - c)          # pull every singular value toward the mean one
        elif a.wdrule == "topcap": S2 = S - lr * a.wd * (S - c).clamp_min(0)   # shrink only singular values above the mean
        else: raise ValueError(a.wdrule)
        w.copy_(((U * S2[:, None, :]) @ Vh).to(w.device))

    @torch.no_grad()
    def step(s):
        s.t += 1; lr = a.lr * s.sc
        joint = {}
        if a.rule in ("neuron", "neuron2"):           # one Newton-Schulz per MLP over each neuron's [gate row, up row, down column]
            us = {}
            for k in (("gate", "up", "down") if a.rule == "neuron" else ("gate", "up")):
                w = s.P[k]; s.mom[k].mul_(a.beta).add_(w.grad); us[k] = w.grad + a.beta * s.mom[k]
            parts = [us["gate"], us["up"]] + ([us["down"].transpose(-2, -1)] if a.rule == "neuron" else [])
            J = ns(torch.cat(parts, -1)); d = s.m.d
            joint["gate"], joint["up"] = J[..., :d] * a.k ** 0.5 if a.k else J[..., :d], J[..., d:2 * d] * a.k ** 0.5 if a.k else J[..., d:2 * d]
            if a.rule == "neuron": joint["down"] = J[..., 2 * d:].transpose(-2, -1) * (a.k ** 0.5 if a.k else 1)
        for k, w in s.P.items():
            G = w.grad; mo = s.mom[k]
            if k in joint:
                O = joint[k]; s.decay(k, w, lr); w.add_(O, alpha=-lr * max(1, w.shape[1] / w.shape[2]) ** 0.5); continue
            if a.rule == "srestart" and s.t > 1:       # drop momentum directions the new gradient opposes
                U, S, Vh = s.svd(mo); c = torch.einsum("lai,lab,lib->li", U, G.float().cpu(), Vh)
                cut = (c < 0).float() * a.k
                if a.diag and s.t % 50 == 0: s.diag.append([s.t, k, round(float((c < 0).float().mean()), 3), round(float(((c < 0).float() * S).sum() / S.sum()), 3)])
                mo.sub_(((U * (S * cut)[:, None, :]) @ Vh).to(mo.device))
            elif a.rule == "erestart" and s.t > 1:     # elementwise version
                mo.mul_(torch.where(mo * G < 0, 1 - a.k, 1.0))
            if a.rule == "gnorm":                      # normalize each layer's gradient before it enters momentum
                n2 = G.flatten(1).pow(2).sum(1)[:, None, None]
                if a.k > 0:                            # NovoGrad-style EMA of the squared norm
                    v = s.st[k].get("v"); v = n2 if v is None else a.k * v + (1 - a.k) * n2; s.st[k]["v"] = v
                    G = G / (v.sqrt() + 1e-12)
                else: G = G / (n2.sqrt() + 1e-12)
            mo.mul_(a.beta).add_(G)
            O = s.direction(k, w, G, mo) if a.rule not in ("neuron", "neuron2") else ns(G + a.beta * mo)
            s.decay(k, w, lr, O)
            w.add_(O, alpha=-lr * max(1, w.shape[1] / w.shape[2]) ** 0.5)
        if a.bal and s.t % a.bal == 0: s.rebalance()

    @torch.no_grad()
    def rebalance(s):
        """Exact symmetry: scale row j of the input matrix by c and column j of the output matrix by 1/c."""
        pairs = ([("up", "down")] if "mlp" in a.balpairs else []) + ([("v", "o")] if "attn" in a.balpairs else [])
        for a_, b_ in pairs:
            A, B = s.P[a_], s.P[b_]
            ra, rb = A.norm(dim=2), B.norm(dim=1)                     # (layers, rows of A) and (layers, cols of B)
            c = (rb / ra.clamp_min(1e-8)) ** (0.5 * a.balk)
            A.mul_(c[:, :, None]); B.div_(c[:, None, :])
            if a.balmom: s.mom[a_].div_(c[:, :, None]); s.mom[b_].mul_(c[:, None, :])
            if a.diag and s.t % 50 == 0: s.diag.append([s.t, a_, round(float(c.log().abs().mean()), 4)])


def evaluate(m):
    m.eval(); x = torch.tensor(val, device=DEV); tot = 0.0
    with torch.no_grad():
        for xc in x.split(50): tot += F.cross_entropy(m(xc[:, :-1]).reshape(-1, V).float(), xc[:, 1:].reshape(-1), reduction="sum").item()
    m.train(); return tot / (x.shape[0] * (x.shape[1] - 1))


def bdiag(m):
    ref = look[train_tok[:a.bdiag * a.batch * a.L].reshape(-1, a.L)] if a.bdiag > 1 else np.asarray(UNIQ)
    cnt = np.bincount(ref[:, 1:].reshape(-1), minlength=V); out = {}
    m.eval()
    with torch.no_grad():
        x = torch.tensor(val, device=DEV); tg = x[:, 1:].reshape(-1)
        ce = F.cross_entropy(m(x[:, :-1]).reshape(-1, V).float(), tg, reduction="none").cpu().numpy(); c = cnt[tg.cpu().numpy()]
        for lo, hi, nm in [(0, 10, "c<10"), (10, 100, "c<100"), (100, 1000, "c<1k"), (1000, 10**12, "c1k+")]:
            k = (c >= lo) & (c < hi); out[nm] = [round(float(ce[k].mean()), 3) if k.any() else None, round(float(k.mean()), 3)]
        tx = torch.tensor(np.asarray(UNIQ)[:400], device=DEV); ttg = tx[:, 1:].reshape(-1)
        tce = F.cross_entropy(m(tx[:, :-1]).reshape(-1, V).float(), ttg, reduction="none").cpu().numpy(); tc = cnt[ttg.cpu().numpy()]
        out["train"] = round(float(tce.mean()), 3); T1 = a.L - 1
        vp, tp = ce.reshape(-1, T1), tce.reshape(-1, T1)
        out["pos"] = [[p0, round(float(vp[:, p0:p1].mean()), 3), round(float(tp[:, p0:p1].mean()), 3)] for p0, p1 in [(0, 4), (4, 16), (16, 40), (40, T1)]]
        for lo, hi, nm in [(0, 100, "tr<100"), (100, 1000, "tr<1k"), (1000, 10**12, "tr1k+")]:
            k = (tc >= lo) & (tc < hi); out[nm] = round(float(tce[k].mean()), 3) if k.any() else None
    m.train(); return out


def groups_of(m, g):
    """(index or None, tensor) pairs for a named parameter group."""
    if g == "emb": return [(None, m.emb.weight)]
    if g == "head": return [(None, m.head.weight)]
    if g == "attn": return [(None, m.P[k]) for k in ("q", "k", "v", "o")]
    if g == "mlp": return [(None, m.P[k]) for k in ("gate", "up", "down")]
    if g == "norm": return [(None, w) for w in (m.n1, m.n2, m.qn, m.kn, m.norm.weight)]
    if g.startswith("l"): i = int(g[1:]); return [(i, m.P[k]) for k in MATS] + [(i, w) for w in (m.n1, m.n2, m.qn, m.kn)]
    raise ValueError(g)


def main(OptClass=Opt):
    m = Model(V, a.width, a.layers, a.heads).to(DEV)
    rest = [w for n, w in m.named_parameters() if not n.startswith("P.")]
    opt = OptClass(m); adam = torch.optim.Adam(rest, lr=a.elr, betas=(a.ab1, a.ab2), eps=a.eps)
    for g in adam.param_groups: g["base"] = g["lr"]
    EMAS = [float(z) for z in a.ema.split(",") if z]; emaw = []
    import copy
    T = copy.deepcopy(m).eval() if a.distill > 0 else None
    if T is not None and a.teacher: T.load_state_dict(torch.load(a.teacher))
    t0 = time.time(); W = max(1, int(a.warm * a.steps)); C = a.cool * a.steps
    TOT = a.steps * a.batch; BS = []
    if a.b0:
        n0 = int(a.rampf * TOT) // a.b0; BS = [a.b0] * n0 + [a.batch] * ((TOT - n0 * a.b0) // a.batch)
    else: BS = [a.batch] * a.steps
    if a.inner > 1: BS = [b for b in BS for _ in range(a.inner)]; REP = a.inner
    else: REP = 1
    NS = len(BS); W = max(1, int(a.warm * NS)); C = a.cool * NS; ptr = 0
    CURVE, MID = [], []
    REST = set(rest); HD = {}; HDLOG = []
    GM = []
    for kv in [z for z in a.gmult.split(",") if z]:
        g_, mu = kv.split("="); mu = float(mu)
        if mu != 1.0: GM += [(k_, w_, mu) for k_, w_ in groups_of(m, g_)]
    for step in range(NS):
        bs = BS[step]; fl = (bs / a.batch) ** a.rlr
        if a.restart > 0:
            R = int(a.restart * NS); rc = a.cool if a.rcool < 0 else a.rcool
            r1 = rc if a.rcool1 < 0 else a.rcool1
            if step < R: sc = min((step + 1) / W, 1.0, (R - step) / (max(r1, 1e-9) * R))
            else: sc = a.rpeak * min((step - R + 1) / max(1, int(a.rewarm * NS)), 1.0, (NS - step) / (rc * (NS - R)))
            sc *= fl
        else: sc = min((step + 1) / W, 1.0, (NS - step) / C if C > 0 else 1.0) * fl
        opt.sc = sc
        for g in adam.param_groups: g["lr"] = g["base"] * sc
        x = torch.tensor(rows[ptr:ptr + bs], device=DEV)
        if (step + 1) % REP == 0: ptr += bs
        if a.rule.startswith("snr"):                  # two half-batch passes; the first half's gradient is kept
            h = a.batch // 2
            loss = 0.5 * F.cross_entropy(m(x[:h, :-1]).reshape(-1, V).float(), x[:h, 1:].reshape(-1)); loss.backward()
            opt.g1 = {k: w.grad.detach().clone() for k, w in m.P.items()}
            l2 = 0.5 * F.cross_entropy(m(x[h:, :-1]).reshape(-1, V).float(), x[h:, 1:].reshape(-1)); l2.backward(); loss = loss + l2
        elif T is not None and step >= int(a.dstart * a.steps):
            lg = m(x[:, :-1]).reshape(-1, V).float(); ce = F.cross_entropy(lg, x[:, 1:].reshape(-1))
            with torch.no_grad(): pt = F.softmax(T(x[:, :-1]).reshape(-1, V).float(), -1)
            kd = -(pt * F.log_softmax(lg, -1)).sum(-1).mean()
            ((1 - a.distill) * ce + a.distill * kd).backward(); loss = ce
        elif a.micro > 1:
            PR = list(m.parameters()); GS = []; loss = 0
            for xc in x.chunk(a.micro):
                l_ = F.cross_entropy(m(xc[:, :-1]).reshape(-1, V).float(), xc[:, 1:].reshape(-1)); l_.backward()
                GS.append([w.grad.detach().clone() for w in PR]); m.zero_grad(set_to_none=True); loss = loss + l_.detach() / a.micro
            if a.mmode == "acc":                       # plain gradient accumulation (= the full batch)
                for j, w in enumerate(PR): w.grad = sum(G[j] for G in GS) / a.micro
                opt.step(); adam.step(); m.zero_grad(set_to_none=True)
            elif a.mmode == "seq":
                opt.sc = sc * a.mlr
                for g in adam.param_groups: g["lr"] = g["base"] * sc * a.mlr
                for G in GS:
                    for w, gg in zip(PR, G): w.grad = gg
                    opt.step(); adam.step(); m.zero_grad(set_to_none=True)
            else:                                      # mix
                PM = set(id(w) for w in m.P.values())
                if a.mmode == "mixsame": GM = [sum(G[j] for G in GS) / a.micro for j in range(len(PR))]; GS = [GM] * a.micro
                for G in GS[:-1]:
                    for w, gg in zip(PR, G):
                        if id(w) not in PM: w.grad = gg
                    for g in adam.param_groups: g["lr"] = g["base"] * sc * a.mlr
                    adam.step(); m.zero_grad(set_to_none=True)
                for j, w in enumerate(PR):
                    w.grad = sum(G[j] for G in GS) / a.micro if id(w) in PM else GS[-1][j]
                opt.step(); adam.step(); m.zero_grad(set_to_none=True)
        else:
            loss = F.cross_entropy(m(x[:, :-1]).reshape(-1, V).float(), x[:, 1:].reshape(-1), label_smoothing=a.ls); loss.backward()
        if step % 50 == 0 and not math.isfinite(loss.item()): break
        CURVE.append(loss.item())
        if a.freeze and step < int(a.ffrac * NS):
            for k_, w_ in groups_of(m, a.freeze):
                if w_.grad is not None:
                    if k_ is None: w_.grad = None if w_ in REST else w_.grad.zero_()
                    else: w_.grad[k_].zero_()
        if a.hd > 0:
            if not HD: HD.update({g_: [1.0, None] for g_ in a.hdg.split(",")})
            for g_, st_ in HD.items():
                ws_ = [w_ for _, w_ in groups_of(m, g_)]
                if st_[1] is not None and all(w_.grad is not None for w_ in ws_):
                    gg = torch.cat([w_.grad.flatten() for w_ in ws_]); dd = torch.cat([d_.flatten() for d_ in st_[1]])
                    c_ = float(gg @ dd / (gg.norm() * dd.norm() + 1e-12)); st_[0] *= math.exp(-a.hd * c_)
                st_.append([w_.detach().clone() for w_ in ws_])
        FR = []
        if a.freeze and a.framp > 0 and int(a.ffrac * NS) <= step < int((a.ffrac + a.framp) * NS):
            rf = (step - int(a.ffrac * NS) + 1) / max(1, int(a.framp * NS)); FR = [(k_, w_, rf) for k_, w_ in groups_of(m, a.freeze)]
        if GM or FR: old = {id(w_): w_.detach().clone() for _, w_, _ in GM + FR}
        if a.micro <= 1: opt.step(); adam.step(); m.zero_grad(set_to_none=True)
        if GM or FR:
            with torch.no_grad():
                for k_, w_, mu in GM + FR:
                    o_ = old[id(w_)]
                    if k_ is None: w_.copy_(o_ + mu * (w_ - o_))
                    else: w_[k_].copy_(o_[k_] + mu * (w_[k_] - o_[k_]))
        if a.hd > 0:
            with torch.no_grad():
                for g_, st_ in HD.items():
                    ws_ = [w_ for _, w_ in groups_of(m, g_)]; o_ = st_.pop()
                    for w_, ow in zip(ws_, o_): w_.copy_(ow + st_[0] * (w_ - ow))
                    st_[1] = [w_ - ow for w_, ow in zip(ws_, o_)]
            if step % 50 == 0 or step == NS - 1: HDLOG.append([step] + [round(st_[0], 2) for st_ in HD.values()])
        if a.restart > 0 and step == int(a.restart * NS) - 1: MID.append(evaluate(m))
        if a.rnoise > 0 and a.ub and step >= a.ub:
            with torch.no_grad():
                if "RN" not in globals():
                    cc = np.bincount(np.asarray(UNIQ).reshape(-1), minlength=V).astype(np.float64)
                    globals()["RN"] = torch.tensor(1 / np.sqrt(cc + 1), dtype=torch.float32, device=DEV)[:, None]
                for w in (m.emb.weight, m.head.weight):
                    w.add_(torch.randn_like(w) * RN * (a.rnoise * a.elr * sc) * w.pow(2).mean().sqrt())
        if a.ewd > 0:
            with torch.no_grad():
                if a.cwd:
                    if step == 0:
                        cc = np.bincount(np.asarray(UNIQ).reshape(-1), minlength=V).astype(np.float64); cbar = (cc * cc).sum() / cc.sum()
                        RW = torch.tensor(np.minimum((cbar / (cc + 1)) ** a.cwd, a.cwdmax), dtype=torch.float32, device=DEV)[:, None]
                    f = (1 - (a.elr * sc * a.ewd * RW)).clamp_min(0); m.emb.weight.mul_(f); m.head.weight.mul_(f)
                else: m.emb.weight.mul_(1 - a.elr * sc * a.ewd); m.head.weight.mul_(1 - a.elr * sc * a.ewd)
        if T is not None and not a.teacher:
            with torch.no_grad(): torch._foreach_lerp_(list(T.parameters()), [w.detach() for w in m.parameters()], 1 - a.tdecay)
        if EMAS and step >= int(a.emastart * a.steps):
            with torch.no_grad():
                cur = [w.detach() for w in m.parameters()]
                if not emaw: emaw.extend([[c.clone() for c in cur] for _ in EMAS])
                else:
                    for dcy, E in zip(EMAS, emaw): torch._foreach_lerp_(E, cur, 1 - dcy)
    v = evaluate(m) if math.isfinite(loss.item()) else float("nan")
    emav = {}
    if EMAS and math.isfinite(v):
        keep = [w.detach().clone() for w in m.parameters()]
        for dcy, E in zip(EMAS, emaw):
            with torch.no_grad():
                for w, e in zip(m.parameters(), E): w.copy_(e)
            emav[str(dcy)] = round(evaluate(m), 4)
            if a.emarescale != "none":
                with torch.no_grad():
                    cur = dict(zip([n for n, _ in m.named_parameters()], keep))
                    for n, w in m.named_parameters():
                        if not n.startswith("P."): continue
                        c = cur[n].float()
                        if a.emarescale == "fro":
                            w.mul_(c.norm(dim=(-2, -1), keepdim=True) / w.float().norm(dim=(-2, -1), keepdim=True))
                        else:
                            U, S, Vh = torch.linalg.svd(w.float().cpu(), full_matrices=False); Sc = torch.linalg.svdvals(c.cpu())
                            w.copy_((U * Sc[:, None, :]) @ Vh)
                emav[str(dcy) + a.emarescale] = round(evaluate(m), 4)
        if a.save and min(emav.values()) < v: torch.save(m.state_dict(), a.save); a.save = ""
        with torch.no_grad():
            for w, k in zip(m.parameters(), keep): w.copy_(k)
    if a.save: torch.save(m.state_dict(), a.save)
    res = dict(tag=a.tag, args=vars(a), body=m.body_params(), tpw=round(need / m.body_params(), 1), s=round(time.time() - t0, 1), val=round(v, 4))
    if opt.diag: res["diag"] = opt.diag
    if HDLOG: res["hd"] = HDLOG; print("hd", HDLOG[-1])
    sm = np.convolve(np.array(CURVE), np.ones(20) / 20, mode="valid") if len(CURVE) >= 20 else np.array(CURVE)
    res["curve"] = [round(float(z), 3) for z in sm[::max(1, len(sm) // 40)]]
    if MID:
        R = int(a.restart * NS); res["mid"] = round(MID[0], 4)
        pre = float(sm[max(0, R - 20)]); post = sm[max(0, R - 19):]
        res["spike"] = round(float(post.max()) - pre, 3); res["recover_steps"] = int(np.argmax(post[np.argmax(post):] <= pre)) if (post[np.argmax(post):] <= pre).any() else -1
    if a.bdiag and math.isfinite(v): res["bd"] = bdiag(m); print(res["bd"], flush=True)
    if emav: res["ema"] = emav
    with open(a.out, "a") as fo: fo.write(json.dumps(res) + "\n")
    print(f"{a.tag}: val {v:.4f}  ({res['s']}s, {res['tpw']} tok/w)" + (f"  mid {res['mid']} spike {res['spike']} recover {res['recover_steps']}" if MID else "") + (f"  ema {emav}" if emav else ""), flush=True)


if __name__ == "__main__":
    main()
