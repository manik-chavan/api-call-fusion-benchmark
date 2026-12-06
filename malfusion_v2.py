#!/usr/bin/env python3
"""
Experiment code for:
  M. K. Chavan and A. K. Yadav, "Rethinking Sequence-Graph Fusion and Adversarial Training for
  API-Call Malware Detection: A Deduplicated, Statistically Validated Benchmark" (submitted to the
  Journal of Cybersecurity and Privacy, MDPI).

What it runs (per dataset, per seed):
  * fusion ablation   : sequence only (CNN-LSTM), graph descriptors only (MLP), concatenation,
                        gated fusion, cross-modal dual attention (CMDA)
  * training schemes  : CMDA + FGSM-AT, CMDA + ACJT (labelled "MalFusion (CMDA + ACJT)" in the
                        result files; "CMDA + ACJT" in the paper), CMDA + PGD-AT, CMDA + TRADES
  * further detectors : BiLSTM-attention, TextCNN, Transformer encoder, GCN on the API
                        transition graph; random forest and logistic regression on TF-IDF n-grams
  * attacks           : white-box PGD-10 in embedding/descriptor space (eps 0.05/0.10/0.20/0.30)
                        black-box API insertion of benign-indicative calls (10/20/30 %), binary only
  * statistics        : 10 repeated stratified 70/15/15 splits, Wilcoxon signed-rank tests across
                        splits, pooled McNemar tests on test predictions

Datasets (CSV files expected in --data_dir, see data/README.md):
  oliveira   dynamic_api_call_sequence_per_malware_100_0_306.csv  (hash, t_0..t_99, malware)
  malbehavd  malbehavd_v1.csv          (id, label 0/1, seq = space-separated API names)
  malapi     malapi2019_first100.csv   (id, label = family name, seq)   -> 8-class task

Usage (GPU recommended):
  python malfusion_v2.py --data_dir data --out results
  python malfusion_v2.py --data_dir data --out results --summarize
Re-running continues where it stopped (finished runs are skipped).
"""
import argparse, json, math, os, random, sys, time, warnings
from collections import Counter

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
L = 100                      # sequence length
PAD = 0

# ============================================================================ data
def load_dataset(name, data_dir):
    if name == "oliveira":
        df = pd.read_csv(os.path.join(data_dir, "dynamic_api_call_sequence_per_malware_100_0_306.csv"))
        tcols = [f"t_{i}" for i in range(L)]
        seqs = [" ".join(str(int(v)) for v in r) for r in df[tcols].to_numpy()]
        labels = df["malware"].astype(int).tolist(); task = "binary"; classes = ["benign", "malware"]
    elif name == "malbehavd":
        df = pd.read_csv(os.path.join(data_dir, "malbehavd_v1.csv"))
        seqs = df["seq"].astype(str).tolist(); labels = df["label"].astype(int).tolist()
        task = "binary"; classes = ["benign", "malware"]
    elif name == "malapi":
        df = pd.read_csv(os.path.join(data_dir, "malapi2019_first100.csv"))
        classes = sorted(df["label"].unique())
        seqs = df["seq"].astype(str).tolist(); labels = [classes.index(c) for c in df["label"]]
        task = "multi"
    else:
        raise ValueError(name)
    raw_n = len(seqs)
    d = pd.DataFrame({"seq": seqs, "y": labels})
    d = d.drop_duplicates(["seq", "y"])
    n_dup = raw_n - len(d)
    conflict = d.duplicated("seq", keep=False)
    d = d[~conflict].reset_index(drop=True)
    toks = [s.split()[:L] for s in d["seq"]]
    vocab = {a: i + 1 for i, a in enumerate(sorted(set(t for s in toks for t in s)))}
    X = np.zeros((len(toks), L), dtype=np.int64)
    for i, s in enumerate(toks):
        X[i, :len(s)] = [vocab[t] for t in s]
    y = d["y"].to_numpy(dtype=np.int64)
    info = dict(dataset=name, task=task, classes=classes, raw=raw_n, duplicates_removed=int(n_dup),
                conflicting_removed=int(conflict.sum()), used=int(len(y)), vocab=len(vocab),
                class_counts={classes[k]: int(v) for k, v in sorted(Counter(y.tolist()).items())},
                mean_len=float((X != PAD).sum(1).mean()))
    return X, y, vocab, info


def split(y, seed):
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(y))
    tr, tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)
    va, te = train_test_split(tmp, test_size=0.50, stratify=y[tmp], random_state=seed)
    return tr, va, te


# ------------------------------------------------------------------ graph views
GF = ["n_nodes", "n_edges", "density", "max_in_degree", "max_pagerank", "has_cycle"]

def graph_feats(seq):
    import networkx as nx
    s = [int(a) for a in seq if a != PAD]
    G = nx.DiGraph(); G.add_nodes_from(set(s))
    G.add_edges_from(zip(s[:-1], s[1:]))
    n, m = G.number_of_nodes(), G.number_of_edges()
    if n == 0: return [0, 0, 0, 0, 0, 0]
    pr = max(nx.pagerank(G, max_iter=200).values()) if n > 1 else 1.0
    return [n, m, m / (n * (n - 1)) if n > 1 else 0.0, max(dict(G.in_degree()).values()),
            pr, float(not nx.is_directed_acyclic_graph(G))]

def graph_matrix(X):
    return np.array([graph_feats(s) for s in X], dtype=np.float32)

def node_graph(X):
    """per-sample node list (unique APIs, first-occurrence order) + transition adjacency (uint8)"""
    N = np.zeros((len(X), L), dtype=np.int64)
    A = np.zeros((len(X), L, L), dtype=np.uint8)
    for i, seq in enumerate(X):
        s = [int(a) for a in seq if a != PAD]
        pos = {}
        for a in s:
            if a not in pos: pos[a] = len(pos)
        for a, p in pos.items(): N[i, p] = a
        for a, b in zip(s[:-1], s[1:]):
            A[i, pos[a], pos[b]] = 1
    return N, A


# ------------------------------------------------------------- API insertion
def benign_indicative(Xtr, ytr, k=20):
    cb = Counter(Xtr[ytr == 0].ravel().tolist()); cm = Counter(Xtr[ytr == 1].ravel().tolist())
    cb.pop(PAD, None); cm.pop(PAD, None)
    nb, nm = max(1, sum(cb.values())), max(1, sum(cm.values()))
    lo = {a: math.log((cb[a] / nb + 1e-6) / (cm[a] / nm + 1e-6)) for a in set(cb) | set(cm)}
    return np.array(sorted(lo, key=lo.get, reverse=True)[:k])

def insert_apis(seq, rate, cand, rng):
    """insert round(rate*len) benign-indicative calls at random positions, keep the original calls
    and their order, avoid immediate repeats, cut back to L calls"""
    s = [int(a) for a in seq if a != PAD]
    for _ in range(int(round(rate * len(s)))):
        for _t in range(20):
            p = int(rng.integers(0, len(s) + 1)); a = int(rng.choice(cand))
            if (p == 0 or s[p - 1] != a) and (p == len(s) or s[p] != a):
                s.insert(p, a); break
    out = np.zeros(L, dtype=np.int64); s = s[:L]; out[:len(s)] = s
    return out


# ========================================================================= metrics
def metrics(task, y, prob):
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef,
                                 roc_auc_score, recall_score)
    if task == "binary":
        pred = (prob >= 0.5).astype(int)
        out = dict(accuracy=accuracy_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred),
                   macro_f1=f1_score(y, pred, average="macro", zero_division=0),
                   mcc=matthews_corrcoef(y, pred),
                   malware_recall=recall_score(y, pred, pos_label=1, zero_division=0),
                   benign_recall=recall_score(y, pred, pos_label=0, zero_division=0))
        try: out["roc_auc"] = roc_auc_score(y, prob)
        except ValueError: out["roc_auc"] = float("nan")
    else:
        pred = prob.argmax(1)
        out = dict(accuracy=accuracy_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred),
                   macro_f1=f1_score(y, pred, average="macro", zero_division=0), mcc=matthews_corrcoef(y, pred))
        try: out["roc_auc"] = roc_auc_score(y, prob, multi_class="ovr", average="macro")
        except ValueError: out["roc_auc"] = float("nan")
    return {k: float(v) for k, v in out.items()}, pred


# ========================================================================== models
def build_torch():
    import torch, torch.nn as nn, torch.nn.functional as F
    from torch.nn.utils.rnn import pack_padded_sequence

    class Temporal(nn.Module):           # CNN-LSTM sequence branch (Section 3.3)
        def __init__(s, emb=64, filters=64, k=3, lstm=128, d=64):
            super().__init__()
            s.conv = nn.Conv1d(emb, filters, k, padding=k // 2); s.pool = nn.MaxPool1d(2)
            s.lstm = nn.LSTM(filters, lstm, batch_first=True); s.out = nn.Linear(lstm, d)
        def forward(s, e, lengths):
            h = s.pool(F.relu(s.conv(e.transpose(1, 2)))).transpose(1, 2)
            l2 = torch.clamp((lengths + 1) // 2, min=1, max=h.size(1)).cpu()
            _, (hn, _) = s.lstm(pack_padded_sequence(h, l2, batch_first=True, enforce_sorted=False))
            return F.relu(s.out(hn[-1]))

    class MalFusion(nn.Module):
        """fusion in {'temporal','graph','concat','gated','cmda'}"""
        uses_graph = True; kind = "seq"
        def __init__(s, V, n_out, fusion="cmda", n_g=6, d=64, dropout=0.3):
            super().__init__()
            s.fusion, s.d = fusion, d
            s.emb = nn.Embedding(V + 1, 64, padding_idx=PAD)
            s.uses_graph = fusion != "temporal"
            if fusion != "graph": s.temporal = Temporal(d=d)
            if fusion != "temporal":
                s.gmlp = nn.Sequential(nn.Linear(n_g, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU())
            if fusion == "cmda":                                   # CMDA, Equation (1) of the paper
                s.Wq = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(2)])
                s.Wk = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(2)])
                s.Wv = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(2)])
            if fusion == "gated": s.gate = nn.Linear(2 * d, d)
            fin = 2 * d if fusion in ("concat", "cmda") else d
            s.WF = nn.Linear(fin, d); s.drop = nn.Dropout(dropout); s.head = nn.Linear(d, n_out)
            s.last_alpha = None
        def forward(s, x, g, e=None, feats=False):
            fT = fG = None
            if s.fusion != "graph":
                if e is None: e = s.emb(x)
                fT = s.temporal(e, (x != PAD).sum(1))
            if s.fusion != "temporal": fG = s.gmlp(g)
            if s.fusion == "temporal": h = fT
            elif s.fusion == "graph": h = fG
            elif s.fusion == "concat": h = torch.cat([fT, fG], 1)
            elif s.fusion == "gated":
                z = torch.sigmoid(s.gate(torch.cat([fT, fG], 1))); h = z * fT + (1 - z) * fG
            else:
                f = [fT, fG]
                K = torch.stack([s.Wk[i](f[i]) for i in range(2)], 1)          # (B,2,d)
                Vv = torch.stack([s.Wv[i](f[i]) for i in range(2)], 1)
                zs, al = [], []
                for m in range(2):
                    q = s.Wq[m](f[m]).unsqueeze(1)                              # (B,1,d)
                    a = torch.softmax(q @ K.transpose(1, 2) / math.sqrt(s.d), -1)
                    zs.append((a @ Vv).squeeze(1)); al.append(a.squeeze(1))
                s.last_alpha = torch.stack(al, 1).detach()                     # (B,2 queries,2 keys)
                h = torch.cat([fT + zs[0], fG + zs[1]], 1)
            out = s.head(s.drop(F.relu(s.WF(h))))
            return (out, fT, fG) if feats else out

    class BiLSTMAtt(nn.Module):
        uses_graph = False; kind = "seq"
        def __init__(s, V, n_out, d=64):
            super().__init__()
            s.emb = nn.Embedding(V + 1, 64, padding_idx=PAD)
            s.lstm = nn.LSTM(64, 128, batch_first=True, bidirectional=True)
            s.att = nn.Linear(256, 1); s.fc = nn.Linear(256, d); s.head = nn.Linear(d, n_out); s.drop = nn.Dropout(0.3)
        def forward(s, x, g, e=None):
            if e is None: e = s.emb(x)
            h, _ = s.lstm(e); mask = (x != PAD)
            w = s.att(torch.tanh(h)).squeeze(-1).masked_fill(~mask, -1e9)
            c = (torch.softmax(w, 1).unsqueeze(-1) * h).sum(1)
            return s.head(s.drop(F.relu(s.fc(c))))

    class TextCNN(nn.Module):
        uses_graph = False; kind = "seq"
        def __init__(s, V, n_out, d=64):
            super().__init__()
            s.emb = nn.Embedding(V + 1, 64, padding_idx=PAD)
            s.convs = nn.ModuleList([nn.Conv1d(64, 100, k, padding=k // 2) for k in (3, 4, 5)])
            s.fc = nn.Linear(300, d); s.head = nn.Linear(d, n_out); s.drop = nn.Dropout(0.3)
        def forward(s, x, g, e=None):
            if e is None: e = s.emb(x)
            mask = (x != PAD).unsqueeze(1)
            hs = [F.relu(c(e.transpose(1, 2)))[:, :, :L].masked_fill(~mask, -1e9).max(2).values for c in s.convs]
            return s.head(s.drop(F.relu(s.fc(torch.cat(hs, 1)))))

    class TransformerDet(nn.Module):
        uses_graph = False; kind = "seq"
        def __init__(s, V, n_out, d=64):
            super().__init__()
            s.emb = nn.Embedding(V + 1, d, padding_idx=PAD); s.pos = nn.Parameter(torch.zeros(1, L, d))
            layer = nn.TransformerEncoderLayer(d, 4, 128, 0.1, batch_first=True)
            s.enc = nn.TransformerEncoder(layer, 2); s.fc = nn.Linear(d, d); s.head = nn.Linear(d, n_out); s.drop = nn.Dropout(0.3)
            nn.init.normal_(s.pos, std=0.02)
        def forward(s, x, g, e=None):
            if e is None: e = s.emb(x)
            mask = (x == PAD)
            h = s.enc(e + s.pos, src_key_padding_mask=mask)
            keep = (~mask).unsqueeze(-1).float()
            p = (h * keep).sum(1) / keep.sum(1).clamp(min=1)
            return s.head(s.drop(F.relu(s.fc(p))))

    class GCNDet(nn.Module):
        """3-layer GCN over the API transition graph (nodes = distinct APIs, node features =
        learned API embeddings), mean+max readout (DGCNN-style graph learner)"""
        uses_graph = False; kind = "graph"
        def __init__(s, V, n_out, d=64):
            super().__init__()
            s.emb = nn.Embedding(V + 1, 64, padding_idx=PAD)
            s.W = nn.ModuleList([nn.Linear(64, d), nn.Linear(d, d), nn.Linear(d, d)])
            s.fc = nn.Linear(2 * d * 3, d); s.head = nn.Linear(d, n_out); s.drop = nn.Dropout(0.3)
        def forward(s, x, A, e=None):
            if e is None: e = s.emb(x)
            mask = (x != PAD).float()
            A = A.float(); A = A + A.transpose(1, 2)
            A = (A > 0).float() + torch.diag_embed(mask)
            deg = A.sum(2).clamp(min=1); Dn = deg.pow(-0.5)
            An = Dn.unsqueeze(2) * A * Dn.unsqueeze(1)
            h, reads = e, []
            m = mask.unsqueeze(-1)
            for W in s.W:
                h = F.relu(An @ W(h)) * m
                reads += [(h.sum(1) / m.sum(1).clamp(min=1)), (h - (1 - m) * 1e9).max(1).values]
            return s.head(s.drop(F.relu(s.fc(torch.cat(reads, 1)))))

    return torch, nn, F, dict(MalFusion=MalFusion, BiLSTMAtt=BiLSTMAtt, TextCNN=TextCNN,
                              TransformerDet=TransformerDet, GCNDet=GCNDet)


# =========================================================== training / attacks
class Runner:
    def __init__(s, args, task, n_cls):
        s.torch, s.nn, s.F, s.M = build_torch()
        s.dev = "cuda" if s.torch.cuda.is_available() else "cpu"
        s.args, s.task, s.n_cls = args, task, n_cls
        s.n_out = 1 if task == "binary" else n_cls

    # ---- helpers
    def T(s, a, dt=None):
        return s.torch.as_tensor(a, dtype=dt or s.torch.float32, device=s.dev)

    def loss(s, logits, y, w=None, reduce=True):
        F = s.F
        if s.task == "binary":
            l = F.binary_cross_entropy_with_logits(logits.squeeze(1), y.float(), reduction="none")
        else:
            l = F.cross_entropy(logits, y, reduction="none")
        if w is not None: l = l * w[y]
        return l.mean() if reduce else l

    def prob(s, logits):
        return s.torch.sigmoid(logits.squeeze(1)) if s.task == "binary" else s.torch.softmax(logits, 1)

    def inputs(s, model, D, idx):
        """returns (x, g) tensors for the model kind"""
        if model.kind == "graph":
            return s.T(D["N"][idx], s.torch.long), s.T(D["A"][idx], s.torch.uint8)
        return s.T(D["X"][idx], s.torch.long), s.T(D["G"][idx])

    def perturb(s, model, x, g, y, eps, steps, mode="pgd", target=None, rand=True):
        """embedding/descriptor-space attack. mode 'pgd' maximises the task loss; 'kl' maximises
        divergence from target probabilities (TRADES). Returns (e_adv, g_adv)."""
        torch = s.torch
        with torch.no_grad():
            e0 = model.emb(x); sig = model.emb.weight.std()
            mask = (x != PAD).unsqueeze(-1).float()
        use_g = getattr(model, "uses_graph", False) and model.kind == "seq"
        eps_e = eps * sig; step_e = eps_e * (2.5 / steps if steps > 1 else 1.0)
        eps_g = eps; step_g = eps_g * (2.5 / steps if steps > 1 else 1.0)
        de = (torch.empty_like(e0).uniform_(-1, 1) * eps_e * mask) if (rand and steps > 1) else torch.zeros_like(e0)
        dg = (torch.empty_like(g).uniform_(-1, 1) * eps_g) if (rand and steps > 1 and use_g) else torch.zeros_like(g)
        was = model.training; model.eval()
        ctx = torch.backends.cudnn.flags(enabled=False)    # RNN backward in eval mode needs non-cuDNN kernels
        ctx.__enter__()
        for _ in range(steps):
            de.requires_grad_(True)
            if use_g: dg.requires_grad_(True)
            out = model(x, g + dg if use_g else g, e=e0 + de)
            if mode == "kl":
                p = s.prob(out)
                if s.task == "binary":
                    p = torch.stack([1 - p, p], 1); t = torch.stack([1 - target, target], 1)
                else: t = target
                obj = (t * (t.clamp(1e-8).log() - p.clamp(1e-8).log())).sum(1).mean()
            else:
                obj = s.loss(out, y)
            grads = torch.autograd.grad(obj, [de, dg] if use_g else [de], allow_unused=True)
            with torch.no_grad():
                if grads[0] is not None:
                    de = (de + step_e * grads[0].sign() * mask).clamp(-eps_e, eps_e) * mask
                if use_g and grads[1] is not None:
                    dg = (dg + step_g * grads[1].sign()).clamp(-eps_g, eps_g)
            de = de.detach(); dg = dg.detach()
        ctx.__exit__(None, None, None)
        if was: model.train()
        return (e0 + de).detach(), ((g + dg) if use_g else g).detach()

    # ---- training
    def train(s, model, D, tr, va, scheme="std"):
        torch, F, a = s.torch, s.F, s.args
        model.to(s.dev)
        opt = torch.optim.Adam(model.parameters(), lr=a.lr)
        ytr = D["y"][tr]; cnt = np.bincount(ytr, minlength=s.n_cls)
        w = s.T(len(ytr) / (s.n_cls * np.maximum(cnt, 1)))
        best, bad, best_state, ep_best = -1, 0, None, 0
        g = torch.Generator().manual_seed(a._seed)
        for ep in range(a.epochs):
            model.train()
            perm = tr[torch.randperm(len(tr), generator=g).numpy()]
            for i in range(0, len(perm), a.batch):
                idx = perm[i:i + a.batch]
                x, gg = s.inputs(model, D, idx); y = s.T(D["y"][idx], torch.long)
                if scheme == "std":
                    loss = s.loss(model(x, gg), y, w)
                elif scheme in ("acjt", "fgsm"):                              # FGSM-AT / ACJT, Equations (2)-(3)
                    e_leaf = model.emb(x).detach().requires_grad_(True)
                    use_g = model.uses_graph and model.kind == "seq"
                    g_leaf = gg.detach().requires_grad_(True) if use_g else gg
                    lg = s.loss(model(x, g_leaf, e=e_leaf), y, w)
                    gr = torch.autograd.grad(lg, [e_leaf, g_leaf] if use_g else [e_leaf], allow_unused=True)
                    gr = [z if z is not None else torch.zeros_like(t) for z, t in zip(gr, [e_leaf, g_leaf])]
                    mask = (x != PAD).unsqueeze(-1).float()
                    sig = model.emb.weight.std().detach()
                    e = model.emb(x)
                    e_adv = e + a.eps * sig * gr[0].sign() * mask
                    g_adv = gg + a.eps * gr[1].sign() if use_g else gg
                    if isinstance(model, s.M["MalFusion"]) and model.fusion in ("concat", "gated", "cmda"):
                        lc, fT, fG = model(x, gg, e=e, feats=True)
                        la, fTa, fGa = model(x, g_adv, e=e_adv, feats=True)
                    else:
                        lc, la = model(x, gg, e=e), model(x, g_adv, e=e_adv); fT = None
                    loss = 0.5 * (s.loss(lc, y, w) + s.loss(la, y, w))
                    if scheme == "acjt":
                        pc, pa = s.prob(lc), s.prob(la)
                        cons = ((pc - pa) ** 2).mean() if s.task == "binary" else ((pc - pa) ** 2).sum(1).mean()
                        if fT is not None:
                            cd = lambda u, v: (1 - F.cosine_similarity(u, v, dim=1, eps=1e-8)).mean()
                            cons = cons + 0.5 * (cd(fT, fTa) + cd(fG, fGa))
                        loss = loss + a.lam * cons
                elif scheme == "pgd":                                         # Madry et al.
                    ea, ga = s.perturb(model, x, gg, y, a.eps, a.pgd_train_steps)
                    e = model.emb(x); ea = e + (ea - e.detach())        # keep gradients to the embedding table
                    loss = s.loss(model(x, ga, e=ea), y, w)
                elif scheme == "trades":                                      # Zhang et al.
                    lc = model(x, gg)
                    with torch.no_grad(): pt = s.prob(lc)
                    ea, ga = s.perturb(model, x, gg, y, a.eps, a.pgd_train_steps, mode="kl", target=pt)
                    e = model.emb(x); ea = e + (ea - e.detach())
                    pa = s.prob(model(x, ga, e=ea)); pc = s.prob(lc)
                    if s.task == "binary":
                        pc2 = torch.stack([1 - pc, pc], 1); pa2 = torch.stack([1 - pa, pa], 1)
                    else: pc2, pa2 = pc, pa
                    kl = (pc2 * (pc2.clamp(1e-8).log() - pa2.clamp(1e-8).log())).sum(1).mean()
                    loss = s.loss(lc, y, w) + a.beta * kl
                opt.zero_grad(); loss.backward(); opt.step()
            # model selection on validation ROC-AUC
            pv = s.predict(model, D, va)
            m, _ = metrics(s.task, D["y"][va], pv)
            score = m["roc_auc"] if not np.isnan(m["roc_auc"]) else m["balanced_accuracy"]
            if score > best + 1e-5:
                best, bad, ep_best = score, 0, ep + 1
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= a.patience: break
        model.load_state_dict(best_state)
        return dict(best_epoch=ep_best, stopped_epoch=ep + 1, val_auc=float(best))

    def predict(s, model, D, idx, bs=512, attack=None):
        torch = s.torch; model.eval(); out = []
        for i in range(0, len(idx), bs):
            j = idx[i:i + bs]; x, g = s.inputs(model, D, j)
            if attack is None:
                with torch.no_grad(): out.append(s.prob(model(x, g)).cpu().numpy())
            else:
                y = s.T(D["y"][j], torch.long)
                e, g2 = s.perturb(model, x, g, y, attack, s.args.pgd_eval_steps)
                with torch.no_grad(): out.append(s.prob(model(x, g2, e=e)).cpu().numpy())
        return np.concatenate(out)


# ================================================================ experiment plan
NEURAL = [  # name, class, kwargs, scheme
    ("Temporal only (CNN-LSTM)", "MalFusion", dict(fusion="temporal"), "std"),
    ("Graph only (MLP)",         "MalFusion", dict(fusion="graph"), "std"),
    ("Concatenation fusion",     "MalFusion", dict(fusion="concat"), "std"),
    ("Gated fusion",             "MalFusion", dict(fusion="gated"), "std"),
    ("CMDA fusion",              "MalFusion", dict(fusion="cmda"), "std"),
    ("CMDA + FGSM-AT",           "MalFusion", dict(fusion="cmda"), "fgsm"),
    ("MalFusion (CMDA + ACJT)",  "MalFusion", dict(fusion="cmda"), "acjt"),
    ("CMDA + PGD-AT",            "MalFusion", dict(fusion="cmda"), "pgd"),
    ("CMDA + TRADES",            "MalFusion", dict(fusion="cmda"), "trades"),
    ("BiLSTM-attention",         "BiLSTMAtt", {}, "std"),
    ("TextCNN",                  "TextCNN", {}, "std"),
    ("Transformer encoder",      "TransformerDet", {}, "std"),
    ("GCN (API graph)",          "GCNDet", {}, "std"),
]
CLASSICAL = ["Random forest (TF-IDF)", "Logistic regression (TF-IDF)"]
EPS_EVAL = [0.05, 0.10, 0.20, 0.30]
RATES = [0.10, 0.20, 0.30]


def set_seed(sd, torch=None):
    random.seed(sd); np.random.seed(sd)
    if torch is not None:
        torch.manual_seed(sd); torch.cuda.manual_seed_all(sd)
        torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


def classical(name, seed, task):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    vec = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"\S+", min_df=2, sublinear_tf=True)
    clf = (RandomForestClassifier(300, class_weight="balanced", n_jobs=-1, random_state=seed)
           if name.startswith("Random") else LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced"))
    return make_pipeline(vec, clf)

def to_text(X):
    return [" ".join(str(a) for a in r if a != PAD) for r in X]

def sk_prob(model, X, task):
    p = model.predict_proba(to_text(X))
    return p[:, 1] if task == "binary" else p


def run_dataset(name, args):
    out_dir = os.path.join(args.out, name); os.makedirs(out_dir, exist_ok=True)
    res_path = os.path.join(out_dir, "results.jsonl")
    done = set()
    if os.path.exists(res_path):
        for line in open(res_path):
            r = json.loads(line); done.add((r["seed"], r["model"]))
    X, y, vocab, info = load_dataset(name, args.data_dir)
    if args.smoke:                      # quick end-to-end check on a small stratified subset
        rng = np.random.default_rng(0)
        keep = np.sort(np.concatenate([rng.choice(np.flatnonzero(y == c), min(60, (y == c).sum()), replace=False)
                                       for c in np.unique(y)]))
        X, y = X[keep], y[keep]; info["used"] = int(len(y)); info["smoke_test"] = True
    json.dump(info, open(os.path.join(out_dir, "dataset_info.json"), "w"), indent=1)
    print(f"\n=== {name}: {info}", flush=True)
    t0 = time.time()
    cache = os.path.join(out_dir, "graph_cache.npz")
    if os.path.exists(cache):
        z = np.load(cache); Graw, N, A = z["G"], z["N"], z["A"]
    else:
        Graw = graph_matrix(X); N, A = node_graph(X)
        np.savez_compressed(cache, G=Graw, N=N, A=A)
    print(f"graph views ready ({time.time()-t0:.0f}s)", flush=True)
    task = info["task"]; n_cls = len(info["classes"])
    models = [m for m in NEURAL if (args.models is None or m[0] in args.models)]
    if task == "multi":     # robustness training schemes are evaluated on the binary detection tasks
        models = [m for m in models if m[3] in ("std", "acjt")]
    R = Runner(args, task, n_cls) if models else None
    torch = R.torch if R else None

    for seed in range(args.seed0, args.seed0 + args.seeds):
        tr, va, te = split(y, seed)
        mu, sd = Graw[tr].mean(0), Graw[tr].std(0) + 1e-6
        D = dict(X=X, y=y, G=((Graw - mu) / sd).astype(np.float32), N=N, A=A)
        # insertion-attack variants of the malware test samples (binary tasks)
        att = {}
        if task == "binary":
            cand = benign_indicative(X[tr], y[tr])
            mal = te[y[te] == 1]
            for r in RATES:
                rng = np.random.default_rng(1000 * seed + int(r * 100))
                Xa = np.stack([insert_apis(X[i], r, cand, rng) for i in mal])
                Na, Aa = node_graph(Xa)
                att[r] = dict(X=Xa, y=np.ones(len(Xa), dtype=np.int64),
                              G=((graph_matrix(Xa) - mu) / sd).astype(np.float32), N=Na, A=Aa)
        def record(rec):
            with open(res_path, "a") as f: f.write(json.dumps(rec) + "\n")

        # ---- classical baselines
        for cname in CLASSICAL:
            if (seed, cname) in done or (args.models is not None and cname not in args.models): continue
            t1 = time.time(); set_seed(seed)
            mdl = classical(cname, seed, task); mdl.fit(to_text(X[tr]), y[tr])
            p = sk_prob(mdl, X[te], task); m, pred = metrics(task, y[te], p)
            rec = dict(dataset=name, seed=seed, model=cname, clean=m, pred=pred.tolist(),
                       test_idx=te.tolist(), seconds=time.time() - t1)
            if task == "binary":
                rec["insertion"] = {str(r): float((sk_prob(mdl, att[r]["X"], task) >= 0.5).mean()) for r in RATES}
                rec["insertion"]["0.0"] = m["malware_recall"]
            record(rec); print(f"[{name} s{seed}] {cname}: {fmt_m(m)}", flush=True)

        # ---- neural models
        for mname, cls, kw, scheme in models:
            if (seed, mname) in done: continue
            t1 = time.time(); set_seed(seed, torch); args._seed = seed
            model = R.M[cls](len(vocab), R.n_out, **kw)
            tinfo = R.train(model, D, tr, va, scheme)
            p = R.predict(model, D, te); m, pred = metrics(task, y[te], p)
            rec = dict(dataset=name, seed=seed, model=mname, clean=m, pred=pred.tolist(),
                       test_idx=te.tolist(), train=tinfo, seconds=0.0)
            rec["pgd"] = {}
            for eps in EPS_EVAL:
                pa = R.predict(model, D, te, attack=eps)
                rec["pgd"][str(eps)] = metrics(task, y[te], pa)[0]
            if task == "binary":
                rec["insertion"] = {}
                for r in RATES:
                    idx = np.arange(len(att[r]["y"]))
                    rec["insertion"][str(r)] = float((R.predict(model, att[r], idx) >= 0.5).mean())
                rec["insertion"]["0.0"] = m["malware_recall"]
            if cls == "MalFusion" and kw.get("fusion") == "cmda":     # mean attention weights
                model.eval(); al = []
                with torch.no_grad():
                    for i in range(0, len(te), 512):
                        j = te[i:i + 512]; x, g = R.inputs(model, D, j); model(x, g); al.append(model.last_alpha.cpu().numpy())
                al = np.concatenate(al)
                rec["attention"] = {info["classes"][c]: al[y[te] == c].mean(0).tolist() for c in range(n_cls)}
            rec["seconds"] = time.time() - t1
            record(rec)
            print(f"[{name} s{seed}] {mname} ({rec['seconds']:.0f}s, ep {tinfo['best_epoch']}/{tinfo['stopped_epoch']}): "
                  f"{fmt_m(m)}", flush=True)
            del model
            if torch.cuda.is_available(): torch.cuda.empty_cache()


def fmt_m(m):
    return " ".join(f"{k}={m[k]*100:.2f}" for k in ("accuracy", "balanced_accuracy", "macro_f1") if k in m) + \
           f" mcc={m['mcc']:.3f} auc={m['roc_auc']:.4f}"


# ======================================================================= summary
def summarize(args):
    from scipy.stats import wilcoxon, binomtest
    lines, allsum = [], {}
    order = [n for n, *_ in NEURAL] + CLASSICAL
    for name in ("oliveira", "malbehavd", "malapi"):
        p = os.path.join(args.out, name, "results.jsonl")
        if not os.path.exists(p): continue
        recs = [json.loads(l) for l in open(p)]
        info = json.load(open(os.path.join(args.out, name, "dataset_info.json")))
        df = pd.DataFrame(recs)
        S = {"info": info, "models": {}, "tests": {}}
        lines.append(f"\n## {name}  ({info['used']} unique samples, {info['duplicates_removed']} duplicates and "
                     f"{info['conflicting_removed']} label-conflicting sequences removed; classes {info['class_counts']})\n")
        keys = ["accuracy", "balanced_accuracy", "macro_f1", "mcc", "roc_auc"]
        lines.append("| Model | n | " + " | ".join(keys) + " |"); lines.append("|---" * (len(keys) + 2) + "|")
        for mname in order:
            sub = df[df.model == mname]
            if not len(sub): continue
            M = pd.DataFrame(list(sub.clean))
            row = {k: (float(M[k].mean()), float(M[k].std(ddof=1)) if len(M) > 1 else 0.0) for k in M.columns}
            ent = {"n": int(len(sub)), "clean": row}
            if "pgd" in sub and sub["pgd"].notna().all():
                ent["pgd_bal_acc"] = {e: (float(np.mean([r[e]["balanced_accuracy"] for r in sub.pgd])),
                                          float(np.std([r[e]["balanced_accuracy"] for r in sub.pgd], ddof=1)) if len(sub) > 1 else 0.0)
                                      for e in sub.pgd.iloc[0]}
            if "insertion" in sub and sub["insertion"].notna().all():
                ent["insertion_detection"] = {r: (float(np.mean([d[r] for d in sub.insertion])),
                                                  float(np.std([d[r] for d in sub.insertion], ddof=1)) if len(sub) > 1 else 0.0)
                                              for d0 in [sub.insertion.iloc[0]] for r in d0}
            if "attention" in sub and sub["attention"].notna().all():
                ent["attention"] = {c: np.mean([a[c] for a in sub.attention], 0).tolist() for c in sub.attention.iloc[0]}
            if "seconds" in sub: ent["seconds_mean"] = float(sub.seconds.mean())
            S["models"][mname] = ent
            fmt = lambda k: (f"{row[k][0]*100:.2f} ± {row[k][1]*100:.2f}" if k != "mcc" else f"{row[k][0]:.3f} ± {row[k][1]:.3f}")
            lines.append(f"| {mname} | {len(sub)} | " + " | ".join(fmt(k) for k in keys if k in row) + " |")
        # paired tests: CMDA (and MalFusion) vs every other model
        for ref in ("CMDA fusion", "MalFusion (CMDA + ACJT)"):
            R0 = df[df.model == ref].set_index("seed")
            if not len(R0): continue
            for mname in order:
                if mname == ref: continue
                R1 = df[df.model == mname].set_index("seed")
                common = sorted(set(R0.index) & set(R1.index))
                if len(common) < 2: continue
                t = {"n_splits": len(common)}
                for k in ("balanced_accuracy", "macro_f1", "mcc", "roc_auc"):
                    a = np.array([R0.loc[s, "clean"][k] for s in common]); b = np.array([R1.loc[s, "clean"][k] for s in common])
                    diff = a - b
                    try: pw = float(wilcoxon(a, b).pvalue) if np.any(diff != 0) else 1.0
                    except ValueError: pw = float("nan")
                    t[k] = dict(mean_diff=float(diff.mean()), wins=int((diff > 0).sum()), losses=int((diff < 0).sum()), wilcoxon_p=pw)
                bb = cc = 0
                for s in common:
                    yt = df_y(info, R0.loc[s]); pa = np.array(R0.loc[s, "pred"]); pb = np.array(R1.loc[s, "pred"])
                    bb += int(((pa == yt) & (pb != yt)).sum()); cc += int(((pa != yt) & (pb == yt)).sum())
                t["mcnemar_pooled"] = dict(ref_right_other_wrong=bb, ref_wrong_other_right=cc,
                                           p_value=float(binomtest(bb, bb + cc, 0.5).pvalue) if bb + cc else 1.0)
                S["tests"][f"{ref} vs {mname}"] = t
        lines.append("\n### Paired tests (Wilcoxon signed-rank over splits; pooled McNemar on test predictions)\n")
        lines.append("| Comparison | Δ bal. acc (pp) | wins/losses | p (Wilcoxon) | Δ MCC | p (Wilcoxon) | p (McNemar) |")
        lines.append("|---|---|---|---|---|---|---|")
        for k, t in S["tests"].items():
            lines.append(f"| {k} | {t['balanced_accuracy']['mean_diff']*100:+.2f} | {t['balanced_accuracy']['wins']}/{t['balanced_accuracy']['losses']} | "
                         f"{t['balanced_accuracy']['wilcoxon_p']:.4f} | {t['mcc']['mean_diff']:+.3f} | {t['mcc']['wilcoxon_p']:.4f} | "
                         f"{t['mcnemar_pooled']['p_value']:.4g} |")
        # robustness tables
        rob = [(m, e) for m, e in S["models"].items() if "pgd_bal_acc" in e]
        if rob:
            eps = list(rob[0][1]["pgd_bal_acc"].keys())
            lines.append("\n### White-box PGD-10 (balanced accuracy, %)\n")
            lines.append("| Model | clean | " + " | ".join(f"ε={e}" for e in eps) + " |"); lines.append("|---" * (len(eps) + 2) + "|")
            for m, e in rob:
                lines.append(f"| {m} | {e['clean']['balanced_accuracy'][0]*100:.2f} | " +
                             " | ".join(f"{e['pgd_bal_acc'][x][0]*100:.2f} ± {e['pgd_bal_acc'][x][1]*100:.2f}" for x in eps) + " |")
        ins = [(m, e) for m, e in S["models"].items() if "insertion_detection" in e]
        if ins:
            rates = sorted(set.intersection(*[set(e["insertion_detection"]) for _, e in ins]), key=float)
            lines.append("\n### API insertion attack (malware detection rate, %)\n")
            lines.append("| Model | " + " | ".join(f"{float(r)*100:.0f}% inserted" for r in rates) + " |"); lines.append("|---" * (len(rates) + 1) + "|")
            for m, e in ins:
                lines.append(f"| {m} | " + " | ".join(f"{e['insertion_detection'][r][0]*100:.2f} ± {e['insertion_detection'][r][1]*100:.2f}" for r in rates) + " |")
        allsum[name] = S
    json.dump(allsum, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    open(os.path.join(args.out, "summary.md"), "w").write("\n".join(lines))
    print("\n".join(lines)); print(f"\nwritten {args.out}/summary.json and summary.md")


_Y = {}
def df_y(info, row):
    """true labels of a test split (re-derived from the stored indices)"""
    key = info["dataset"]
    if key not in _Y:
        _Y[key] = load_dataset(key, ARGS.data_dir)[1]
    return _Y[key][np.array(row["test_idx"])]


# ========================================================================== main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out", default="results_v2")
    ap.add_argument("--datasets", nargs="+", default=["malbehavd", "oliveira", "malapi"])
    ap.add_argument("--models", nargs="+", default=None, help="subset of model names")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eps", type=float, default=0.10)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--beta", type=float, default=6.0)
    ap.add_argument("--pgd_train_steps", type=int, default=5)
    ap.add_argument("--pgd_eval_steps", type=int, default=10)
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="2 epochs, 1 seed, small subsets: checks that everything runs")
    ARGS = ap.parse_args()
    if ARGS.summarize:
        summarize(ARGS); sys.exit()
    if ARGS.smoke:
        ARGS.out = ARGS.out.rstrip("/") + "_smoke"; ARGS.seeds = 1; ARGS.epochs = 2; ARGS.patience = 2
    os.makedirs(ARGS.out, exist_ok=True)
    json.dump(vars(ARGS), open(os.path.join(ARGS.out, "config.json"), "w"), indent=1)
    for dname in ARGS.datasets:
        run_dataset(dname, ARGS)
    summarize(ARGS)
