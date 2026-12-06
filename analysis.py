#!/usr/bin/env python3
"""
Statistical analysis and figures for the paper, computed from the per-run records written by
malfusion_v2.py (results/<dataset>/results.jsonl).

Produces (in --out_dir):
  tables.md          clean performance (mean +- SD), fusion gain with bootstrap 95% CIs and Wilcoxon
                     tests, CMDA attention shares, PGD robustness, insertion robustness and run time,
                     Friedman-Nemenyi ranks, Pareto-optimal models
  analysis.json      the same numbers in machine-readable form
  fig_*.png          figures (with --figures)

Usage:
  python analysis.py --results results --out_dir analysis --figures
"""
import argparse, json, os
from collections import OrderedDict

import numpy as np
from scipy.stats import wilcoxon, friedmanchisquare, rankdata

DATASETS = [("oliveira", "Oliveira"), ("malbehavd", "MalbehavD-V1"), ("malapi", "Mal-API-2019")]

# result-file label -> name used in the paper
PAPER = OrderedDict([
    ("Random forest (TF-IDF)", "Random forest (TF-IDF)"),
    ("Logistic regression (TF-IDF)", "Logistic regression (TF-IDF)"),
    ("Temporal only (CNN-LSTM)", "CNN-LSTM (sequence only)"),
    ("Graph only (MLP)", "MLP (graph descriptors only)"),
    ("BiLSTM-attention", "BiLSTM-attention"),
    ("TextCNN", "TextCNN"),
    ("Transformer encoder", "Transformer encoder"),
    ("GCN (API graph)", "GCN (API transition graph)"),
    ("Concatenation fusion", "Concatenation fusion"),
    ("Gated fusion", "Gated fusion"),
    ("CMDA fusion", "CMDA fusion"),
    ("CMDA + FGSM-AT", "CMDA + FGSM-AT"),
    ("MalFusion (CMDA + ACJT)", "CMDA + ACJT"),
    ("CMDA + PGD-AT", "CMDA + PGD-AT"),
    ("CMDA + TRADES", "CMDA + TRADES"),
])
# the twelve models evaluated on every dataset (used for the Friedman-Nemenyi ranking)
COMMON = [m for m in PAPER if m not in ("CMDA + FGSM-AT", "CMDA + PGD-AT", "CMDA + TRADES")]
CMDA_MODELS = ["CMDA fusion", "MalFusion (CMDA + ACJT)", "CMDA + FGSM-AT", "CMDA + PGD-AT", "CMDA + TRADES"]
GAINS = [("CMDA fusion", "Concatenation fusion", "CMDA − Concatenation"),
         ("CMDA fusion", "Temporal only (CNN-LSTM)", "CMDA − Sequence only"),
         ("Concatenation fusion", "Temporal only (CNN-LSTM)", "Concatenation − Sequence only"),
         ("Gated fusion", "Temporal only (CNN-LSTM)", "Gated − Sequence only"),
         ("MalFusion (CMDA + ACJT)", "CMDA fusion", "CMDA + ACJT − CMDA")]
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164,
       11: 3.219, 12: 3.268, 13: 3.313, 14: 3.354, 15: 3.391}   # Nemenyi q_0.05 (Demsar, 2006)


def load(results_dir):
    data = {}
    for key, _ in DATASETS:
        p = os.path.join(results_dir, key, "results.jsonl")
        if not os.path.exists(p):
            continue
        runs = {}
        for line in open(p):
            r = json.loads(line)
            runs.setdefault(r["model"], {})[r["seed"]] = r      # last record per (model, seed) wins
        data[key] = runs
    return data


def ms(v, scale=100.0, nd=2):
    v = np.asarray(v, float) * scale
    return f"{v.mean():.{nd}f} ± {v.std(ddof=1):.{nd}f}" if len(v) > 1 else f"{v.mean():.{nd}f}"


def bootstrap_ci(d, n_boot=10000, seed=0):
    rng = np.random.default_rng(seed)
    means = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired(runs, a, b, key="balanced_accuracy"):
    seeds = sorted(set(runs[a]) & set(runs[b]))
    d = np.array([runs[a][s]["clean"][key] - runs[b][s]["clean"][key] for s in seeds]) * 100
    return seeds, d


def wilcoxon_p(d):
    return float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0


def attention_share(rec):
    """mean weight that both queries place on the sequence key, averaged over classes"""
    A = np.array([np.asarray(a) for a in rec["attention"].values()])   # (classes, 2 queries, 2 keys)
    return float(A[:, :, 0].mean()), A.mean(0)


def pareto(points):
    """points: dict name -> (x, y), both to maximise; returns non-dominated names"""
    front = []
    for n, (x, y) in points.items():
        if not any((x2 >= x and y2 >= y) and (x2 > x or y2 > y) for m, (x2, y2) in points.items() if m != n):
            front.append(n)
    return sorted(front, key=lambda n: points[n][0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out_dir", default="analysis")
    ap.add_argument("--figures", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    data = load(args.results)
    L, J = [], {}

    # ---- completeness
    L.append("# Analysis of per-run results\n\n## Runs per model\n")
    for key, nice in DATASETS:
        if key not in data: continue
        cnt = {m: len(v) for m, v in data[key].items()}
        L.append(f"- {nice}: " + ", ".join(f"{PAPER.get(m, m)} {n}" for m, n in cnt.items()))
        if min(cnt.values()) < 10:
            L.append(f"  - **Warning:** fewer than 10 splits for some models on {nice}.")

    # ---- clean performance (Table 3)
    L.append("\n## Clean performance (mean ± SD over splits)\n")
    L.append("| Model | " + " | ".join(f"{n} BA | {n} Macro-F1 | {n} MCC" for k, n in DATASETS if k in data) + " |")
    L.append("|---" * (1 + 3 * len(data)) + "|")
    J["clean"] = {}
    for m in PAPER:
        cells = []
        for key, _ in DATASETS:
            if key not in data: continue
            runs = data[key].get(m)
            if not runs:
                cells += ["–"] * 3; continue
            v = list(runs.values())
            ba = [r["clean"]["balanced_accuracy"] for r in v]; f1 = [r["clean"]["macro_f1"] for r in v]
            mcc = [r["clean"]["mcc"] for r in v]
            cells += [ms(ba), ms(f1), ms(mcc, 1, 3)]
            J["clean"].setdefault(m, {})[key] = dict(n=len(v), ba_mean=float(np.mean(ba) * 100),
                                                     ba_sd=float(np.std(ba, ddof=1) * 100) if len(v) > 1 else 0.0,
                                                     macro_f1_mean=float(np.mean(f1) * 100), mcc_mean=float(np.mean(mcc)),
                                                     accuracy_mean=float(np.mean([r["clean"]["accuracy"] for r in v]) * 100))
        L.append(f"| {PAPER[m]} | " + " | ".join(cells) + " |")

    # ---- fusion gain (Table 4)
    L.append("\n## Fusion gain in balanced accuracy (percentage points)\n")
    L.append("| Dataset | Comparison | n | Mean Δ [95% CI] | Wins/Losses | Splits ≥ +1 / ≤ −1 | Single-split range | Wilcoxon p |")
    L.append("|---|---|---|---|---|---|---|---|")
    J["fusion_gain"] = {}
    for key, nice in DATASETS:
        if key not in data: continue
        for a, b, label in GAINS:
            if a not in data[key] or b not in data[key]: continue
            seeds, d = paired(data[key], a, b)
            if len(d) < 2: continue
            lo, hi = bootstrap_ci(d)
            row = dict(n=len(d), mean=float(d.mean()), ci=[lo, hi], wins=int((d > 0).sum()), losses=int((d < 0).sum()),
                       ge1=int((d >= 1).sum()), le_m1=int((d <= -1).sum()), min=float(d.min()), max=float(d.max()),
                       wilcoxon_p=wilcoxon_p(d), sd_of_a=float(np.std([data[key][a][s]["clean"]["balanced_accuracy"] * 100 for s in seeds], ddof=1)))
            J["fusion_gain"].setdefault(key, {})[label] = row
            L.append(f"| {nice} | {label} | {row['n']} | {row['mean']:+.2f} [{lo:+.2f}, {hi:+.2f}] | {row['wins']}/{row['losses']} | "
                     f"{row['ge1']}/{row['le_m1']} | {row['min']:+.2f} to {row['max']:+.2f} | {row['wilcoxon_p']:.3f} |")

    # ---- attention (Table 5)
    L.append("\n## CMDA attention: share of attention on the sequence view (%)\n")
    L.append("| Model | " + " | ".join(n for k, n in DATASETS if k in data) + " |"); L.append("|---" * (1 + len(data)) + "|")
    J["attention"] = {}
    for m in CMDA_MODELS:
        cells = []
        for key, _ in DATASETS:
            if key not in data: continue
            runs = data[key].get(m)
            if not runs or "attention" not in next(iter(runs.values())):
                cells.append("–"); continue
            shares, mats = zip(*[attention_share(r) for r in runs.values()])
            mat = np.mean(mats, 0)
            J["attention"].setdefault(m, {})[key] = dict(sequence_share=float(np.mean(shares) * 100),
                                                         seq_query_to_seq_key=float(mat[0, 0]), graph_query_to_seq_key=float(mat[1, 0]))
            cells.append(f"{np.mean(shares) * 100:.1f} (T→T {mat[0, 0]:.3f}, G→T {mat[1, 0]:.3f})")
        L.append(f"| {PAPER[m]} | " + " | ".join(cells) + " |")

    # ---- PGD (Table 6)
    L.append("\n## Balanced accuracy (%) under white-box PGD-10 (mean ± SD)\n")
    J["pgd"] = {}
    for key, nice in DATASETS:
        if key not in data: continue
        eps = None
        rows = []
        for m in PAPER:
            runs = data[key].get(m)
            if not runs or "pgd" not in next(iter(runs.values())): continue
            v = list(runs.values()); eps = eps or list(v[0]["pgd"].keys())
            vals = {e: [r["pgd"][e]["balanced_accuracy"] for r in v] for e in eps}
            J["pgd"].setdefault(key, {})[m] = {e: float(np.mean(x) * 100) for e, x in vals.items()}
            rows.append(f"| {PAPER[m]} | {np.mean([r['clean']['balanced_accuracy'] for r in v]) * 100:.2f} | " +
                        " | ".join(ms(vals[e]) for e in eps) + " |")
        if rows:
            L.append(f"\n**{nice}**\n"); L.append("| Model | Clean | " + " | ".join(f"ε = {e}" for e in eps) + " |")
            L.append("|---" * (2 + len(eps)) + "|"); L += rows

    # ---- insertion + time (Table 7)
    L.append("\n## Malware detection rate (%) under API insertion, and time per split (s)\n")
    J["insertion"] = {}
    for key, nice in DATASETS:
        if key not in data: continue
        rows = []
        for m in PAPER:
            runs = data[key].get(m)
            if not runs or "insertion" not in next(iter(runs.values())): continue
            v = list(runs.values()); rates = sorted(v[0]["insertion"].keys(), key=float)
            vals = {r: [x["insertion"][r] for x in v] for r in rates}
            J["insertion"].setdefault(key, {})[m] = {r: float(np.mean(x) * 100) for r, x in vals.items()}
            J["insertion"][key][m]["seconds"] = float(np.mean([x["seconds"] for x in v]))
            rows.append(f"| {PAPER[m]} | " + " | ".join(ms(vals[r]) for r in rates) + f" | {np.mean([x['seconds'] for x in v]):.0f} |")
        if rows:
            L.append(f"\n**{nice}**\n"); L.append("| Model | " + " | ".join(f"{float(r) * 100:.0f}%" for r in rates) + " | Time (s) |")
            L.append("|---" * (2 + len(rates)) + "|"); L += rows

    # ---- Friedman-Nemenyi over dataset-split blocks
    blocks = {"balanced_accuracy": [], "mcc": []}
    for key, _ in DATASETS:
        if key not in data: continue
        seeds = sorted(set.intersection(*[set(data[key].get(m, {})) for m in COMMON]))
        for s in seeds:
            # balanced accuracy is ranked at the precision reported in the paper (% with two decimals),
            # so near-identical scores count as ties; MCC is ranked unrounded
            blocks["balanced_accuracy"].append([round(data[key][m][s]["clean"]["balanced_accuracy"] * 100, 2) for m in COMMON])
            blocks["mcc"].append([data[key][m][s]["clean"]["mcc"] for m in COMMON])
    J["friedman"] = {}
    if len(blocks["balanced_accuracy"]) >= 2:
        L.append("\n## Friedman–Nemenyi ranking (twelve models, dataset–split blocks)\n")
        k = len(COMMON)
        for metric, B in blocks.items():
            B = np.array(B); N = len(B)
            ranks = np.array([rankdata(-row) for row in B]).mean(0)
            stat, p = friedmanchisquare(*B.T)
            cd = Q05[k] * np.sqrt(k * (k + 1) / (6.0 * N))
            order = np.argsort(ranks)
            J["friedman"][metric] = dict(blocks=N, chi2=float(stat), p=float(p), cd=float(cd),
                                         ranks={COMMON[i]: float(ranks[i]) for i in order})
            L.append(f"**{metric}**: N = {N} blocks, χ² = {stat:.1f}, p = {p:.2g}, CD = {cd:.2f}\n")
            L.append("| Rank | Model | Average rank | Significantly worse than best? |"); L.append("|---|---|---|---|")
            best = ranks[order[0]]
            for j, i in enumerate(order, 1):
                L.append(f"| {j} | {PAPER[COMMON[i]]} | {ranks[i]:.2f} | {'yes' if ranks[i] - best > cd else 'no'} |")
            L.append("")
        if len(blocks["balanced_accuracy"]) < 30:
            L.append(f"_Note: {len(blocks['balanced_accuracy'])} complete blocks found; the paper uses 30._\n")

    # ---- Pareto fronts
    L.append("\n## Pareto-optimal models (clean balanced accuracy vs. robustness)\n")
    J["pareto"] = {}
    for key, nice in DATASETS:
        if key not in data: continue
        clean = {m: J["clean"][m][key]["ba_mean"] for m in J["clean"] if key in J["clean"][m]}
        if key in J["pgd"]:
            pts = {m: (clean[m], J["pgd"][key][m]["0.1"]) for m in J["pgd"][key]}
            f = pareto(pts); J["pareto"].setdefault(key, {})["pgd_0.1"] = f
            L.append(f"- {nice}, PGD ε = 0.1: " + ", ".join(PAPER[m] for m in f))
        if key in J["insertion"]:
            pts = {m: (clean[m], J["insertion"][key][m]["0.3"]) for m in J["insertion"][key]}
            f = pareto(pts); J["pareto"].setdefault(key, {})["insertion_30"] = f
            L.append(f"- {nice}, 30% insertion: " + ", ".join(PAPER[m] for m in f))

    open(os.path.join(args.out_dir, "tables.md"), "w", encoding="utf8").write("\n".join(L) + "\n")
    json.dump(J, open(os.path.join(args.out_dir, "analysis.json"), "w"), indent=1)
    print(f"written {args.out_dir}/tables.md and analysis.json")
    if args.figures:
        figures(data, J, args.out_dir)


def figures(data, J, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = [(k, n) for k, n in DATASETS if k in data]

    # fusion gain
    fig, axs = plt.subplots(1, len(keys), figsize=(4 * len(keys), 3), sharey=True, squeeze=False)
    for ax, (key, nice) in zip(axs[0], keys):
        labels = [g[2] for g in GAINS[:4]]
        for i, (a, b, lab) in enumerate(GAINS[:4]):
            if a not in data[key] or b not in data[key]: continue
            _, d = paired(data[key], a, b); r = J["fusion_gain"][key][lab]
            ax.scatter(d, np.full(len(d), i) + np.random.default_rng(i).uniform(-0.15, 0.15, len(d)), s=10, color="grey", alpha=0.6)
            ax.errorbar(r["mean"], i, xerr=[[r["mean"] - r["ci"][0]], [r["ci"][1] - r["mean"]]], fmt="D", color="tab:green", capsize=3)
        ax.axvspan(-1, 1, color="0.9"); ax.axvline(0, color="k", lw=0.8)
        ax.set_yticks(range(4)); ax.set_yticklabels(labels); ax.set_title(nice); ax.set_xlabel("Δ balanced accuracy (points)")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_fusion_gain.png"), dpi=200); plt.close(fig)

    # attention share
    fig, ax = plt.subplots(figsize=(5, 3))
    w = 0.15
    for j, m in enumerate(CMDA_MODELS):
        xs, ys = [], []
        for i, (key, _) in enumerate(keys):
            if m in J["attention"] and key in J["attention"][m]:
                xs.append(i + (j - 2) * w); ys.append(J["attention"][m][key]["sequence_share"])
        ax.bar(xs, ys, w, label=PAPER[m])
    ax.axhline(50, ls="--", color="k", lw=0.8); ax.set_xticks(range(len(keys))); ax.set_xticklabels([n for _, n in keys])
    ax.set_ylabel("Attention on sequence view (%)"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_attention_share.png"), dpi=200); plt.close(fig)

    # PGD curves
    fig, axs = plt.subplots(1, len(keys), figsize=(4 * len(keys), 3), sharey=True, squeeze=False)
    for ax, (key, nice) in zip(axs[0], keys):
        for m, v in J["pgd"].get(key, {}).items():
            eps = sorted(v, key=float)
            ax.plot([0] + [float(e) for e in eps], [J["clean"][m][key]["ba_mean"]] + [v[e] for e in eps], marker="o", ms=3, label=PAPER[m])
        ax.set_title(nice); ax.set_xlabel("PGD-10 budget ε")
    axs[0][0].set_ylabel("Balanced accuracy (%)"); axs[0][-1].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_pgd.png"), dpi=200); plt.close(fig)

    # insertion curves
    ins = [(k, n) for k, n in keys if k in J["insertion"]]
    if ins:
        fig, axs = plt.subplots(1, len(ins), figsize=(4 * len(ins), 3), sharey=True, squeeze=False)
        for ax, (key, nice) in zip(axs[0], ins):
            for m, v in J["insertion"][key].items():
                rates = sorted([r for r in v if r != "seconds"], key=float)
                ax.plot([float(r) * 100 for r in rates], [v[r] for r in rates], marker="o", ms=3, label=PAPER[m])
            ax.set_title(nice); ax.set_xlabel("Inserted benign-indicative calls (%)")
        axs[0][0].set_ylabel("Malware detection rate (%)"); axs[0][-1].legend(fontsize=6)
        fig.tight_layout(); fig.savefig(os.path.join(out, "fig_insertion.png"), dpi=200); plt.close(fig)

    # Friedman ranks
    if J.get("friedman"):
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.5), squeeze=False)
        for ax, (metric, F) in zip(axs[0], J["friedman"].items()):
            names = list(F["ranks"]); r = [F["ranks"][n] for n in names]
            ax.barh(range(len(names)), r, color="tab:blue"); ax.invert_yaxis()
            ax.axvspan(r[0], r[0] + F["cd"], color="0.85", zorder=0)
            ax.set_yticks(range(len(names))); ax.set_yticklabels([PAPER[n] for n in names], fontsize=7)
            ax.set_xlabel("Average rank (1 = best)"); ax.set_title(f"{metric} (CD = {F['cd']:.2f})")
        fig.tight_layout(); fig.savefig(os.path.join(out, "fig_friedman.png"), dpi=200); plt.close(fig)

    # distribution of clean balanced accuracy
    fig, axs = plt.subplots(1, len(keys), figsize=(4 * len(keys), 4), sharey=False, squeeze=False)
    for ax, (key, nice) in zip(axs[0], keys):
        ms_ = [m for m in COMMON if m in data[key]]
        ax.boxplot([[r["clean"]["balanced_accuracy"] * 100 for r in data[key][m].values()] for m in ms_], orientation="horizontal")
        ax.set_yticks(range(1, len(ms_) + 1)); ax.set_yticklabels([PAPER[m] for m in ms_], fontsize=7)
        ax.set_title(nice); ax.set_xlabel("Clean balanced accuracy (%)")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_distribution.png"), dpi=200); plt.close(fig)
    print("figures written to", out)


if __name__ == "__main__":
    main()
