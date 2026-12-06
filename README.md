# Sequence–Graph Fusion and Adversarial Training for API-Call Malware Detection: Benchmark Code

Code for the paper:

> M. K. Chavan and A. K. Yadav, "Rethinking Sequence–Graph Fusion and Adversarial Training for
> API-Call Malware Detection: A Deduplicated, Statistically Validated Benchmark,"
> submitted to the *Journal of Cybersecurity and Privacy* (MDPI), 2026.

The script trains and evaluates 15 detectors on three public API-call datasets over ten stratified
splits each (420 runs), under clean conditions, a white-box PGD attack and a black-box API-insertion
attack, and computes paired statistical tests.

## Contents

| File | Purpose |
|---|---|
| `malfusion_v2.py` | Complete experiment: data cleaning, splits, all models, adversarial training, attacks, metrics, paired tests |
| `MalFusion_v2_Colab.ipynb` | Notebook that runs everything on Google Colab (T4 GPU) |
| `analysis.py` | Statistics and figures of the paper from the per-run results: clean performance, fusion gain with bootstrap CIs, attention shares, PGD and insertion robustness, Friedman–Nemenyi ranking, Pareto fronts |
| `verify_data.py` | Checks that your prepared data files match those used in the paper |
| `benchmark_results_for_zenodo.zip` | Per-run results of all 420 runs reported in the paper, with the analysis tables and figures |
| `data/README.md` | Dataset sources, required format and checksums |
| `requirements.txt` | Python dependencies |

## Setup

```
pip install -r requirements.txt
```

Prepare the three CSV files as described in [`data/README.md`](data/README.md), then run
`python verify_data.py --data_dir data`.

## Reproducing the experiments

```
# quick end-to-end check (2 epochs, 1 split, small subsets; a few minutes)
python malfusion_v2.py --data_dir data --out results --smoke

# full experiments (GPU recommended; about 5-6 h on an NVIDIA T4 in total)
python malfusion_v2.py --data_dir data --out results --datasets malbehavd
python malfusion_v2.py --data_dir data --out results --datasets malapi
python malfusion_v2.py --data_dir data --out results --datasets oliveira

# summary tables and paired tests
python malfusion_v2.py --data_dir data --out results --summarize

# all statistics and figures reported in the paper
python analysis.py --results results --out_dir analysis --figures
```

Runs are appended to `results/<dataset>/results.jsonl` as soon as they finish; re-running the same
command skips finished runs. On Colab, use the notebook instead. To check the paper's numbers without
retraining, unzip `benchmark_results_for_zenodo.zip` and run
`python analysis.py --results results --out_dir analysis --figures`.

## Protocol (as in Section 3 of the paper)

* Exact duplicate (sequence, label) pairs and label-conflicting sequences removed before splitting;
  sequences truncated or zero-padded to 100 calls.
* Ten stratified 70/15/15 splits with seeds 0–9; identical splits for all models.
* Adam (learning rate 1e-3), batch size 64, at most 50 epochs, class-weighted loss, checkpoint with
  the best validation ROC-AUC, early stopping after 10 epochs without improvement.
* Adversarial training: ε = 0.1; ACJT λ = 0.5; PGD-AT 5 steps; TRADES β = 6 with 5 steps.
  FGSM-AT, PGD-AT and TRADES are run on the binary datasets only.
* Attacks: PGD-10 with random start and step 2.5ε/10, ε ∈ {0.05, 0.10, 0.20, 0.30};
  insertion of the 20 most benign-indicative APIs at 10/20/30 % of the sequence length.

All settings are command-line options with these values as defaults (`python malfusion_v2.py -h`).

**Reproducibility note.** Splits, cleaning and the logistic-regression baseline reproduce the paper's values exactly (checked with scikit-learn 1.9.1). Random-forest results can differ by 1–2 points of balanced accuracy between scikit-learn versions, and GPU training of the neural models is not bit-for-bit deterministic, so small deviations from the reported means are expected. The paper's runs used Google Colab with an NVIDIA T4 GPU and PyTorch 2.14.1+cu130; the first notebook cell prints all library versions.

## Outputs

Each line of `results.jsonl` is one (model, split) run with clean metrics (accuracy, balanced
accuracy, macro-F1, MCC, ROC-AUC), test predictions and indices, PGD results per ε, insertion
detection rates (binary tasks), CMDA attention weights per class, and run time.
`--summarize` writes `summary.md` and `summary.json` with mean ± SD per model, Wilcoxon and pooled
McNemar tests, and the robustness tables. `analysis.py` computes the remaining statistics of the paper
(Friedman–Nemenyi ranking over the 30 dataset–split blocks, bootstrap 95% confidence intervals of the
fusion gain with 10,000 resamples, attention shares, Pareto fronts) and the figures. Bootstrap interval
limits can differ from the published values in the second decimal because they depend on the random
resampling.

### Model names

| Label in result files | Name in the paper |
|---|---|
| Temporal only (CNN-LSTM) | CNN-LSTM (sequence only) |
| Graph only (MLP) | MLP (graph descriptors only) |
| MalFusion (CMDA + ACJT) | CMDA + ACJT |
| GCN (API graph) | GCN (API transition graph) |

All other labels are identical to the paper.

## Citation

See `CITATION.cff`. Please also cite the original datasets listed in `data/README.md`.

## License

MIT (see `LICENSE`). The datasets are subject to the terms of their original publishers.
