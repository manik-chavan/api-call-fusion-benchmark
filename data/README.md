# Datasets

The datasets are **not redistributed** in this repository. Download them from their original
sources, prepare them in the format below, and place the three CSV files in this folder.

| File | Source | Format used by the code |
|---|---|---|
| `dynamic_api_call_sequence_per_malware_100_0_306.csv` | Oliveira, A. *Malware Analysis Datasets: API Call Sequences*, IEEE DataPort, 2019, https://doi.org/10.21227/tqqm-aq14 | Used as released: `hash, t_0 … t_99, malware` (integer-encoded API calls; `malware` = 0/1) |
| `malbehavd_v1.csv` | Maniriho, P.; Mahmood, A.N.; Chowdhury, M.J.M. MalbehavD-V1 (released with API-MalDetect, *J. Netw. Comput. Appl.* 2023, 218, 103704) | `id, label, seq`: `label` = 0 (benign) / 1 (malware); `seq` = API names in call order, separated by spaces |
| `malapi2019_first100.csv` | Catak, F.O.; Yazı, A.F. Mal-API-2019, arXiv:1905.01999 | `id, label, seq`: `label` = family name (8 families); `seq` = the first 100 API calls after removing immediate repeats, separated by spaces |

Duplicate removal, label-conflict removal, truncation/padding to 100 calls and vocabulary
construction are done by `load_dataset()` in `malfusion_v2.py`, so no further cleaning is needed.

## Check your files

```
python verify_data.py --data_dir data
```

The script compares SHA-256 checksums and the cleaning statistics with those of the files used in
the paper:

| Dataset | Raw | Duplicates removed | Label conflicts removed | Used | Vocabulary | SHA-256 |
|---|---|---|---|---|---|---|
| Oliveira | 43,876 | 30,655 | 30 | 13,191 | 264 | `11005ff6f5007bfee7d60bd0dc2e787f4e77b46f3b0a3d09424421c5339a8406` |
| MalbehavD-V1 | 2570 | 968 | 2 | 1600 | 289 | `421c9adeda7394134b845ecf2e79a850794ca6e4b6cd0c746b35224d29f5acba` |
| Mal-API-2019 | 7107 | 1487 | 401 | 5219 | 240 | `22864eba0e73b651dbbd3cf0ef7a352a301d29ef4a4a1bce271d7805e062ed7c` |
