#!/usr/bin/env python3
"""Check that the prepared CSV files match the data used in the paper.

Usage:  python verify_data.py --data_dir data
Compares SHA-256 checksums and the cleaning statistics reported in Table 1 of the paper.
"""
import argparse, hashlib, os, sys
from malfusion_v2 import load_dataset

FILES = {
    "oliveira":  ("dynamic_api_call_sequence_per_malware_100_0_306.csv",
                  "11005ff6f5007bfee7d60bd0dc2e787f4e77b46f3b0a3d09424421c5339a8406"),
    "malbehavd": ("malbehavd_v1.csv",
                  "421c9adeda7394134b845ecf2e79a850794ca6e4b6cd0c746b35224d29f5acba"),
    "malapi":    ("malapi2019_first100.csv",
                  "22864eba0e73b651dbbd3cf0ef7a352a301d29ef4a4a1bce271d7805e062ed7c"),
}
EXPECTED = {  # raw, duplicates removed, label-conflicting removed, used, vocabulary size
    "oliveira":  (43876, 30655, 30, 13191, 264),
    "malbehavd": (2570, 968, 2, 1600, 289),
    "malapi":    (7107, 1487, 401, 5219, 240),
}

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data_dir", default="data")
    a = ap.parse_args(); ok = True
    for name, (fn, digest) in FILES.items():
        p = os.path.join(a.data_dir, fn)
        if not os.path.exists(p):
            print(f"[missing] {p}"); ok = False; continue
        same_file = sha256(p) == digest
        _, _, _, info = load_dataset(name, a.data_dir)
        got = (info["raw"], info["duplicates_removed"], info["conflicting_removed"], info["used"], info["vocab"])
        same_stats = got == EXPECTED[name]
        print(f"[{name}] checksum {'OK' if same_file else 'DIFFERENT'} | "
              f"raw/dup/conflict/used/vocab = {got} {'OK' if same_stats else 'expected ' + str(EXPECTED[name])}")
        ok &= same_stats
    sys.exit(0 if ok else 1)
