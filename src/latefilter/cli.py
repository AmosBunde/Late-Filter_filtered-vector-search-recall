"""Command line: late-filter {download,faiss,lance,analyze}."""
from __future__ import annotations

import argparse
import subprocess

from .data import BASE_URL, FILES, YFCC


def main() -> None:
    p = argparse.ArgumentParser(prog="late-filter")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download", help="fetch the YFCC-10M files (about 2.9 GB)")
    f = sub.add_parser("faiss", help="build FAISS indexes and run the FAISS methods")
    f.add_argument("--n", type=int, required=True)
    f.add_argument("--hnsw", action="store_true")
    f.add_argument("--only", nargs="*")
    l = sub.add_parser("lance", help="build the LanceDB table and run its two filter modes")
    l.add_argument("--n", type=int, required=True)
    l.add_argument("--partitions", type=int, required=True)
    sub.add_parser("analyze", help="summarize results, test the predictions, draw figures")
    a = p.parse_args()
    if a.cmd == "download":
        YFCC.mkdir(parents=True, exist_ok=True)
        for name in FILES:
            subprocess.run(["curl", "-sS", "-C", "-", "-O", BASE_URL + name], cwd=YFCC, check=True)
    elif a.cmd == "faiss":
        from .run import run_faiss

        run_faiss(a.n, a.hnsw, a.only)
    elif a.cmd == "lance":
        from .lance_methods import run_lance

        run_lance(a.n, a.partitions)
    elif a.cmd == "analyze":
        from .analyze import main as analyze

        analyze()
