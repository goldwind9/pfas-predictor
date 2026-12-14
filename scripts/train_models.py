# -*- coding: utf-8 -*-
"""Train and validate all PFAS endpoints."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pfas.datasets import PROCESSED  # noqa: E402
from pfas.endpoints import ENDPOINTS, ENDPOINT_NAMES  # noqa: E402
from pfas.features import load_or_build_store  # noqa: E402
from pfas.modeling import MODELS, train_endpoint, write_training_summary  # noqa: E402


def all_dataset_smiles() -> list[str]:
    smiles = []
    for name in ENDPOINT_NAMES:
        fp = PROCESSED / f"{name}.csv"
        if fp.exists():
            df = pd.read_csv(fp, usecols=["smiles"])
            smiles.extend(df["smiles"].dropna().astype(str).tolist())
    return list(dict.fromkeys(smiles))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoints", default="all", help="comma separated endpoint names or 'all'")
    ap.add_argument("--force", action="store_true", help="retrain endpoints that already have a model")
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()
    names = ENDPOINT_NAMES if args.endpoints == "all" else [x.strip() for x in args.endpoints.split(",") if x.strip()]
    unknown = [n for n in names if n not in ENDPOINTS]
    if unknown:
        raise SystemExit(f"unknown endpoints: {unknown}")
    PROCESSED.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    store = load_or_build_store(all_dataset_smiles(), n_jobs=args.jobs)
    print(f"feature store: {len(store)} molecules, {store.desc.shape[1]} descriptors", flush=True)
    for name in names:
        meta_path = MODELS / name / "metadata.json"
        if meta_path.exists() and not args.force:
            print(f"skip {name} (already trained)", flush=True)
            continue
        t0 = time.time()
        try:
            train_endpoint(name, store)
        except Exception as e:
            print(f"ERROR {name}: {type(e).__name__}: {e}", flush=True)
            raise
        print(f"  done {name} in {time.time() - t0:.1f}s", flush=True)
        write_training_summary()
    print("writing training summary", flush=True)
    summary = write_training_summary()
    print(summary[["endpoint", "task", "model_kind", "n_total", "n_pfas_total", "pfas_support"]].to_string(index=False))


if __name__ == "__main__":
    main()
