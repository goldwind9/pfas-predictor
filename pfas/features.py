# -*- coding: utf-8 -*-
"""Cached descriptor/fingerprint matrix construction."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
from .chemistry import DESCRIPTOR_NAMES, standardized_smiles

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
CACHE = PROCESSED / "feature_cache.npz"


def _compute_one(smiles: str):
    from .chemistry import featurize_smiles
    desc, fp = featurize_smiles(smiles, include_fp=True)
    if desc is None:
        return None
    return desc, fp


def _compute_chunk(smiles_list: list[str]):
    return [_compute_one(s) for s in smiles_list]


class FeatureStore:
    def __init__(self, smiles: list[str], desc: np.ndarray, fp: np.ndarray):
        self.smiles = smiles
        self.desc = desc
        self.fp = fp
        self.index = {s: i for i, s in enumerate(smiles)}

    def __len__(self) -> int:
        return len(self.smiles)

    def get(self, smiles: str):
        i = self.index.get(smiles)
        if i is None:
            return None, None
        return self.desc[i], self.fp[i]

    def matrix(self, smiles_list: list[str], feature_set: str = "desc"):
        desc = np.vstack([self.get(s)[0] for s in smiles_list])
        if feature_set == "desc":
            return desc
        fp = np.vstack([self.get(s)[1] for s in smiles_list]).astype(np.float32)
        return np.hstack([desc, fp])


def load_or_build_store(smiles: Iterable[str], cache_path: Path = CACHE, n_jobs: int = -1, verbose: bool = True) -> FeatureStore:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    needed = list(dict.fromkeys(s for s in smiles if s))
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=True)
        smiles_arr = list(data["smiles"])
        desc = data["desc"]
        fp = data["fp"]
        index = {s: i for i, s in enumerate(smiles_arr)}
    else:
        smiles_arr, index = [], {}
        desc = np.zeros((0, len(DESCRIPTOR_NAMES)), dtype=np.float32)
        fp = np.zeros((0, 512), dtype=np.uint8)
    missing = [s for s in needed if s not in index]
    if missing:
        if verbose:
            print(f"Featurizing {len(missing)} new molecules ...", flush=True)
        new_desc, new_fp, new_smiles = [], [], []
        # Featurization is done in-process.  RDKit descriptor calculation is
        # fast enough (~5 ms/molecule) and process pools can be blocked by
        # restricted sandboxes or expensive to spawn on Windows.
        for k, smi in enumerate(missing, 1):
            out = _compute_one(smi)
            if out is None:
                continue
            new_smiles.append(smi)
            new_desc.append(out[0])
            new_fp.append(out[1])
            index[smi] = len(smiles_arr) + len(new_smiles) - 1
            if verbose and k % 5000 == 0:
                print(f"  featurized {k}/{len(missing)}", flush=True)
        if new_desc:
            smiles_arr.extend(new_smiles)
            desc = np.vstack([desc, np.vstack(new_desc).astype(np.float32)])
            fp = np.vstack([fp, np.vstack(new_fp).astype(np.uint8)])
        np.savez(cache_path, smiles=np.array(smiles_arr, dtype=object), desc=desc, fp=fp)
        if verbose:
            print(f"Feature cache now has {len(smiles_arr)} molecules", flush=True)
    # Keep only needed rows in memory order?  Loading the full cache is cheap.
    return FeatureStore(smiles_arr, desc, fp)


def featurize_queries(smiles_list: list[str], feature_set: str = "desc"):
    """Featurize query SMILES, returning standardized smiles, desc and fp arrays."""
    from .chemistry import featurize_smiles

    std_list, desc_list, fp_list = [], [], []
    for smi in smiles_list:
        std = standardized_smiles(smi)
        if std is None:
            std_list.append(None)
            continue
        desc, fp = featurize_smiles(std, include_fp=True)
        if desc is None:
            std_list.append(None)
            continue
        std_list.append(std)
        desc_list.append(desc)
        fp_list.append(fp)
    if not desc_list:
        return std_list, np.zeros((0, len(DESCRIPTOR_NAMES)), dtype=np.float32), np.zeros((0, 512), dtype=np.uint8)
    return std_list, np.vstack(desc_list), np.vstack(fp_list)
