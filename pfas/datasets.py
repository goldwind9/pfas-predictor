# -*- coding: utf-8 -*-
"""Data extraction and curation for OPERA and AquaSSD PFAS datasets."""
from __future__ import annotations

import json
import math
import os
import re
import time
import urllib.parse
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
from rdkit import Chem

from .chemistry import is_pfas_mol, standardized_smiles

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

OPERA_ZIP = RAW / "opera_data.zip"
AQUA_FILES = [RAW / "aquassd_freshwater_pfas.csv", RAW / "aquassd_saltwater_pfas.csv"]
CAS_MAP = RAW / "cas_smiles_map.json"


def _norm_split(raw: str) -> str:
    if raw is None:
        return ""
    s = str(raw).strip().lower()
    if s in {"tr", "train", "training", "1", "t"}:
        return "train"
    if s in {"tst", "test", "testing", "0", "v", "valid", "validation"}:
        return "test"
    return ""


def _parse_sdf_props(lines: list[str]) -> dict[str, str]:
    props: dict[str, str] = {}
    i = 0
    while i < len(lines):
        m = re.match(r">\s*<([^>]+)>", lines[i])
        if not m:
            i += 1
            continue
        key = m.group(1).strip()
        i += 1
        vals: list[str] = []
        while i < len(lines) and lines[i].strip() != "" and not lines[i].startswith(">"):
            vals.append(lines[i].rstrip("\r\n"))
            i += 1
        props[key] = "\n".join(vals).strip()
    return props


def iter_sdf_props(zf: zipfile.ZipFile, member: str) -> Iterator[dict[str, str]]:
    with zf.open(member) as fh:
        buf: list[str] = []
        for raw_line in fh:
            line = raw_line.decode("utf-8", "replace")
            if line.startswith("$$$$"):
                if buf:
                    yield _parse_sdf_props(buf)
                buf = []
            else:
                buf.append(line)
        if buf:
            yield _parse_sdf_props(buf)


def _to_float(v: str) -> float | None:
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _record_name_cas(props: dict[str, str]) -> tuple[str, str]:
    name = (
        props.get("preferred_name")
        or props.get("Name")
        or props.get("CHEMICAL NAME")
        or props.get("Substance_Name")
        or ""
    )
    cas = (
        props.get("CAS")
        or props.get("CASRN")
        or props.get("casrn")
        or props.get("Substance_CASRN")
        or ""
    )
    return name.strip(), cas.strip()


def _finalize(
    rows: list[dict],
    out_name: str,
    target_transform=None,
    drop_nonpositive: bool = False,
    classification: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Standardize, deduplicate and save one endpoint table."""
    if not rows:
        return pd.DataFrame(columns=["smiles", "name", "cas", "target", "split", "pfas"]), {}
    df = pd.DataFrame(rows)
    df["smiles_std"] = [standardized_smiles(s) if isinstance(s, str) else None for s in df["smiles"]]
    df = df[df["smiles_std"].notna()].copy()
    df["target"] = pd.to_numeric(df["target"], errors="coerce")
    if drop_nonpositive:
        df = df[df["target"] > 0].copy()
    df = df[df["target"].notna()].copy()
    if target_transform is not None:
        df["target"] = df["target"].map(target_transform)
        df = df[df["target"].notna()].copy()
    if df.empty:
        return df, {"raw": len(rows), "clean": 0}

    # Majority vote for classification labels, median for regression values.
    agg = {}
    for col in df.columns:
        if col in ("smiles_std", "name", "cas", "split", "target"):
            continue
        agg[col] = "first"
    is_cls = classification or str(df["target"].dtype) in ("int64", "int32") or set(
        np.unique(df["target"].dropna()).tolist()
    ).issubset({0.0, 1.0})
    if is_cls:
        target_agg = lambda s: float(Counter(s.dropna()).most_common(1)[0][0])
    else:
        target_agg = "median"
    # Split: keep test if any record is test, else train/empty.
    def split_agg(s):
        vals = [x for x in s.dropna().astype(str) if x]
        if "test" in vals:
            return "test"
        if "train" in vals:
            return "train"
        return ""

    grouped = df.groupby("smiles_std", sort=False).agg(
        name=("name", "first"),
        cas=("cas", "first"),
        target=("target", target_agg),
        split=("split", split_agg),
        target_n=("target", "size"),
    )
    grouped = grouped.reset_index()
    mols = [Chem.MolFromSmiles(s) for s in grouped["smiles_std"]]
    grouped["pfas"] = [bool(m is not None and is_pfas_mol(m)) for m in mols]
    out = grouped.rename(columns={"smiles_std": "smiles"})
    out = out[["smiles", "name", "cas", "target", "split", "target_n", "pfas"]]
    out.to_csv(PROCESSED / f"{out_name}.csv", index=False)
    summary = {
        "endpoint": out_name,
        "raw_records": len(rows),
        "clean_unique": len(out),
        "pfas": int(out["pfas"].sum()),
        "train": int((out["split"] == "train").sum()),
        "test": int((out["split"] == "test").sum()),
        "target_mean": float(out["target"].mean()),
        "target_std": float(out["target"].std()),
        "target_min": float(out["target"].min()),
        "target_max": float(out["target"].max()),
    }
    return out, summary


STANDARD_FILES = [
    ("logKow", "LogP_QR.sdf", "LogP", "Tr_1_Tst_0"),
    ("logWS", "WS_QR.sdf", "LogMolar", "Tr_1_Tst_0"),
    ("logVP", "VP_QR.sdf", "LogVP", "Tr_1_Tst_0"),
    ("logHL", "HL_QR.sdf", "LogHL", "Tr_1_Tst_0"),
    ("MP", "MP_QR.sdf", "MP", "Tr_1_Tst_0"),
    ("BP", "BP_QR.sdf", "BP", "Tr_1_Tst_0"),
    ("logKoc", "KOC_QR.sdf", "LogKOC", "Tr_1_Tst_0"),
    ("logKoa", "KOA_QR.sdf", "LogKOA", "Tr_1_Tst_0"),
    ("logBCF", "BCF_QR.sdf", "LogBCF", "Tr_1_Tst_0"),
    ("logOH", "AOH_QR.sdf", "LogOH", "Tr_1_Tst_0"),
    ("logHalfLife", "Biodeg_QR.sdf", "LogHalfLife", "Tr_1_Tst_0"),
    ("readyBiodeg", "RBiodeg_QR.sdf", "Ready_Biodeg", "Tr_1_Tst_0"),
]


def extract_opera(zip_path: Path = OPERA_ZIP) -> tuple[list[dict], dict[str, str]]:
    """Extract all configured OPERA endpoints; returns summaries and CAS->SMILES."""
    PROCESSED.mkdir(parents=True, exist_ok=True)
    summaries: list[dict] = []
    cas_map: dict[str, str] = {}
    with zipfile.ZipFile(zip_path) as zf:
        # Ordinary regression/classification files.
        for endpoint, member, field, split_field in STANDARD_FILES:
            rows = []
            for props in iter_sdf_props(zf, member):
                smi = props.get("Canonical_QSARr") or props.get("Original_SMILES")
                if not smi:
                    continue
                val = _to_float(props.get(field, ""))
                if val is None:
                    continue
                name, cas = _record_name_cas(props)
                if cas and smi:
                    cas_map.setdefault(cas, smi)
                rows.append({
                    "smiles": smi,
                    "name": name,
                    "cas": cas,
                    "target": val,
                    "split": _norm_split(props.get(split_field, "")),
                })
            out, summ = _finalize(rows, endpoint)
            if out.empty:
                summ = {"endpoint": endpoint, "raw_records": len(rows), "clean_unique": 0}
            summaries.append(summ)
            print(f"{endpoint:16s} records={summ.get('raw_records')} clean={summ.get('clean_unique')} pfas={summ.get('pfas')} train={summ.get('train')} test={summ.get('test')}", flush=True)

        # pKa acid and base.
        acid_rows, base_rows = [], []
        for props in iter_sdf_props(zf, "pKa_QR.sdf"):
            smi = props.get("Canonical_QSARr") or props.get("Original_SMILES")
            if not smi:
                continue
            name, cas = _record_name_cas(props)
            if cas:
                cas_map.setdefault(cas, smi)
            va = _to_float(props.get("pKa_a", ""))
            vb = _to_float(props.get("pKa_b", ""))
            if va is not None:
                acid_rows.append({"smiles": smi, "name": name, "cas": cas, "target": va, "split": ""})
            if vb is not None:
                base_rows.append({"smiles": smi, "name": name, "cas": cas, "target": vb, "split": ""})
        for endpoint, rows in [("pKa_acid", acid_rows), ("pKa_base", base_rows)]:
            out, summ = _finalize(rows, endpoint)
            summaries.append(summ)
            print(f"{endpoint:16s} records={summ.get('raw_records')} clean={summ.get('clean_unique')} pfas={summ.get('pfas')}", flush=True)

        # CATMoS: rat oral LD50 (mg/kg) and GHS category derived from LD50.
        ld_rows, ghs_rows = [], []
        for props in iter_sdf_props(zf, "CATMoS_QR50k.sdf"):
            smi = props.get("Canonical_QSARr") or props.get("Original_SMILES")
            if not smi:
                continue
            name, cas = _record_name_cas(props)
            if cas:
                cas_map.setdefault(cas, smi)
            val = _to_float(props.get("CATMoS_LD50_mgkg", ""))
            if val is None or val <= 0:
                continue
            split = _norm_split(props.get("CATMoS_Tr_Tst", ""))
            ld_rows.append({"smiles": smi, "name": name, "cas": cas, "target": val, "split": split})
            if val <= 5:
                ghs = 1
            elif val <= 50:
                ghs = 2
            elif val <= 300:
                ghs = 3
            elif val <= 2000:
                ghs = 4
            else:
                ghs = 5
            ghs_rows.append({"smiles": smi, "name": name, "cas": cas, "target": ghs, "split": split})
        for endpoint, rows, transform in [
            ("LD50_oral", ld_rows, lambda x: math.log10(x)),
            ("GHS_acute", ghs_rows, None),
        ]:
            out, summ = _finalize(
                rows, endpoint, target_transform=transform,
                classification=(endpoint == "GHS_acute"),
            )
            summaries.append(summ)
            print(f"{endpoint:16s} records={summ.get('raw_records')} clean={summ.get('clean_unique')} pfas={summ.get('pfas')} train={summ.get('train')} test={summ.get('test')}", flush=True)

        # CERAPP: ER binding/agonism/antagonism (experimental binary labels).
        for endpoint, field in [
            ("ER_binding", "Observed_class_binding"),
            ("ER_agonist", "Observed_class_agonist"),
            ("ER_antagonist", "Observed_class_antagonist"),
        ]:
            rows = []
            for props in iter_sdf_props(zf, "CERAPP_QR.sdf"):
                smi = props.get("Canonical_QSARr") or props.get("Original_SMILES_all") or props.get("Original_SMILES")
                if not smi:
                    continue
                val = _to_float(props.get(field, ""))
                if val not in (0.0, 1.0):
                    continue
                name, cas = _record_name_cas(props)
                if cas:
                    cas_map.setdefault(cas, smi)
                rows.append({"smiles": smi, "name": name, "cas": cas, "target": int(val), "split": ""})
            out, summ = _finalize(rows, endpoint, classification=True)
            summaries.append(summ)
            print(f"{endpoint:16s} records={summ.get('raw_records')} clean={summ.get('clean_unique')} pfas={summ.get('pfas')} positives={summ.get('target_mean')}", flush=True)

        # CoMPARA: AR binding/agonism/antagonism.
        for endpoint, field in [
            ("AR_binding", "BD_class_Exp_binary"),
            ("AR_agonist", "AG_class_Exp_binary"),
            ("AR_antagonist", "AN_class_Exp_binary"),
        ]:
            rows = []
            for props in iter_sdf_props(zf, "CoMPARA_QR.sdf"):
                smi = props.get("Canonical_QSARr") or props.get("Original_SMILES_all") or props.get("Original_SMILES")
                if not smi:
                    continue
                val = _to_float(props.get(field, ""))
                if val not in (0.0, 1.0):
                    continue
                name, cas = _record_name_cas(props)
                if cas:
                    cas_map.setdefault(cas, smi)
                rows.append({"smiles": smi, "name": name, "cas": cas, "target": int(val), "split": ""})
            out, summ = _finalize(rows, endpoint, classification=True)
            summaries.append(summ)
            print(f"{endpoint:16s} records={summ.get('raw_records')} clean={summ.get('clean_unique')} pfas={summ.get('pfas')} positives={summ.get('target_mean')}", flush=True)

    CAS_MAP.write_text(json.dumps(cas_map, ensure_ascii=False, indent=0), encoding="utf-8")
    return summaries, cas_map


def _pubchem_smiles(cas: str, timeout: int = 20) -> str | None:
    q = urllib.parse.quote(cas)
    url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
        f"{q}/property/IsomericSMILES,CanonicalSMILES/JSON"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "pfas-predictor/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
        props = data["PropertyTable"]["Properties"][0]
        return props.get("IsomericSMILES") or props.get("CanonicalSMILES") or props.get("SMILES")
    except Exception:
        return None


def build_cas_map(extra_names: dict[str, str] | None = None, max_queries: int = 500) -> dict[str, str]:
    """Extend CAS->SMILES map using PubChem for CAS numbers in AquaSSD."""
    if CAS_MAP.exists():
        cas_map = json.loads(CAS_MAP.read_text(encoding="utf-8"))
    else:
        cas_map = {}
    frames = []
    for fp in AQUA_FILES:
        if fp.exists():
            frames.append(pd.read_csv(fp, encoding="latin-1"))
    if not frames:
        return cas_map
    df = pd.concat(frames, ignore_index=True)
    cas_list = [str(c).strip() for c in df["CAS Number"].dropna().unique()]
    todo = [c for c in cas_list if c and c not in cas_map]
    print(f"CAS mapping: {len(cas_list)} CAS, {len(todo)} need lookup", flush=True)
    for i, cas in enumerate(todo[:max_queries], 1):
        smi = _pubchem_smiles(cas)
        if smi is None and extra_names:
            nm = extra_names.get(cas)
            if nm:
                smi = _pubchem_smiles(nm)
        if smi:
            cas_map[cas] = smi
        if i % 20 == 0:
            print(f"  looked up {i}/{min(len(todo), max_queries)}", flush=True)
            CAS_MAP.write_text(json.dumps(cas_map, ensure_ascii=False, indent=0), encoding="utf-8")
        time.sleep(0.2)
    CAS_MAP.write_text(json.dumps(cas_map, ensure_ascii=False, indent=0), encoding="utf-8")
    return cas_map


def extract_aquatic(cas_map: dict[str, str] | None = None) -> list[dict]:
    """Curate AquaSSD PFAS acute fish/invertebrate toxicity records."""
    if cas_map is None:
        cas_map = json.loads(CAS_MAP.read_text(encoding="utf-8")) if CAS_MAP.exists() else {}
    frames = []
    for fp in AQUA_FILES:
        if not fp.exists():
            continue
        d = pd.read_csv(fp, encoding="latin-1")
        d = d.rename(columns={"Species Scientific Name": "Species", "Type (Acute/Chronic)": "Type"})
        d["source_file"] = fp.name
        frames.append(d)
    if not frames:
        return []
    df = pd.concat(frames, ignore_index=True)
    df["Phyla"] = df["Phyla"].astype(str).str.strip()
    df["Type"] = df["Type"].astype(str).str.strip().str.upper()
    df["Indicator"] = df["Indicator"].astype(str).str.strip().str.upper()
    df = df[(df["Type"] == "A") & (df["Indicator"].isin(["LC50", "EC50"]))].copy()
    df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
    df = df[df["Value"] > 0].copy()
    df["cas"] = df["CAS Number"].astype(str).str.strip()
    df["smiles"] = df["cas"].map(cas_map)
    df = df[df["smiles"].notna()].copy()
    df["smiles_std"] = df["smiles"].map(standardized_smiles)
    df = df[df["smiles_std"].notna()].copy()
    # Use the median acute value across species and salts for each chemical.
    df["target"] = np.log10(df["Value"])

    summaries = []
    for endpoint, phylum in [("LC50_fish", "Fish"), ("EC50_daphnia", "Invertebrates")]:
        sub = df[df["Phyla"] == phylum].copy()
        if sub.empty:
            summaries.append({"endpoint": endpoint, "raw_records": 0, "clean_unique": 0})
            continue
        grp = sub.groupby("smiles_std").agg(
            name=("Substance Name", "first"),
            cas=("cas", "first"),
            target=("target", "median"),
            target_n=("target", "size"),
        ).reset_index()
        mols = [Chem.MolFromSmiles(s) for s in grp["smiles_std"]]
        grp["pfas"] = [bool(m is not None and is_pfas_mol(m)) for m in mols]
        grp["split"] = ""
        out = grp.rename(columns={"smiles_std": "smiles"})[
            ["smiles", "name", "cas", "target", "split", "target_n", "pfas"]
        ]
        out.to_csv(PROCESSED / f"{endpoint}.csv", index=False)
        summ = {
            "endpoint": endpoint,
            "raw_records": int(len(sub)),
            "clean_unique": int(len(out)),
            "pfas": int(out["pfas"].sum()),
            "train": 0,
            "test": 0,
            "target_mean": float(out["target"].mean()),
            "target_std": float(out["target"].std()),
            "target_min": float(out["target"].min()),
            "target_max": float(out["target"].max()),
        }
        summaries.append(summ)
        print(f"{endpoint:16s} records={len(sub)} clean={len(out)} pfas={out['pfas'].sum()}", flush=True)
    return summaries


def prepare_all() -> pd.DataFrame:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    summaries, _ = extract_opera()
    if CAS_MAP.exists():
        summaries += extract_aquatic()
    else:
        print("CAS map not found; skipping aquatic extraction", flush=True)
    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(PROCESSED / "dataset_summary.csv", index=False)
    return summary_df
