# -*- coding: utf-8 -*-
"""Command line interface for the PFAS predictor."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from .endpoints import ENDPOINTS
from .modeling import MODELS
from .predict import list_models, predict_dataframe


def _read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".csv", ".txt"}:
        for enc in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                return pd.read_csv(path, encoding=enc)
            except UnicodeDecodeError:
                continue
        return pd.read_csv(path, encoding="latin-1")
    if suffix in {".tsv", ".tab"}:
        return pd.read_csv(path, sep="\t", encoding="utf-8-sig")
    if suffix in {".json", ".jsonl"}:
        return pd.read_json(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError(f"unsupported input format: {suffix}")


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    cols = {str(c).strip().lower(): c for c in df.columns}
    smiles_col = None
    for key, col in cols.items():
        if key == "smiles" or key == "canonical_smiles" or key == "isomeric_smiles":
            smiles_col = col
            break
    if smiles_col is None:
        for key, col in cols.items():
            if "smiles" in key and "parent" not in key and "母体" not in key:
                smiles_col = col
                break
    if smiles_col is None:
        raise ValueError("no SMILES column found; expected a column named 'smiles'")
    df = df.rename(columns={smiles_col: "smiles"})
    name_col = None
    for candidate in ["name", "compound_name", "chemical_name", "产物名称", "结构名称", "名称"]:
        for c in df.columns:
            if str(c).strip().lower() == candidate.lower() or str(c).strip() == candidate:
                name_col = c
                break
        if name_col:
            break
    if name_col and name_col != "name":
        df = df.rename(columns={name_col: "name"})
    id_col = None
    for candidate in ["compound_id", "id", "序号", "no", "编号"]:
        for c in df.columns:
            if str(c).strip().lower() == candidate.lower() or str(c).strip() == candidate:
                id_col = c
                break
        if id_col:
            break
    if id_col and id_col != "compound_id":
        df = df.rename(columns={id_col: "compound_id"})
    return df


def cmd_list(args) -> None:
    avail = list_models()
    print(f"available endpoints ({len(avail)}):")
    for name in avail:
        meta = json.loads((MODELS / name / "metadata.json").read_text(encoding="utf-8"))
        print(f"  {name:16s} {meta['task']:14s} unit={meta['unit']:26s} "
              f"n_train={meta['n_train']:6d} pfas_train={meta['n_pfas_train']:4d} "
              f"support={meta['pfas_support']}")
    print("\nall defined endpoints:")
    for name, spec in ENDPOINTS.items():
        if name not in avail:
            print(f"  {name:16s} {spec.task:14s} unit={spec.unit:26s} (model not trained)")


def cmd_predict(args) -> None:
    if args.smiles:
        df = pd.DataFrame([{"name": args.name or "query", "smiles": args.smiles}])
    else:
        if not args.input:
            raise SystemExit("provide --input or --smiles")
        df = _read_table(Path(args.input))
        df = _normalize_columns(df)
    endpoints = None if not args.endpoints else [x.strip() for x in args.endpoints.split(",") if x.strip()]
    wide, long, invalid = predict_dataframe(df, outdir=args.output, endpoints=endpoints)
    print(f"predicted {len(wide)} valid compound(s), {len(long)} compound-endpoint rows")
    if len(invalid):
        print(f"{len(invalid)} invalid row(s); see invalid_compounds.csv")
    print(f"written to {Path(args.output).resolve()}")
    if args.smiles and len(wide):
        selected = endpoints if endpoints else [
            "logKow", "logWS", "logVP", "logBCF", "logKoc", "logOH",
            "LD50_oral", "GHS_acute", "ER_binding", "AR_binding", "LC50_fish",
        ]
        cols = ["name", "smiles_std"]
        for ep in selected:
            if ep in wide.columns and ep not in cols:
                cols.append(ep)
            for suffix in ("_prob", "_class", "_lower90", "_upper90", "_AD", "_confidence"):
                c = f"{ep}{suffix}"
                if c in wide.columns and c not in cols:
                    cols.append(c)
        print(wide[cols].to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(prog="pfas", description="PFAS property and toxicity predictor")
    sub = ap.add_subparsers(dest="command", required=True)
    p_list = sub.add_parser("list", help="list trained endpoints")
    p_list.set_defaults(func=cmd_list)
    p_pred = sub.add_parser("predict", help="predict properties/toxicity for SMILES")
    p_pred.add_argument("--input", help="CSV/TSV/XLSX/JSON file with a smiles column")
    p_pred.add_argument("--smiles", help="single SMILES query")
    p_pred.add_argument("--name", help="name for single query")
    p_pred.add_argument("--output", default="results", help="output directory")
    p_pred.add_argument("--endpoints", help="comma separated endpoint names (default: all trained)")
    p_pred.set_defaults(func=cmd_predict)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
