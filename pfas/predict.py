# -*- coding: utf-8 -*-
"""Prediction service for the trained PFAS models."""
from __future__ import annotations

import datetime as _dt
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem

from .chemistry import (
    DESCRIPTOR_NAMES,
    featurize_smiles,
    is_pfas,
    is_pfas_mol,
    mol_from_any,
    pfas_class_label,
    standardized_smiles,
    summarize_mol,
)
from .endpoints import ENDPOINT_NAMES, ENDPOINTS
from .modeling import MODELS

RT_ATM_M3_MOL = 0.0244595  # R*T at 298.15 K, atm m3 mol-1
OH_CONC = 1.5e6            # molecules cm-3, tropospheric average


@dataclass
class LoadedEndpoint:
    name: str
    meta: dict
    model: Any
    ref_fp: np.ndarray
    ref_target: np.ndarray
    ref_smiles: list[str]
    desc_p01: np.ndarray
    desc_p99: np.ndarray
    desc_valid: np.ndarray


def list_models(model_root: Path = MODELS) -> list[str]:
    return [n for n in ENDPOINT_NAMES if (model_root / n / "metadata.json").exists()]


def load_endpoint(name: str, model_root: Path = MODELS) -> LoadedEndpoint:
    d = model_root / name
    meta = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
    model = joblib.load(d / "model.joblib")
    ref_fp = np.load(d / "ref_fp.npy")
    ref_target = np.load(d / "ref_target.npy")
    ref_smiles = json.loads((d / "ref_smiles.json").read_text(encoding="utf-8"))
    stats = np.load(d / "desc_stats.npz")
    return LoadedEndpoint(
        name=name, meta=meta, model=model, ref_fp=ref_fp, ref_target=ref_target,
        ref_smiles=ref_smiles, desc_p01=stats["p01"], desc_p99=stats["p99"],
        desc_valid=stats["valid"],
    )


def _feature_matrix(desc: np.ndarray, fp: np.ndarray, feature_set: str) -> np.ndarray:
    if feature_set == "desc_fp":
        return np.hstack([desc, fp.astype(np.float32)])
    return desc


def _tanimoto_batch(q_fp: np.ndarray, ref_fp: np.ndarray) -> np.ndarray:
    q = q_fp.astype(np.float32)
    r = ref_fp.astype(np.float32)
    inter = q @ r.T
    union = q.sum(axis=1, keepdims=True) + r.sum(axis=1, keepdims=True).T - inter
    return inter / np.maximum(union, 1.0)


def _pfas_performance(meta: dict) -> str:
    """PFAS-only out-of-fold performance relative to the global model."""
    if int(meta.get("n_pfas_train", 0)) == 0:
        return "none"
    oof = meta.get("metrics_oof", {}).get("pfas", {})
    n = int(oof.get("n", 0) or 0)
    if n < 20:
        return "unknown"
    if meta["task"] == "regression":
        r2 = oof.get("r2")
        if r2 is not None and np.isfinite(r2):
            if r2 >= 0.7:
                return "good"
            if r2 >= 0.4:
                return "moderate"
            return "poor"
        return "unknown"
    classes = meta.get("classes") or []
    if len(classes) == 2:
        auroc = oof.get("auroc")
        if auroc is not None and np.isfinite(auroc):
            if auroc >= 0.8:
                return "good"
            if auroc >= 0.7:
                return "moderate"
            return "poor"
        return "unknown"
    qwk = oof.get("quadratic_kappa")
    if qwk is not None and np.isfinite(qwk):
        if qwk >= 0.6:
            return "good"
        if qwk >= 0.4:
            return "moderate"
        return "poor"
    return "unknown"


def _confidence(ad: str, small_train: bool, n_train: int, is_pfas_q: bool, support: str,
                pfas_perf: str = "unknown", desc_oob: float = 0.0) -> str:
    score = 3
    if ad == "low":
        score -= 2
    elif ad == "medium":
        score -= 1
    if small_train:
        score -= 1
    if is_pfas_q:
        if support == "none":
            score -= 2
        elif support == "very limited":
            score -= 1
        if pfas_perf == "poor":
            score -= 2
        elif pfas_perf == "unknown":
            score -= 1
    if n_train < 100:
        score -= 1
    if desc_oob > 0.10:
        score -= 1
    if desc_oob > 0.25:
        score -= 1
    return "high" if score >= 3 else "medium" if score == 2 else "low" if score == 1 else "very low"


def _class_labels(classes: list[int], positive_label: str | None) -> dict[int, str]:
    classes = [int(c) for c in classes]
    if len(classes) == 2:
        if positive_label:
            return {classes[0]: f"not_{positive_label}", classes[1]: positive_label}
        return {classes[0]: "negative", classes[1]: "positive"}
    if classes and classes[0] >= 1 and classes[-1] <= 5 and len(classes) == 5:
        return {c: f"GHS {c}" for c in classes}
    return {c: str(c) for c in classes}


def _predict_one_endpoint(ep: LoadedEndpoint, query_std: list[str | None], desc: np.ndarray, fp: np.ndarray,
                          is_pfas_q: np.ndarray) -> list[dict]:
    meta = ep.meta
    n = len(query_std)
    out_rows: list[dict] = []
    pfas_perf = _pfas_performance(meta)
    X = _feature_matrix(desc, fp, meta["feature_set"])
    n_ref = len(ep.ref_fp)
    if n_ref:
        sims = _tanimoto_batch(fp, ep.ref_fp)
        max_sim = sims.max(axis=1)
        top5 = np.mean(np.sort(sims, axis=1)[:, -min(5, n_ref):], axis=1)
        nn_idx = sims.argmax(axis=1)
        nn_value = ep.ref_target[nn_idx]
        nn_smiles = [ep.ref_smiles[i] for i in nn_idx]
    else:
        max_sim = np.zeros(n)
        top5 = np.zeros(n)
        nn_value = np.full(n, np.nan)
        nn_smiles = [""] * n
    oob_count = ((desc < ep.desc_p01) | (desc > ep.desc_p99))
    valid = ep.desc_valid
    # nan comparisons are False; ignore invalid descriptors
    oob_frac = np.where(valid.sum() > 0, (oob_count & valid[None, :]).sum(axis=1) / max(valid.sum(), 1), 0.0)

    labels_map = _class_labels(meta["classes"], meta.get("positive_label")) if meta["task"] == "classification" else None
    if meta["task"] == "regression":
        yhat = np.asarray(ep.model.predict(X), dtype=float)
        q90_all = meta["calibration"].get("q90", float("nan"))
        q90_pf = meta["calibration"].get("q90_pfas")
        q50_all = meta["calibration"].get("q50", float("nan"))
        q50_pf = meta["calibration"].get("q50_pfas")
        for i in range(n):
            use_pf = bool(is_pfas_q[i]) and q90_pf is not None and np.isfinite(q90_pf)
            q90 = float(q90_pf) if use_pf else float(q90_all)
            q50 = float(q50_pf) if (bool(is_pfas_q[i]) and q50_pf is not None and np.isfinite(q50_pf)) else float(q50_all)
            ad = "high" if max_sim[i] >= 0.55 else "medium" if max_sim[i] >= 0.35 else "low"
            n_train = meta["n_train"]
            rec = {
                "endpoint": ep.name,
                "task": "regression",
                "prediction": float(yhat[i]),
                "unit": meta["unit"],
                "lower90": float(yhat[i] - q90),
                "upper90": float(yhat[i] + q90),
                "q90": q90,
                "q50": q50,
                "probability": None,
                "predicted_class": None,
                "conformal_set": None,
                "class_probabilities": None,
                "nn_value": float(nn_value[i]) if np.isfinite(nn_value[i]) else None,
                "nn_smiles": nn_smiles[i],
                "max_similarity": float(max_sim[i]),
                "mean_top5_similarity": float(top5[i]),
                "desc_oob_fraction": float(oob_frac[i]),
                "applicability": ad,
                "confidence": _confidence(ad, bool(meta.get("small_training_set")), n_train,
                                          bool(is_pfas_q[i]), meta.get("pfas_support", "unknown"), pfas_perf,
                                          float(oob_frac[i])),
                "n_train": n_train,
                "n_pfas_train": meta["n_pfas_train"],
                "pfas_support": meta["pfas_support"],
                "pfas_performance": pfas_perf,
                "small_training_set": bool(meta.get("small_training_set")),
            }
            out_rows.append(rec)
    else:
        proba = np.asarray(ep.model.predict_proba(X), dtype=float)
        model_classes = [int(c) for c in ep.model.classes_]
        meta_classes = [int(c) for c in meta["classes"]]
        full = np.zeros((n, len(meta_classes)), dtype=float)
        for j, c in enumerate(model_classes):
            full[:, meta_classes.index(c)] = proba[:, j]
        q_all = meta["calibration"].get("q90", float("nan"))
        q_pf = meta["calibration"].get("q90_pfas")
        binary = len(meta_classes) == 2
        pos_idx = meta_classes.index(meta_classes[1]) if binary else None
        for i in range(n):
            use_pf = bool(is_pfas_q[i]) and q_pf is not None and np.isfinite(q_pf)
            q = float(q_pf) if use_pf else float(q_all)
            threshold = 1.0 - q
            set_labels = [
                labels_map[c] for j, c in enumerate(meta_classes)
                if full[i, j] >= threshold
            ]
            pred_idx = int(np.argmax(full[i]))
            pred_class = meta_classes[pred_idx]
            prob = float(full[i, pos_idx]) if binary else float(full[i, pred_idx])
            ad = "high" if max_sim[i] >= 0.55 else "medium" if max_sim[i] >= 0.35 else "low"
            n_train = meta["n_train"]
            nn_val = int(nn_value[i]) if np.isfinite(nn_value[i]) else None
            rec = {
                "endpoint": ep.name,
                "task": "classification",
                "prediction": float(prob),
                "unit": meta["unit"],
                "lower90": None,
                "upper90": None,
                "q90": q,
                "q50": None,
                "probability": prob,
                "predicted_class": labels_map[pred_class],
                "predicted_class_raw": pred_class,
                "conformal_set": ";".join(set_labels) if set_labels else "",
                "class_probabilities": json.dumps(
                    {labels_map[c]: round(float(full[i, j]), 6) for j, c in enumerate(meta_classes)},
                    ensure_ascii=False,
                ),
                "nn_value": labels_map.get(nn_val, str(nn_val)) if nn_val is not None else None,
                "nn_smiles": nn_smiles[i],
                "max_similarity": float(max_sim[i]),
                "mean_top5_similarity": float(top5[i]),
                "desc_oob_fraction": float(oob_frac[i]),
                "applicability": ad,
                "confidence": _confidence(ad, bool(meta.get("small_training_set")), n_train,
                                          bool(is_pfas_q[i]), meta.get("pfas_support", "unknown"), pfas_perf,
                                          float(oob_frac[i])),
                "n_train": n_train,
                "n_pfas_train": meta["n_pfas_train"],
                "pfas_support": meta["pfas_support"],
                "pfas_performance": pfas_perf,
                "small_training_set": bool(meta.get("small_training_set")),
            }
            out_rows.append(rec)
    return out_rows


def _safe_pow10(v: float | None) -> float | None:
    if v is None or not np.isfinite(v):
        return None
    try:
        return float(10.0 ** v)
    except OverflowError:
        return None


def _derive_wide(wide: dict, long_by_ep: dict, mw: float, summary: dict | None = None) -> None:
    """Add human-friendly derived quantities to one wide row."""
    if "logKow" in long_by_ep:
        r = long_by_ep["logKow"]
        wide["Kow"] = _safe_pow10(r["prediction"])
        wide["Kow_lower90"] = _safe_pow10(r["lower90"])
        wide["Kow_upper90"] = _safe_pow10(r["upper90"])
    if "logWS" in long_by_ep:
        r = long_by_ep["logWS"]
        wide["WS_mgL"] = _safe_pow10(r["prediction"]) * mw * 1000.0 if _safe_pow10(r["prediction"]) is not None else None
        wide["WS_mgL_lower90"] = _safe_pow10(r["lower90"]) * mw * 1000.0 if _safe_pow10(r["lower90"]) is not None else None
        wide["WS_mgL_upper90"] = _safe_pow10(r["upper90"]) * mw * 1000.0 if _safe_pow10(r["upper90"]) is not None else None
    if "logVP" in long_by_ep:
        r = long_by_ep["logVP"]
        wide["VP_Pa"] = _safe_pow10(r["prediction"]) * 133.322 if _safe_pow10(r["prediction"]) is not None else None
        wide["VP_Pa_lower90"] = _safe_pow10(r["lower90"]) * 133.322 if _safe_pow10(r["lower90"]) is not None else None
        wide["VP_Pa_upper90"] = _safe_pow10(r["upper90"]) * 133.322 if _safe_pow10(r["upper90"]) is not None else None
    if "logHL" in long_by_ep:
        r = long_by_ep["logHL"]
        wide["H_dimensionless"] = _safe_pow10(r["prediction"]) / RT_ATM_M3_MOL if _safe_pow10(r["prediction"]) is not None else None
        wide["H_dimensionless_lower90"] = _safe_pow10(r["lower90"]) / RT_ATM_M3_MOL if _safe_pow10(r["lower90"]) is not None else None
        wide["H_dimensionless_upper90"] = _safe_pow10(r["upper90"]) / RT_ATM_M3_MOL if _safe_pow10(r["upper90"]) is not None else None
    for ep, col in [("logKoc", "Koc"), ("logKoa", "Koa"), ("logBCF", "BCF")]:
        if ep in long_by_ep:
            r = long_by_ep[ep]
            wide[col] = _safe_pow10(r["prediction"])
    if "logOH" in long_by_ep:
        r = long_by_ep["logOH"]
        k = _safe_pow10(r["prediction"])
        if k:
            wide["OH_half_life_h"] = math.log(2) / (k * OH_CONC) / 3600.0
        else:
            wide["OH_half_life_h"] = None
    if "logHalfLife" in long_by_ep:
        r = long_by_ep["logHalfLife"]
        wide["biodeg_half_life_days"] = _safe_pow10(r["prediction"])
    for ep, col in [("LD50_oral", "LD50_mgkg"), ("LC50_fish", "LC50_fish_mgL"),
                    ("EC50_daphnia", "EC50_daphnia_mgL")]:
        if ep in long_by_ep:
            r = long_by_ep[ep]
            wide[col] = _safe_pow10(r["prediction"])
            wide[col + "_lower90"] = _safe_pow10(r["lower90"])
            wide[col + "_upper90"] = _safe_pow10(r["upper90"])
    # Thermodynamically consistent Koa = Kow / Kaw, with H dimensionless = Kaw.
    if "logKow" in long_by_ep and "logHL" in long_by_ep:
        rk = long_by_ep["logKow"]
        rh = long_by_ep["logHL"]
        log_rt = math.log10(RT_ATM_M3_MOL)
        wide["logKoa_derived"] = rk["prediction"] - (rh["prediction"] - log_rt)
        qk = rk.get("q90", float("nan"))
        qh = rh.get("q90", float("nan"))
        if np.isfinite(qk) and np.isfinite(qh):
            q = math.sqrt(qk * qk + qh * qh)
            wide["logKoa_derived_lower90"] = wide["logKoa_derived"] - q
            wide["logKoa_derived_upper90"] = wide["logKoa_derived"] + q
    # pH-dependent distribution coefficient for acids/bases (screening only).
    if "logKow" in long_by_ep:
        logkow = long_by_ep["logKow"]["prediction"]
        summary = summary or {}
        if summary.get("is_acidic") and "pKa_acid" in long_by_ep:
            pka = long_by_ep["pKa_acid"]["prediction"]
            for pH in (5.5, 7.4):
                try:
                    wide[f"logD_pH{pH}"] = logkow - math.log10(1.0 + 10.0 ** (pH - pka))
                except OverflowError:
                    wide[f"logD_pH{pH}"] = None
        elif summary.get("is_basic") and "pKa_base" in long_by_ep:
            pka = long_by_ep["pKa_base"]["prediction"]
            for pH in (5.5, 7.4):
                try:
                    wide[f"logD_pH{pH}"] = logkow - math.log10(1.0 + 10.0 ** (pka - pH))
                except OverflowError:
                    wide[f"logD_pH{pH}"] = None
    # Simple narcosis baseline for fish acute toxicity (mmol/L -> mg/L).
    if "logKow" in long_by_ep and mw:
        log_lc50_mmol = -0.945 * long_by_ep["logKow"]["prediction"] - 0.567
        try:
            wide["LC50_fish_narcosis_mgL"] = float(10.0 ** log_lc50_mmol) * mw
        except OverflowError:
            wide["LC50_fish_narcosis_mgL"] = None


def predict_dataframe(compounds: pd.DataFrame, outdir: Path | str | None = None,
                      endpoints: list[str] | None = None, model_root: Path = MODELS) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Predict all available endpoints for compounds with a ``smiles`` column.

    Returns (wide_df, long_df, invalid_df).  If outdir is given, CSV/JSON files
    are written there.
    """
    df = compounds.copy().reset_index(drop=True)
    if "smiles" not in df.columns:
        raise ValueError("input must contain a 'smiles' column")
    if "name" not in df.columns:
        df["name"] = [f"compound_{i+1}" for i in range(len(df))]
    if "compound_id" not in df.columns:
        df["compound_id"] = [f"CP{i+1:05d}" for i in range(len(df))]
    avail = list_models(model_root)
    if endpoints is None:
        endpoints = avail
    endpoints = [e for e in endpoints if e in avail]
    if not endpoints:
        raise RuntimeError(f"no trained models found in {model_root}")

    std_list, desc_list, fp_list = [], [], []
    invalid_rows = []
    for i, smi in enumerate(df["smiles"].astype(str)):
        std = standardized_smiles(smi)
        if std is None or Chem.MolFromSmiles(std) is None:
            invalid_rows.append({"row": i, "compound_id": df.loc[i, "compound_id"],
                                 "name": df.loc[i, "name"], "smiles": smi,
                                 "reason": "RDKit could not parse SMILES"})
            continue
        d, f = featurize_smiles(std, include_fp=True)
        if d is None:
            invalid_rows.append({"row": i, "compound_id": df.loc[i, "compound_id"],
                                 "name": df.loc[i, "name"], "smiles": smi,
                                 "reason": "featurization failed"})
            continue
        std_list.append(std)
        desc_list.append(d)
        fp_list.append(f)
    if not desc_list:
        raise ValueError("no valid SMILES in input")
    # Map unique standardized structures to rows for efficient prediction.
    unique_std = list(dict.fromkeys(std_list))
    std_to_u = {s: j for j, s in enumerate(unique_std)}
    desc_by_std = {}
    fp_by_std = {}
    for std, d, f in zip(std_list, desc_list, fp_list):
        if std not in desc_by_std:
            desc_by_std[std] = d
            fp_by_std[std] = f
    desc = np.vstack([desc_by_std[s] for s in unique_std])
    fp = np.vstack([fp_by_std[s] for s in unique_std])
    is_pfas_u = np.array([is_pfas(s) for s in unique_std], dtype=bool)
    summary_by_std = {}
    for s in unique_std:
        mol = mol_from_any(s)
        if mol is None:
            continue
        summary_by_std[s] = summarize_mol(mol)

    # Predict per endpoint on the unique structures.
    long_rows: list[dict] = []
    per_row_long: list[dict] = []
    for ep_name in endpoints:
        ep = load_endpoint(ep_name, model_root=model_root)
        recs = _predict_one_endpoint(ep, unique_std, desc, fp, is_pfas_u)
        for j, rec in enumerate(recs):
            rec["smiles_std"] = unique_std[j]
            long_rows.append(rec)

    long_df = pd.DataFrame(long_rows)
    long_df["compound_id"] = long_df["smiles_std"].map({s: None for s in unique_std})
    # Build wide rows for each valid input row.
    wide_rows = []
    ep_wide_cols = {}
    # index long rows by endpoint and standardized smiles
    long_idx = {(r["endpoint"], r["smiles_std"]): r for r in long_rows}
    for i in range(len(df)):
        smi = str(df.loc[i, "smiles"])
        std = standardized_smiles(smi)
        if std is None or std not in summary_by_std:
            continue
        summary = summary_by_std[std]
        wide = {
            "compound_id": df.loc[i, "compound_id"],
            "name": df.loc[i, "name"],
            "smiles_input": smi,
            "smiles_std": std,
            "formula": summary["formula"],
            "mw": summary["mw"],
            "is_pfas": summary["is_pfas"],
            "pfas_class": summary["pfas_class"],
        }
        by_ep = {}
        for ep_name in endpoints:
            rec = long_idx.get((ep_name, std))
            if rec is None:
                continue
            by_ep[ep_name] = rec
            if rec["task"] == "regression":
                wide[ep_name] = rec["prediction"]
                wide[f"{ep_name}_lower90"] = rec["lower90"]
                wide[f"{ep_name}_upper90"] = rec["upper90"]
            else:
                wide[f"{ep_name}_prob"] = rec["probability"]
                wide[f"{ep_name}_class"] = rec["predicted_class"]
            wide[f"{ep_name}_AD"] = rec["applicability"]
            wide[f"{ep_name}_confidence"] = rec["confidence"]
        _derive_wide(wide, by_ep, summary["mw"], summary)
        # A compact, worst-case confidence across all endpoints.
        order = {"very low": 0, "low": 1, "medium": 2, "high": 3}
        wide["worst_endpoint_confidence"] = min(
            (r["confidence"] for r in by_ep.values()), key=lambda x: order.get(x, 0)
        ) if by_ep else None
        wide["min_max_similarity"] = min((r["max_similarity"] for r in by_ep.values()), default=None)
        wide_rows.append(wide)
    wide_df = pd.DataFrame(wide_rows)

    # Attach compound identifiers/names to long rows (for all input rows, not only unique).
    # A compact long table with one row per unique structure and endpoint is more useful.
    long_df = long_df.drop(columns=["compound_id"], errors="ignore")
    # Map names/ids by standardized smiles from the first occurrence.
    std_to_meta = {}
    for i in range(len(df)):
        std = standardized_smiles(str(df.loc[i, "smiles"]))
        if std and std not in std_to_meta:
            std_to_meta[std] = (df.loc[i, "compound_id"], df.loc[i, "name"], str(df.loc[i, "smiles"]))
    long_df["compound_id"] = long_df["smiles_std"].map(lambda s: std_to_meta.get(s, (None,))[0])
    long_df["name"] = long_df["smiles_std"].map(lambda s: std_to_meta.get(s, (None, None))[1])
    long_df["smiles_input"] = long_df["smiles_std"].map(lambda s: std_to_meta.get(s, (None, None, None))[2])
    long_df["formula"] = long_df["smiles_std"].map(lambda s: summary_by_std.get(s, {}).get("formula"))
    long_df["mw"] = long_df["smiles_std"].map(lambda s: summary_by_std.get(s, {}).get("mw"))
    long_df["is_pfas"] = long_df["smiles_std"].map(lambda s: summary_by_std.get(s, {}).get("is_pfas"))
    def _warnings(rec):
        msgs = []
        if rec.get("applicability") == "low":
            msgs.append("outside applicability domain")
        elif rec.get("applicability") == "medium":
            msgs.append("borderline applicability domain")
        if rec.get("small_training_set"):
            msgs.append("small training set")
        if rec.get("is_pfas") and rec.get("pfas_support") in ("none", "very limited", "limited"):
            msgs.append(f"PFAS training support: {rec.get('pfas_support')}")
        if rec.get("is_pfas") and rec.get("pfas_performance") in ("poor", "unknown"):
            msgs.append(f"PFAS-specific validation: {rec.get('pfas_performance')}")
        try:
            if float(rec.get("desc_oob_fraction", 0)) > 0.10:
                msgs.append("descriptor extrapolation")
        except Exception:
            pass
        return "; ".join(msgs)
    long_df["warnings"] = long_df.apply(_warnings, axis=1)
    long_df = long_df[
        ["compound_id", "name", "smiles_input", "smiles_std", "formula", "mw", "is_pfas",
         "endpoint", "task", "prediction", "unit", "lower90", "upper90", "q90", "q50",
         "probability", "predicted_class", "conformal_set", "class_probabilities",
         "nn_value", "nn_smiles", "max_similarity", "mean_top5_similarity",
         "desc_oob_fraction", "applicability", "confidence", "n_train", "n_pfas_train",
         "pfas_support", "pfas_performance", "small_training_set", "warnings"]
    ]
    invalid_df = pd.DataFrame(invalid_rows)
    if outdir is not None:
        out = Path(outdir)
        out.mkdir(parents=True, exist_ok=True)
        wide_df.to_csv(out / "predictions_wide.csv", index=False)
        long_df.to_csv(out / "predictions_long.csv", index=False)
        if len(invalid_df):
            invalid_df.to_csv(out / "invalid_compounds.csv", index=False)
        meta = {
            "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "input_rows": int(len(df)),
            "valid_compounds": int(len(wide_df)),
            "unique_structures": int(len(unique_std)),
            "endpoints": endpoints,
            "rt_atm_m3_mol": RT_ATM_M3_MOL,
            "oh_concentration_molecules_cm3": OH_CONC,
            "notes": "Values are model predictions; see endpoint applicability, confidence and intervals.",
        }
        (out / "prediction_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return wide_df, long_df, invalid_df
