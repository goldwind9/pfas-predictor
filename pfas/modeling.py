# -*- coding: utf-8 -*-
"""Model fitting, validation and calibration for PFAS endpoints."""
from __future__ import annotations

import json
import math
import platform
import warnings
from dataclasses import asdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    cohen_kappa_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from .chemistry import DESCRIPTOR_NAMES
from .endpoints import ENDPOINTS, EndpointSpec
from .features import FeatureStore

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
SEED = 42


# ---------------------------------------------------------------------------
# Data loading / splitting
# ---------------------------------------------------------------------------
def load_endpoint_data(name: str) -> pd.DataFrame:
    spec = ENDPOINTS[name]
    df = pd.read_csv(PROCESSED / f"{name}.csv")
    df["target"] = pd.to_numeric(df["target"], errors="coerce")
    df = df[df["target"].notna() & df["smiles"].notna()].copy()
    df["smiles"] = df["smiles"].astype(str)
    df["pfas"] = df["pfas"].astype(str).str.lower().isin(["true", "1", "yes"])
    df = df.drop_duplicates(subset=["smiles"]).reset_index(drop=True)
    split = df.get("split", pd.Series([""] * len(df), index=df.index)).fillna("").astype(str)
    df["split"] = split.str.lower()
    valid = df["split"].isin(["train", "test"])
    has_official_split = bool(valid.any() and (df["split"] == "train").any() and (df["split"] == "test").any())
    if has_official_split:
        # Some OPERA records have no split value (e.g. 59 logKow and 1019 WS
        # rows).  Keep the official train/test partition and treat those rows
        # as additional training data instead of discarding the split.
        df.loc[~valid, "split"] = "train"
        df.to_csv(PROCESSED / f"{name}.csv", index=False)
    else:
        # Endpoints such as pKa, CERAPP, CoMPARA and AquaSSD come without an
        # official split.  Make a deterministic stratified or random split.
        rng = np.random.RandomState(SEED)
        if spec.task == "classification" and df["target"].nunique() > 1:
            try:
                from sklearn.model_selection import StratifiedShuffleSplit
                sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
                idx, = sss.split(np.zeros(len(df)), df["target"].astype(int))
                train_idx, test_idx = idx[0], idx[1]
            except Exception:
                perm = rng.permutation(len(df))
                n_test = max(1, int(round(0.2 * len(df))))
                test_idx, train_idx = perm[:n_test], perm[n_test:]
        else:
            perm = rng.permutation(len(df))
            n_test = max(1, int(round(0.2 * len(df))))
            test_idx, train_idx = perm[:n_test], perm[n_test:]
        df["split"] = "train"
        df.loc[test_idx, "split"] = "test"
        df.to_csv(PROCESSED / f"{name}.csv", index=False)
    return df


def make_features(df: pd.DataFrame, store: FeatureStore, spec: EndpointSpec) -> np.ndarray:
    missing = [s for s in df["smiles"] if s not in store.index]
    if missing:
        raise KeyError(f"{len(missing)} smiles missing from feature store; rebuild cache")
    desc = np.vstack([store.desc[store.index[s]] for s in df["smiles"]])
    if spec.feature_set == "desc_fp":
        fp = np.vstack([store.fp[store.index[s]] for s in df["smiles"]]).astype(np.float32)
        return np.hstack([desc, fp])
    return desc


def feature_names(feature_set: str) -> list[str]:
    if feature_set == "desc_fp":
        return list(DESCRIPTOR_NAMES) + [f"fp_{i}" for i in range(512)]
    return list(DESCRIPTOR_NAMES)


def auto_pfas_weight(df: pd.DataFrame) -> float:
    """Weight PFAS so they carry roughly 15% of the total training weight."""
    n = len(df)
    n_pfas = int(df["pfas"].sum())
    if n == 0 or n_pfas < 20:
        return 1.0
    p = n_pfas / n
    return float(min(10, max(1, round(0.15 / max(p, 1e-4)))))


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def _et(task: str, n_train: int, seed: int):
    max_features = "sqrt" if task == "classification" else 0.33
    common = dict(n_estimators=300, max_depth=12 if n_train >= 500 else 10,
                  min_samples_leaf=2 if n_train >= 500 else 1,
                  max_features=max_features, n_jobs=1, random_state=seed)
    if task == "regression":
        return ExtraTreesRegressor(**common)
    return ExtraTreesClassifier(**common)


def _hgb(task: str, n_train: int, seed: int):
    early = n_train >= 1200
    if task == "regression":
        return HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
            min_samples_leaf=15, l2_regularization=1.0,
            early_stopping=early, validation_fraction=0.1,
            n_iter_no_change=30, random_state=seed,
        )
    return HistGradientBoostingClassifier(
        max_iter=350, learning_rate=0.06, max_leaf_nodes=31,
        min_samples_leaf=20, l2_regularization=1.0,
        early_stopping=early, validation_fraction=0.1,
        n_iter_no_change=30, random_state=seed,
    )


def make_model(kind: str, task: str, n_train: int, seed: int = SEED) -> Pipeline:
    est = _et(task, n_train, seed) if kind == "et" else _hgb(task, n_train, seed)
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("model", est),
    ])


def fit_model(model: Pipeline, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None):
    if sample_weight is None:
        model.fit(X, y)
    else:
        model.fit(X, y, model__sample_weight=sample_weight)
    return model


def _predict_kind(model, X):
    """Return predictions/probabilities and model classes."""
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        classes = np.asarray(model.classes_)
        return proba, classes
    return model.predict(X), None


# ---------------------------------------------------------------------------
# Metrics and conformal calibration
# ---------------------------------------------------------------------------
def _safe_spearman(y, p) -> float:
    if len(y) < 3 or np.std(y) == 0 or np.std(p) == 0:
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = spearmanr(y, p).statistic
    return float(r) if np.isfinite(r) else float("nan")


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    n = int(len(y_true))
    if n == 0:
        return {"n": 0, "r2": float("nan"), "rmse": float("nan"), "mae": float("nan"),
                "median_ae": float("nan"), "spearman": float("nan")}
    resid = np.abs(y_true - y_pred)
    return {
        "n": n,
        "r2": float(r2_score(y_true, y_pred)) if n > 1 else float("nan"),
        "rmse": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "median_ae": float(np.median(resid)),
        "spearman": _safe_spearman(y_true, y_pred),
    }


def classification_metrics(y_true: np.ndarray, proba: np.ndarray, classes: np.ndarray) -> dict[str, Any]:
    n = int(len(y_true))
    if n == 0:
        return {"n": 0, "log_loss": float("nan")}
    y_true = y_true.astype(int)
    classes = np.asarray(classes).astype(int)
    proba = np.asarray(proba, dtype=float)
    out: dict[str, Any] = {"n": n, "classes": classes.tolist()}
    try:
        out["log_loss"] = float(log_loss(y_true, proba, labels=classes))
    except Exception:
        out["log_loss"] = float("nan")
    out["brier_macro"] = float(
        np.nanmean([
            brier_score_loss((y_true == c).astype(int), proba[:, j])
            for j, c in enumerate(classes)
        ])
    )
    if len(classes) == 2:
        y_bin = (y_true == classes[1]).astype(int)
        p = proba[:, 1]
        pred = (p >= 0.5).astype(int)
        out["positives"] = int(y_bin.sum())
        out["auroc"] = float(roc_auc_score(y_bin, p)) if 0 < y_bin.sum() < n else float("nan")
        out["auprc"] = float(average_precision_score(y_bin, p)) if 0 < y_bin.sum() < n else float("nan")
        out["brier"] = float(brier_score_loss(y_bin, p))
        out["f1"] = float(f1_score(y_bin, pred, zero_division=0))
        out["balanced_accuracy"] = float(balanced_accuracy_score(y_bin, pred))
        out["sensitivity"] = float(recall_score(y_bin, pred, zero_division=0))
        out["specificity"] = float(((pred == 0) & (y_bin == 0)).sum() / max((y_bin == 0).sum(), 1))
    else:
        y_idx = np.searchsorted(classes, y_true)
        pred_idx = np.argmax(proba, axis=1)
        out["accuracy"] = float(accuracy_score(y_idx, pred_idx))
        out["balanced_accuracy"] = float(balanced_accuracy_score(y_idx, pred_idx))
        out["f1_macro"] = float(f1_score(y_idx, pred_idx, average="macro", zero_division=0))
        try:
            out["quadratic_kappa"] = float(cohen_kappa_score(y_idx, pred_idx, weights="quadratic"))
        except Exception:
            out["quadratic_kappa"] = float("nan")
        counts = {int(c): int((y_true == c).sum()) for c in classes}
        out["class_counts"] = counts
    return out


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample split-conformal quantile."""
    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    if n == 0:
        return float("nan")
    level = min(1.0, math.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def _subset_metrics_reg(y, pred, mask):
    if int(mask.sum()) == 0:
        return {"n": 0}
    return regression_metrics(y[mask], pred[mask])


def _subset_metrics_cls(y, proba, classes, mask):
    if int(mask.sum()) == 0:
        return {"n": 0}
    return classification_metrics(y[mask], proba[mask], classes)


def _holdout_split(y, task, seed=123):
    idx = np.arange(len(y))
    if task == "classification" and len(np.unique(y)) > 1:
        try:
            tr, va = train_test_split(idx, test_size=0.15, random_state=seed, stratify=y)
            return tr, va
        except Exception:
            pass
    tr, va = train_test_split(idx, test_size=0.15, random_state=seed)
    return tr, va


# ---------------------------------------------------------------------------
# Endpoint training
# ---------------------------------------------------------------------------
def _oof_predictions(model_kind, task, X, y, weights, n_splits, seed=SEED):
    n = len(y)
    if task == "classification":
        min_count = int(pd.Series(y).value_counts().min())
        n_splits = max(2, min(n_splits, min_count))
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = list(splitter.split(X, y))
        classes = np.unique(y).astype(int)
        oof = np.zeros((n, len(classes)), dtype=float)
    else:
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = list(splitter.split(X))
        classes = None
        oof = np.zeros(n, dtype=float)
    for tr, va in splits:
        m = make_model(model_kind, task, len(tr), seed=seed)
        fit_model(m, X[tr], y[tr], weights[tr])
        if task == "classification":
            proba = m.predict_proba(X[va])
            fold_classes = np.asarray(m.classes_).astype(int)
            for j, c in enumerate(fold_classes):
                oof[va, np.where(classes == c)[0][0]] = proba[:, j]
        else:
            oof[va] = m.predict(X[va])
    return oof, classes, splits


def train_endpoint(name: str, store: FeatureStore, out_root: Path = MODELS, seed: int = SEED,
                   verbose: bool = True) -> dict:
    spec = ENDPOINTS[name]
    df = load_endpoint_data(name)
    X_all = make_features(df, store, spec)
    y_all = df["target"].values
    if spec.task == "classification":
        y_all = y_all.astype(int)
        classes_all = np.unique(y_all).astype(int)
    else:
        y_all = y_all.astype(float)
        classes_all = None
    pfas_all = df["pfas"].to_numpy(dtype=bool)
    w_pfas = auto_pfas_weight(df)
    w_all = np.where(pfas_all, w_pfas, 1.0).astype(float)
    train_mask = (df["split"] == "train").to_numpy()
    test_mask = (df["split"] == "test").to_numpy()
    if train_mask.sum() < 20 or test_mask.sum() < 5:
        raise ValueError(f"{name}: too few train/test rows ({train_mask.sum()}/{test_mask.sum()})")

    X_tr, y_tr, w_tr = X_all[train_mask], y_all[train_mask], w_all[train_mask]
    n_train = len(y_tr)

    # Model-family selection on an internal holdout of the training set.
    selection = {}
    if n_train < 400:
        model_kind = "et"
    else:
        idx_tr, idx_va = _holdout_split(y_tr, spec.task)
        scores = {}
        Xv, yv, wv = X_tr[idx_va], y_tr[idx_va], w_tr[idx_va]
        pfas_v = pfas_all[train_mask][idx_va]
        for kind in ("et", "hgb"):
            m = make_model(kind, spec.task, len(idx_tr), seed=seed)
            fit_model(m, X_tr[idx_tr], y_tr[idx_tr], w_tr[idx_tr])
            if spec.task == "regression":
                pv = m.predict(Xv)
                s_all = math.sqrt(mean_squared_error(yv, pv))
                s_pf = math.sqrt(mean_squared_error(yv[pfas_v], pv[pfas_v])) if pfas_v.sum() >= 15 else float("nan")
            else:
                proba = m.predict_proba(Xv)
                cls = np.asarray(m.classes_)
                try:
                    s_all = float(log_loss(yv, proba, labels=cls))
                except Exception:
                    s_all = float("nan")
                s_pf = float("nan")
                if pfas_v.sum() >= 15:
                    try:
                        s_pf = float(log_loss(yv[pfas_v], proba[pfas_v], labels=cls))
                    except Exception:
                        s_pf = float("nan")
            if np.isfinite(s_pf):
                score = 0.5 * s_all + 0.5 * s_pf
            else:
                score = s_all
            scores[kind] = score
            selection[kind] = {"score": score, "all": s_all, "pfas": s_pf}
        model_kind = min(scores, key=scores.get) if all(np.isfinite(v) for v in scores.values()) else "hgb"
        selection["chosen"] = model_kind

    # Evaluation model on the official train split.
    eval_model = make_model(model_kind, spec.task, n_train, seed=seed)
    fit_model(eval_model, X_tr, y_tr, w_tr)
    X_te, y_te = X_all[test_mask], y_all[test_mask]
    pfas_te = pfas_all[test_mask]
    if spec.task == "regression":
        pred_te = eval_model.predict(X_te)
        metrics_overall = regression_metrics(y_te, pred_te)
        metrics_pfas = _subset_metrics_reg(y_te, pred_te, pfas_te)
    else:
        proba_te = eval_model.predict_proba(X_te)
        names_te = np.asarray(eval_model.classes_).astype(int)
        metrics_overall = classification_metrics(y_te, proba_te, names_te)
        metrics_pfas = _subset_metrics_cls(y_te, proba_te, names_te, pfas_te)

    # Out-of-fold predictions on all labelled data for conformal calibration.
    n_splits = 3 if len(y_all) >= 2000 else 5
    oof, oof_classes, splits = _oof_predictions(model_kind, spec.task, X_all, y_all, w_all, n_splits, seed=seed)
    if spec.task == "regression":
        oof_metrics = regression_metrics(y_all, oof)
        oof_pfas_metrics = _subset_metrics_reg(y_all, oof, pfas_all)
        resid = np.abs(y_all - oof)
        calib = {
            "q90": conformal_quantile(resid, 0.10),
            "q50": conformal_quantile(resid, 0.50),
        }
        if int(pfas_all.sum()) >= 20:
            calib["q90_pfas"] = conformal_quantile(resid[pfas_all], 0.10)
            calib["q50_pfas"] = conformal_quantile(resid[pfas_all], 0.50)
        else:
            calib["q90_pfas"] = None
            calib["q50_pfas"] = None
        calib["n_oof"] = int(len(y_all))
        calib["n_oof_pfas"] = int(pfas_all.sum())
    else:
        oof_metrics = classification_metrics(y_all, oof, oof_classes)
        oof_pfas_metrics = _subset_metrics_cls(y_all, oof, oof_classes, pfas_all)
        class_pos = {int(c): j for j, c in enumerate(oof_classes.tolist())}
        p_true = np.array([oof[i, class_pos[int(y)]] for i, y in enumerate(y_all)])
        scores = 1.0 - p_true
        calib = {"q90": conformal_quantile(scores, 0.10), "q50": conformal_quantile(scores, 0.50)}
        if int(pfas_all.sum()) >= 20:
            calib["q90_pfas"] = conformal_quantile(scores[pfas_all], 0.10)
            calib["q50_pfas"] = conformal_quantile(scores[pfas_all], 0.50)
        else:
            calib["q90_pfas"] = None
            calib["q50_pfas"] = None
        calib["n_oof"] = int(len(y_all))
        calib["n_oof_pfas"] = int(pfas_all.sum())

    # Final deployment model on all labelled data.
    out_dir = out_root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    final_model = make_model(model_kind, spec.task, len(y_all), seed=seed)
    fit_model(final_model, X_all, y_all, w_all)
    joblib.dump(final_model, out_dir / "model.joblib", compress=3)

    # Applicability-domain reference set and descriptor ranges.
    ref_fp = np.vstack([store.fp[store.index[s]] for s in df["smiles"]]).astype(np.uint8)
    ref_desc = np.vstack([store.desc[store.index[s]] for s in df["smiles"]]).astype(np.float32)
    np.save(out_dir / "ref_fp.npy", ref_fp)
    np.save(out_dir / "ref_target.npy", y_all)
    (out_dir / "ref_smiles.json").write_text(json.dumps(df["smiles"].tolist(), ensure_ascii=False), encoding="utf-8")
    with np.errstate(all="ignore"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            desc_p01 = np.nanpercentile(ref_desc, 1, axis=0)
            desc_p99 = np.nanpercentile(ref_desc, 99, axis=0)
            desc_mean = np.nanmean(ref_desc, axis=0)
            desc_std = np.nanstd(ref_desc, axis=0)
    desc_valid = np.isfinite(desc_p01) & np.isfinite(desc_p99) & (desc_p99 > desc_p01)
    np.savez(
        out_dir / "desc_stats.npz",
        p01=desc_p01, p99=desc_p99, mean=desc_mean, std=desc_std, valid=desc_valid,
    )
    np.savez(out_dir / "oof.npz", y=y_all, yhat=oof, pfas=pfas_all,
             classes=oof_classes if oof_classes is not None else np.array([]))

    n_train_support = int(pfas_all[train_mask].sum())
    n_total_support = int(pfas_all.sum())
    if n_train_support >= 200:
        support = "good"
    elif n_train_support >= 50:
        support = "moderate"
    elif n_train_support >= 20:
        support = "limited"
    elif n_train_support > 0:
        support = "very limited"
    else:
        support = "none"

    metadata = {
        "endpoint": name,
        "task": spec.task,
        "unit": spec.unit,
        "description": spec.description,
        "source": spec.source,
        "positive_label": spec.positive_label,
        "feature_set": spec.feature_set,
        "feature_names": feature_names(spec.feature_set),
        "model_kind": model_kind,
        "selection": selection,
        "target_transform": "log10" if name == "LD50_oral" else "none",
        "classes": classes_all.tolist() if classes_all is not None else None,
        "n_total": int(len(df)),
        "n_train": int(n_train),
        "n_test": int(test_mask.sum()),
        "n_pfas_total": n_total_support,
        "n_pfas_train": n_train_support,
        "n_pfas_test": int(pfas_te.sum()),
        "pfas_weight": w_pfas,
        "pfas_support": support,
        "min_reliable_train": spec.min_reliable_train,
        "small_training_set": bool(n_train < spec.min_reliable_train),
        "calibration": calib,
        "metrics_test": {"overall": metrics_overall, "pfas": metrics_pfas},
        "metrics_oof": {"overall": oof_metrics, "pfas": oof_pfas_metrics},
        "ad_similarity_thresholds": {"high": 0.55, "medium": 0.35},
        "created_by": "pfas_predictor 0.1.0",
        "python": platform.python_version(),
        "sklearn": __import__("sklearn").__version__,
        "rdkit": __import__("rdkit").__version__,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    if verbose:
        msg = f"[{name}] kind={model_kind} n={len(df)} pfas={n_total_support} support={support} weight={w_pfas} "
        if spec.task == "regression":
            msg += f"test R2={metrics_overall.get('r2', float('nan')):.3f} RMSE={metrics_overall.get('rmse', float('nan')):.3f}"
            if metrics_pfas.get("n", 0) > 0:
                msg += f" | PFAS n={metrics_pfas['n']} RMSE={metrics_pfas.get('rmse', float('nan')):.3f}"
        else:
            msg += f"test logloss={metrics_overall.get('log_loss', float('nan')):.3f}"
            if metrics_overall.get("auroc") is not None and np.isfinite(metrics_overall.get("auroc", float("nan"))):
                msg += f" AUROC={metrics_overall['auroc']:.3f} AUPRC={metrics_overall.get('auprc', float('nan')):.3f}"
            elif metrics_overall.get("accuracy") is not None:
                msg += f" acc={metrics_overall.get('accuracy', float('nan')):.3f} macroF1={metrics_overall.get('f1_macro', float('nan')):.3f}"
            if metrics_pfas.get("n", 0) > 0 and metrics_pfas.get("auroc") is not None and np.isfinite(metrics_pfas.get("auroc", float("nan"))):
                msg += f" | PFAS n={metrics_pfas['n']} AUROC={metrics_pfas['auroc']:.3f}"
        print(msg, flush=True)
    return metadata


def write_training_summary(out_root: Path = MODELS) -> pd.DataFrame:
    rows = []
    for name in ENDPOINTS:
        p = out_root / name / "metadata.json"
        if not p.exists():
            continue
        meta = json.loads(p.read_text(encoding="utf-8"))
        row = {
            "endpoint": name,
            "task": meta["task"],
            "unit": meta["unit"],
            "model_kind": meta["model_kind"],
            "n_total": meta["n_total"],
            "n_train": meta["n_train"],
            "n_test": meta["n_test"],
            "n_pfas_total": meta["n_pfas_total"],
            "n_pfas_train": meta["n_pfas_train"],
            "pfas_support": meta["pfas_support"],
            "pfas_weight": meta["pfas_weight"],
            "calibrated": True,
        }
        for key in ["r2", "rmse", "mae", "spearman"]:
            row[f"test_{key}"] = meta["metrics_test"]["overall"].get(key)
            row[f"test_pfas_{key}"] = meta["metrics_test"]["pfas"].get(key)
        for key in ["auroc", "auprc", "log_loss", "brier", "f1", "balanced_accuracy",
                    "accuracy", "f1_macro", "quadratic_kappa"]:
            row[f"test_{key}"] = meta["metrics_test"]["overall"].get(key)
            row[f"test_pfas_{key}"] = meta["metrics_test"]["pfas"].get(key)
        row["test_overall_n"] = meta["metrics_test"]["overall"].get("n")
        row["test_pfas_n"] = meta["metrics_test"]["pfas"].get("n")
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(out_root / "training_summary.csv", index=False)
    return summary
