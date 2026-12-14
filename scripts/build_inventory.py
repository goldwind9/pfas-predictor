# -*- coding: utf-8 -*-
"""Build a deduplicated inventory of structures from the workspace PFAS study."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
sys.path.insert(0, str(ROOT))

try:
    import openpyxl  # noqa: F401
except ImportError:
    # The local Python 3.12 environment may not have openpyxl; the DSH
    # runtime ships a compatible pure-Python copy that can be appended.
    bundled = Path.home() / ".dsh" / "dsh-runtimes" / "dsh-primary-runtime" / "dependencies" / "python" / "Lib" / "site-packages"
    if bundled.exists():
        sys.path.append(str(bundled))

from pfas.chemistry import mol_from_any, pfas_class_label, standardized_smiles  # noqa: E402


def _canonical(smiles: str) -> str | None:
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    return standardized_smiles(smiles.strip())


def _add(rows: dict[str, dict], smiles: str, name: str, source: str, role: str,
         extra: dict | None = None, name_priority: int = 0) -> None:
    std = _canonical(smiles)
    if std is None:
        return
    rec = rows.get(std)
    if rec is None:
        rec = {
            "smiles": std, "name": "", "name_priority": -1,
            "sources": [], "roles": [], "extra": {},
        }
        rows[std] = rec
    if name and name_priority > rec["name_priority"]:
        rec["name"] = str(name).strip()
        rec["name_priority"] = name_priority
    if source not in rec["sources"]:
        rec["sources"].append(source)
    if role not in rec["roles"]:
        rec["roles"].append(role)
    if extra:
        rec["extra"].update({k: v for k, v in extra.items() if v not in (None, "", float("nan"))})


def main() -> None:
    rows: dict[str, dict] = {}

    # 1. Terminal-product and main-pathway workbooks.
    for fn in ["PFAS终产物清单.xlsx", "PFAS终产物清单_甲基丙烯酸酯.xlsx"]:
        fp = WORKSPACE / fn
        if not fp.exists():
            print("missing", fp)
            continue
        xls = pd.ExcelFile(fp)
        sheet1 = xls.sheet_names[0]
        d = xls.parse(sheet1)
        smi_col = next(c for c in d.columns if str(c).strip().upper() == "SMILES")
        for _, r in d.iterrows():
            name = r.get("产物名称") or r.get("缩写") or ""
            if pd.isna(name):
                name = ""
            _add(rows, r[smi_col], name, fn, "terminal_product",
                 {"abbrev": r.get("缩写"), "formula": r.get("分子式"), "carbon_count": r.get("碳数"),
                  "type": r.get("类型"), "generation_step": r.get("生成步数")},
                 name_priority=4)
        if "主转化路径" in xls.sheet_names:
            d2 = xls.parse("主转化路径")
            smi_col2 = next(c for c in d2.columns if str(c).strip().upper() == "SMILES")
            for _, r in d2.iterrows():
                _add(rows, r[smi_col2], r.get("结构名称", ""), fn, "pathway_node",
                     {"reaction": r.get("反应类型"), "formula": r.get("分子式")}, name_priority=3)

    # 2. CTS product trees (several parent substances).
    cts_path = WORKSPACE / "report" / "cts_products.json"
    if cts_path.exists():
        j = json.loads(cts_path.read_text(encoding="utf-8"))
        for prefix, block in j.items():
            for node in block.get("nodes", []):
                smi = node.get("smiles")
                if not smi:
                    continue
                nm = node.get("name") or node.get("class") or ""
                _add(rows, smi, nm, f"report/cts_products.json:{prefix}",
                     "cts_terminal" if node.get("terminal") else "cts_pathway_node",
                     {"formula": node.get("formula"), "carbon_count": node.get("nC"),
                      "nF": node.get("nF"), "yield_pct": node.get("yield_pct")},
                     name_priority=2)

    # 3. Explore-state transformation networks (all nodes, not only terminals).
    for fn in ["explore_state.json", "explore_ma_state.json"]:
        fp = WORKSPACE / fn
        if not fp.exists():
            continue
        st = json.loads(fp.read_text(encoding="utf-8"))
        edges = st.get("edges", {})
        nodes = set(edges) | {x for v in edges.values() for x in v}
        meta = st.get("node_meta", {})
        for smi in nodes:
            m = meta.get(smi, {}) if isinstance(meta, dict) else {}
            _add(rows, smi, "", fn, "explore_state_node",
                 {"likelihood": m.get("likelihood") if isinstance(m, dict) else None,
                  "production": m.get("production") if isinstance(m, dict) else None,
                  "accumulation": m.get("accumulation") if isinstance(m, dict) else None},
                 name_priority=1)

    # 4. Previously studied parent substances (from ADMETlab workbooks).
    pred_path = WORKSPACE / "report" / "pred_data.json"
    if pred_path.exists():
        pj = json.loads(pred_path.read_text(encoding="utf-8"))
        for key, val in pj.items():
            names = val.get("names", {})
            smi = names.get("smiles")
            if smi:
                _add(rows, smi, names.get("en") or names.get("cn") or key,
                     "report/pred_data.json", "previous_study_substance",
                     {"cas": names.get("cas")}, name_priority=5)

    out_rows = []
    for i, (std, rec) in enumerate(rows.items(), 1):
        mol = mol_from_any(std)
        if mol is None:
            continue
        if not rec["name"]:
            nC = sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "C")
            nF = sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "F")
            rec["name"] = f"C{nC}F{nF} {pfas_class_label(mol)}".strip()
        out_rows.append({
            "compound_id": f"INV{i:04d}",
            "name": rec["name"],
            "smiles": std,
            "source": ";".join(rec["sources"]),
            "roles": ";".join(rec["roles"]),
            "notes": json.dumps(rec["extra"], ensure_ascii=False, default=str) if rec["extra"] else "",
        })
    out = pd.DataFrame(out_rows)
    outdir = ROOT / "data" / "inventory"
    outdir.mkdir(parents=True, exist_ok=True)
    out_path = outdir / "workspace_pfas_inventory.csv"
    out.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"wrote {out_path} with {len(out)} unique structures")
    print(out["roles"].str.split(";").explode().value_counts().to_string())
    print(out.head(5).to_string(max_colwidth=80))


if __name__ == "__main__":
    main()
