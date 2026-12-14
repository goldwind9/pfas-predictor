# -*- coding: utf-8 -*-
"""Chemistry helpers: standardization, PFAS detection and featurization."""
from __future__ import annotations

from collections import deque
from functools import lru_cache
from typing import Iterable

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.DataStructs import ConvertToNumpyArray

RDLogger.DisableLog("rdApp.*")

# ---------------------------------------------------------------------------
# Descriptor list
# ---------------------------------------------------------------------------
# Ipc can overflow float64 for large PFAS; we exclude it.  Everything else in
# RDKit's standard descriptor list is kept, including the fragment counters
# that are useful for recognising head groups.
_RDKIT_DESCRIPTORS = [(name, fn) for name, fn in Descriptors.descList if name != "Ipc"]
RDKIT_DESCRIPTOR_NAMES = [name for name, _ in _RDKIT_DESCRIPTORS]

_FP_BITS = 512
_MFP_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=_FP_BITS)

_LFC = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
_UNCHARGER = rdMolStandardize.Uncharger()

# SMARTS used for the PFAS-specific head-group descriptors.
_SMARTS = {
    "pf_cooh": "[CX3](=O)[OX2H1,OX1-]",
    "pf_so3h": "[SX4](=O)(=O)[OX2H1,OX1-]",
    "pf_so2n": "[SX4](=O)(=O)[NX3]",
    "pf_phosph": "[PX4](=O)([OX2H1,OX1-])",
    "pf_ester": "[CX3](=O)[OX2][#6]",
    "pf_ether": "[#6]-[OX2]-[#6]",
    "pf_alcohol": "[CX4][OX2H1]",
    "pf_amine": "[NX3;!$(N-C=O);!$(N-S(=O)=O)]",
    "pf_quat": "[NX4+]",
    "pf_amide": "[CX3](=O)[NX3]",
    "pf_acrylate": "C=CC(=O)O",
    "pf_methacrylate": "C=C(C)C(=O)O",
    "pf_olefin": "[CX3]=[CX3]",
    "pf_nitrile": "[CX2]#[NX1]",
    "pf_nitro": "[$([NX3](=O)=O),$([NX3+](=O)[O-])]",
    "pf_sulfone": "[SX4](=O)(=O)([#6])[#6]",
}
_SMARTS_PATTERNS = {k: Chem.MolFromSmarts(v) for k, v in _SMARTS.items()}

# Feature names added on top of RDKit descriptors.
PFAS_FEATURE_NAMES = [
    "pf_pfas",
    "pf_nC",
    "pf_nF",
    "pf_nH",
    "pf_nN",
    "pf_nO",
    "pf_nS",
    "pf_nP",
    "pf_nCl",
    "pf_nBr",
    "pf_nI",
    "pf_nSi",
    "pf_F_to_C",
    "pf_H_to_C",
    "pf_F_frac_heavy",
    "pf_CF3",
    "pf_CF2",
    "pf_CF1",
    "pf_perfluoro_C",
    "pf_perfluoro_C_frac",
    "pf_longest_perfluoro_chain",
    "pf_longest_CF2_run",
    "pf_longest_C_chain",
    "pf_n_fluorotelomer_CH2",
    "pf_n_het_atoms",
    "pf_n_halogens_other",
    "pf_polar_atoms",
    "pf_cooh_n",
    "pf_so3h_n",
    "pf_so2n_n",
    "pf_phosph_n",
    "pf_ester_n",
    "pf_ether_n",
    "pf_alcohol_n",
    "pf_amine_n",
    "pf_quat_n",
    "pf_amide_n",
    "pf_acrylate_n",
    "pf_methacrylate_n",
    "pf_olefin_n",
    "pf_nitrile_n",
    "pf_nitro_n",
    "pf_sulfone_n",
    "pf_is_carboxylic_acid",
    "pf_is_sulfonic_acid",
    "pf_is_sulfonamide",
    "pf_is_phosphonic_acid",
    "pf_is_ester",
    "pf_is_alcohol",
    "pf_is_amine",
    "pf_is_quaternary_ammonium",
    "pf_is_acrylic",
    "pf_is_methacrylic",
    "pf_is_unsaturated",
    "pf_is_diacid",
    "pf_headgroup_type",
]

DESCRIPTOR_NAMES = RDKIT_DESCRIPTOR_NAMES + PFAS_FEATURE_NAMES


def _largest_fragment(smiles: str) -> Chem.Mol | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        mol = _LFC.choose(mol)
        mol = _UNCHARGER.uncharge(mol)
    except Exception:
        pass
    return mol


@lru_cache(maxsize=200_000)
def standardized_smiles(smiles: str) -> str | None:
    """Return a canonical, salt-stripped, charge-neutralized SMILES."""
    mol = _largest_fragment(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)


def mol_from_any(smiles: str) -> Chem.Mol | None:
    """Parse SMILES and return the standardized molecule."""
    std = standardized_smiles(smiles)
    if std is None:
        return None
    return Chem.MolFromSmiles(std)


def is_pfas_mol(mol: Chem.Mol) -> bool:
    """OECD-style PFAS flag: at least one fully fluorinated carbon.

    A carbon with no hydrogen and at least two fluorine neighbours is treated
    as a CF2/CF3 centre.  Other halogens on the same carbon disqualify it
    (e.g. CF2Cl is not a fully fluorinated methylene group).
    """
    for atom in mol.GetAtoms():
        if atom.GetSymbol() != "C" or atom.GetTotalNumHs() != 0:
            continue
        n_f = 0
        other_halogen = False
        for nb in atom.GetNeighbors():
            symbol = nb.GetSymbol()
            if symbol == "F":
                n_f += 1
            elif symbol in ("Cl", "Br", "I"):
                other_halogen = True
        if n_f >= 2 and not other_halogen:
            return True
    return False


def is_pfas(smiles: str) -> bool:
    mol = mol_from_any(smiles)
    return bool(mol is not None and is_pfas_mol(mol))


def _longest_path_lengths(adjacency: dict[int, list[int]]) -> int:
    """Graph diameter in nodes (BFS from every node).

    For the tree-like carbon skeletons common in PFAS this equals the longest
    chain.  For cyclic molecules it is the graph diameter, which is a fast,
    bounded and more useful descriptor than an exponential longest-simple-path
    search (that search is NP-hard and made featurization hang on large drugs).
    """
    nodes = set(adjacency)
    for neighbors in adjacency.values():
        nodes.update(neighbors)
    if not nodes:
        return 0
    best = 0
    for start in nodes:
        dist = {start: 1}
        q = deque([start])
        while q:
            node = q.popleft()
            for nxt in adjacency.get(node, []):
                if nxt not in dist:
                    dist[nxt] = dist[node] + 1
                    q.append(nxt)
        if dist:
            best = max(best, max(dist.values()))
    return best


def pfas_descriptors(mol: Chem.Mol) -> dict[str, float]:
    atoms = list(mol.GetAtoms())
    counts: dict[str, int] = {}
    for atom in atoms:
        counts[atom.GetSymbol()] = counts.get(atom.GetSymbol(), 0) + 1

    carbons = [a for a in atoms if a.GetSymbol() == "C"]
    n_f = counts.get("F", 0)
    n_c = len(carbons)
    n_h = sum(a.GetTotalNumHs() for a in atoms)
    n_heavy = mol.GetNumHeavyAtoms()
    halogens_other = sum(counts.get(x, 0) for x in ("Cl", "Br", "I"))
    het_atoms = sum(counts.get(x, 0) for x in ("N", "O", "S", "P"))
    polar_atoms = sum(counts.get(x, 0) for x in ("N", "O", "S", "P"))

    cf3 = cf2 = cf1 = 0
    perfluoro_atoms: set[int] = set()
    for a in carbons:
        nf = sum(1 for nb in a.GetNeighbors() if nb.GetSymbol() == "F")
        if nf >= 3:
            cf3 += 1
        elif nf == 2:
            cf2 += 1
        elif nf == 1:
            cf1 += 1
        if a.GetTotalNumHs() == 0 and nf >= 2:
            other_hal = any(nb.GetSymbol() in ("Cl", "Br", "I") for nb in a.GetNeighbors())
            if not other_hal:
                perfluoro_atoms.add(a.GetIdx())

    # Perfluorinated and CF2 chain lengths along C-C bonds.
    adj: dict[int, list[int]] = {}
    adj_cf2: dict[int, list[int]] = {}
    for a in carbons:
        idx = a.GetIdx()
        for nb in a.GetNeighbors():
            if nb.GetSymbol() == "C":
                j = nb.GetIdx()
                adj.setdefault(idx, []).append(j)
                if idx in perfluoro_atoms and j in perfluoro_atoms:
                    nf_i = sum(1 for x in a.GetNeighbors() if x.GetSymbol() == "F")
                    nf_j = sum(1 for x in nb.GetNeighbors() if x.GetSymbol() == "F")
                    if nf_i == 2 and nf_j == 2:
                        adj_cf2.setdefault(idx, []).append(j)

    longest_perfluoro_chain = _longest_path_lengths(
        {i: [j for j in v if j in perfluoro_atoms] for i, v in adj.items() if i in perfluoro_atoms}
    ) if perfluoro_atoms else 0
    # Only count C-C bonds, not through heteroatoms.  Isolated CF2 carbons
    # (not bonded to another CF2) still count as a run of length one.
    cf2_atoms = {
        a.GetIdx()
        for a in carbons
        if a.GetTotalNumHs() == 0
        and sum(1 for nb in a.GetNeighbors() if nb.GetSymbol() == "F") == 2
        and not any(nb.GetSymbol() in ("Cl", "Br", "I") for nb in a.GetNeighbors())
    }
    if cf2_atoms:
        cf2_adj = {
            i: [j for j in adj.get(i, []) if j in cf2_atoms]
            for i in cf2_atoms
        }
        longest_cf2 = _longest_path_lengths(cf2_adj)
    else:
        longest_cf2 = 0
    longest_c_chain = _longest_path_lengths(adj)

    # CH2 carbons directly attached to a perfluorinated carbon.
    n_ft_ch2 = 0
    for a in carbons:
        if a.GetSymbol() == "C" and a.GetTotalNumHs() == 2:
            if any(nb.GetIdx() in perfluoro_atoms for nb in a.GetNeighbors() if nb.GetSymbol() == "C"):
                n_ft_ch2 += 1

    matches = {}
    for name, patt in _SMARTS_PATTERNS.items():
        matches[name] = len(mol.GetSubstructMatches(patt)) if patt is not None else 0

    out: dict[str, float] = {
        "pf_pfas": float(is_pfas_mol(mol)),
        "pf_nC": n_c,
        "pf_nF": n_f,
        "pf_nH": n_h,
        "pf_nN": counts.get("N", 0),
        "pf_nO": counts.get("O", 0),
        "pf_nS": counts.get("S", 0),
        "pf_nP": counts.get("P", 0),
        "pf_nCl": counts.get("Cl", 0),
        "pf_nBr": counts.get("Br", 0),
        "pf_nI": counts.get("I", 0),
        "pf_nSi": counts.get("Si", 0),
        "pf_F_to_C": n_f / max(n_c, 1),
        "pf_H_to_C": n_h / max(n_c, 1),
        "pf_F_frac_heavy": n_f / max(n_heavy, 1),
        "pf_CF3": cf3,
        "pf_CF2": cf2,
        "pf_CF1": cf1,
        "pf_perfluoro_C": len(perfluoro_atoms),
        "pf_perfluoro_C_frac": len(perfluoro_atoms) / max(n_c, 1),
        "pf_longest_perfluoro_chain": longest_perfluoro_chain,
        "pf_longest_CF2_run": longest_cf2,
        "pf_longest_C_chain": longest_c_chain,
        "pf_n_fluorotelomer_CH2": n_ft_ch2,
        "pf_n_het_atoms": het_atoms,
        "pf_n_halogens_other": halogens_other,
        "pf_polar_atoms": polar_atoms,
        "pf_cooh_n": matches["pf_cooh"],
        "pf_so3h_n": matches["pf_so3h"],
        "pf_so2n_n": matches["pf_so2n"],
        "pf_phosph_n": matches["pf_phosph"],
        "pf_ester_n": matches["pf_ester"],
        "pf_ether_n": matches["pf_ether"],
        "pf_alcohol_n": matches["pf_alcohol"],
        "pf_amine_n": matches["pf_amine"],
        "pf_quat_n": matches["pf_quat"],
        "pf_amide_n": matches["pf_amide"],
        "pf_acrylate_n": matches["pf_acrylate"],
        "pf_methacrylate_n": matches["pf_methacrylate"],
        "pf_olefin_n": matches["pf_olefin"],
        "pf_nitrile_n": matches["pf_nitrile"],
        "pf_nitro_n": matches["pf_nitro"],
        "pf_sulfone_n": matches["pf_sulfone"],
        "pf_is_carboxylic_acid": float(matches["pf_cooh"] > 0),
        "pf_is_sulfonic_acid": float(matches["pf_so3h"] > 0),
        "pf_is_sulfonamide": float(matches["pf_so2n"] > 0),
        "pf_is_phosphonic_acid": float(matches["pf_phosph"] > 0),
        "pf_is_ester": float(matches["pf_ester"] > 0),
        "pf_is_alcohol": float(matches["pf_alcohol"] > 0),
        "pf_is_amine": float(matches["pf_amine"] > 0),
        "pf_is_quaternary_ammonium": float(matches["pf_quat"] > 0),
        "pf_is_acrylic": float(matches["pf_acrylate"] > 0),
        "pf_is_methacrylic": float(matches["pf_methacrylate"] > 0),
        "pf_is_unsaturated": float(matches["pf_olefin"] > 0),
        "pf_is_diacid": float(matches["pf_cooh"] >= 2),
    }
    # Coarse head-group type for diagnostics: 0 none, 1 acid, 2 sulfonic,
    # 3 sulfonamide, 4 phosphonic, 5 ester, 6 alcohol, 7 amine, 8 other polar.
    if matches["pf_cooh"] > 0:
        head = 1
    elif matches["pf_so3h"] > 0:
        head = 2
    elif matches["pf_so2n"] > 0:
        head = 3
    elif matches["pf_phosph"] > 0:
        head = 4
    elif matches["pf_ester"] > 0:
        head = 5
    elif matches["pf_alcohol"] > 0:
        head = 6
    elif matches["pf_amine"] > 0 or matches["pf_quat"] > 0:
        head = 7
    elif matches["pf_ether"] > 0 or matches["pf_amide"] > 0 or matches["pf_sulfone"] > 0:
        head = 8
    else:
        head = 0
    out["pf_headgroup_type"] = head
    return out


def _rdkit_descriptors(mol: Chem.Mol) -> dict[str, float]:
    out: dict[str, float] = {}
    for name, fn in _RDKIT_DESCRIPTORS:
        try:
            value = float(fn(mol))
        except Exception:
            value = np.nan
        if not np.isfinite(value):
            value = np.nan
        out[name] = value
    return out


def featurize_mol(mol: Chem.Mol, include_fp: bool = True) -> tuple[np.ndarray, np.ndarray | None]:
    """Return (descriptor_vector, fingerprint_vector) for a molecule."""
    desc = _rdkit_descriptors(mol)
    desc.update(pfas_descriptors(mol))
    vec = np.array([desc.get(n, np.nan) for n in DESCRIPTOR_NAMES], dtype=np.float32)
    fp_vec = None
    if include_fp:
        fp = _MFP_GEN.GetFingerprint(mol)
        fp_vec = np.zeros((_FP_BITS,), dtype=np.uint8)
        ConvertToNumpyArray(fp, fp_vec)
    return vec, fp_vec


def featurize_smiles(smiles: str, include_fp: bool = True):
    """Featurize a SMILES string.  Returns (desc, fp) or (None, None)."""
    mol = mol_from_any(smiles)
    if mol is None:
        return None, None
    return featurize_mol(mol, include_fp=include_fp)


def morgan_fp(mol: Chem.Mol) -> np.ndarray:
    fp = _MFP_GEN.GetFingerprint(mol)
    arr = np.zeros((_FP_BITS,), dtype=np.uint8)
    ConvertToNumpyArray(fp, arr)
    return arr


def pfas_class_label(mol: Chem.Mol) -> str:
    """Human-readable coarse PFAS class used in reports."""
    if not is_pfas_mol(mol):
        return "non-PFAS"
    for smarts, label in [
        ("[CX3](=O)[OX2H1,OX1-]", "PFAS carboxylic acid"),
        ("[SX4](=O)(=O)[OX2H1,OX1-]", "PFAS sulfonic acid"),
        ("[SX4](=O)(=O)[NX3]", "PFAS sulfonamide"),
        ("[PX4](=O)([OX2H1,OX1-])", "PFAS phosphonic acid"),
        ("[CX3](=O)[OX2][#6]", "PFAS ester"),
        ("[CX4][OX2H1]", "PFAS alcohol"),
        ("[NX4+]", "PFAS quaternary ammonium"),
        ("[NX3;!$(N-C=O);!$(N-S(=O)=O)]", "PFAS amine"),
    ]:
        patt = Chem.MolFromSmarts(smarts)
        if patt is not None and mol.HasSubstructMatch(patt):
            return label
    return "other PFAS"


def summarize_mol(mol: Chem.Mol) -> dict:
    acid_smarts = [
        "[CX3](=O)[OX2H1,OX1-]",
        "[SX4](=O)(=O)[OX2H1,OX1-]",
        "[PX4](=O)([OX2H1,OX1-])",
    ]
    base_smarts = ["[NX3;!$(N-C=O);!$(N-S(=O)=O);!$(N-c1ccccc1)]"]
    is_acid = any(
        (patt := Chem.MolFromSmarts(s)) is not None and mol.HasSubstructMatch(patt)
        for s in acid_smarts
    )
    is_base = any(
        (patt := Chem.MolFromSmarts(s)) is not None and mol.HasSubstructMatch(patt)
        for s in base_smarts
    )
    return {
        "smiles": Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False),
        "formula": rdMolDescriptors.CalcMolFormula(mol),
        "mw": float(Descriptors.MolWt(mol)),
        "is_pfas": bool(is_pfas_mol(mol)),
        "pfas_class": pfas_class_label(mol),
        "nC": sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "C"),
        "nF": sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "F"),
        "is_acidic": bool(is_acid),
        "is_basic": bool(is_base),
    }
