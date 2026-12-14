# -*- coding: utf-8 -*-
import numpy as np

from pfas.chemistry import (
    DESCRIPTOR_NAMES,
    featurize_smiles,
    is_pfas,
    mol_from_any,
    pfas_descriptors,
    standardized_smiles,
)


def test_standardization_removes_salt_and_neutralizes_acid():
    assert standardized_smiles("[Na+].O=C([O-])C(F)(F)C(F)(F)C(F)(F)F") == "O=C(O)C(F)(F)C(F)(F)C(F)(F)F"
    assert standardized_smiles("O=C([O-])C(F)(F)F") == "O=C(O)C(F)(F)F"


def test_pfas_detection():
    assert is_pfas("O=C(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F")  # PFOA
    assert is_pfas("O=S(=O)(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F")  # PFOS
    assert is_pfas("O=C(O)C(F)(F)F")  # TFA
    assert is_pfas("O=C(O)C(F)(F)C(F)(F)C(F)(F)F")  # PFBA
    assert is_pfas("OCCC(F)(F)C(F)(F)F")
    assert not is_pfas("c1ccccc1")
    assert not is_pfas("CCO")
    assert is_pfas("O=C(O)C(F)(F)F") is True


def test_pfas_descriptors_chain_lengths():
    pfoa = mol_from_any("O=C(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F")
    d = pfas_descriptors(pfoa)
    assert d["pf_pfas"] == 1
    assert d["pf_nC"] == 8
    assert d["pf_perfluoro_C"] == 7
    assert d["pf_longest_perfluoro_chain"] == 7
    assert d["pf_CF3"] == 1
    assert d["pf_CF2"] == 6
    assert d["pf_cooh_n"] == 1


def test_featurization_shape_and_finite():
    desc, fp = featurize_smiles("O=C(O)C(F)(F)C(F)(F)C(F)(F)F")
    assert desc.shape == (len(DESCRIPTOR_NAMES),)
    assert fp.shape == (512,)
    assert np.isfinite(desc).all()
    assert fp.dtype == np.uint8
