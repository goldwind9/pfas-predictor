# -*- coding: utf-8 -*-
import json
from pathlib import Path

import pandas as pd
import pytest

from pfas.modeling import MODELS
from pfas.predict import list_models, predict_dataframe


@pytest.mark.skipif("logKow" not in list_models(), reason="model files not trained")
def test_predict_single_smiles():
    df = pd.DataFrame([{"name": "PFOA", "smiles": "O=C(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"}])
    wide, long, invalid = predict_dataframe(df, endpoints=["logKow"])
    assert len(wide) == 1 and len(long) == 1 and invalid.empty
    assert bool(wide.loc[0, "is_pfas"]) is True
    assert 2 < wide.loc[0, "logKow"] < 8
    assert wide.loc[0, "logKow_lower90"] < wide.loc[0, "logKow"] < wide.loc[0, "logKow_upper90"]
    assert "logKow_AD" in wide.columns


@pytest.mark.skipif("logKow" not in list_models(), reason="model files not trained")
def test_predict_mixed_valid_invalid():
    df = pd.DataFrame([
        {"name": "PFBA", "smiles": "O=C(O)C(F)(F)C(F)(F)C(F)(F)F"},
        {"name": "bad", "smiles": "not-a-smiles"},
    ])
    wide, long, invalid = predict_dataframe(df, endpoints=["logKow"])
    assert len(wide) == 1
    assert len(invalid) == 1
    assert invalid.iloc[0]["reason"]


@pytest.mark.skipif("LD50_oral" not in list_models(), reason="model files not trained")
def test_wide_has_human_readable_values():
    df = pd.DataFrame([{"name": "PFOS", "smiles": "O=S(=O)(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"}])
    wide, long, _ = predict_dataframe(df, endpoints=["logKow", "logHL", "logBCF", "LD50_oral"])
    assert "BCF" in wide.columns
    assert "LD50_mgkg" in wide.columns
    assert "logKoa_derived" in wide.columns
