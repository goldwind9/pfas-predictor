# -*- coding: utf-8 -*-
"""Endpoint metadata shared by data preparation, training and prediction."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EndpointSpec:
    name: str
    task: str                     # "regression" or "classification"
    unit: str
    description: str
    source: str
    target_mean: bool = False     # whether higher target means higher concern (informational)
    positive_label: str | None = None
    feature_set: str = "desc"     # "desc" or "desc_fp"
    min_reliable_train: int = 100


# The source datasets are the OPERA 2.9 QSAR-ready data distributed by
# NIEHS/EPA (github.com/NIEHS/OPERA) and the AquaSSD PFAS ecotoxicity
# compilation (Zenodo record 23266504).
ENDPOINTS: dict[str, EndpointSpec] = {
    # --- physicochemical -------------------------------------------------
    "logKow": EndpointSpec(
        "logKow", "regression", "log10 (dimensionless)",
        "Octanol-water partition coefficient Kow (neutral species)", "OPERA LogP_QR",
        feature_set="desc_fp", min_reliable_train=500,
    ),
    "logWS": EndpointSpec(
        "logWS", "regression", "log10 (mol/L)",
        "Molar water solubility at 20-25 C", "OPERA WS_QR",
        feature_set="desc_fp", min_reliable_train=500,
    ),
    "logVP": EndpointSpec(
        "logVP", "regression", "log10 (mmHg)",
        "Vapour pressure at 20-25 C", "OPERA VP_QR",
        feature_set="desc_fp", min_reliable_train=500,
    ),
    "logHL": EndpointSpec(
        "logHL", "regression", "log10 (atm m3/mol)",
        "Henry's law constant (air-water partition)", "OPERA HL_QR",
        feature_set="desc", min_reliable_train=150,
    ),
    "pKa_acid": EndpointSpec(
        "pKa_acid", "regression", "pKa units",
        "Acidic dissociation constant pKa", "OPERA pKa_QR (pKa_a)",
        feature_set="desc_fp", min_reliable_train=500,
    ),
    "pKa_base": EndpointSpec(
        "pKa_base", "regression", "pKa units",
        "Basicity constant pKa (conjugate acid)", "OPERA pKa_QR (pKa_b)",
        feature_set="desc_fp", min_reliable_train=500,
    ),
    "MP": EndpointSpec(
        "MP", "regression", "deg C",
        "Melting point", "OPERA MP_QR",
        feature_set="desc_fp", min_reliable_train=500,
    ),
    "BP": EndpointSpec(
        "BP", "regression", "deg C",
        "Boiling point", "OPERA BP_QR",
        feature_set="desc_fp", min_reliable_train=500,
    ),
    "logKoc": EndpointSpec(
        "logKoc", "regression", "log10 (L/kg OC)",
        "Soil/sediment organic-carbon partition coefficient", "OPERA KOC_QR",
        feature_set="desc", min_reliable_train=150,
    ),
    "logKoa": EndpointSpec(
        "logKoa", "regression", "log10 (dimensionless)",
        "Octanol-air partition coefficient", "OPERA KOA_QR",
        feature_set="desc", min_reliable_train=100,
    ),
    # --- environmental fate ---------------------------------------------
    "logBCF": EndpointSpec(
        "logBCF", "regression", "log10 (L/kg)",
        "Fish bioconcentration factor (whole body)", "OPERA BCF_QR",
        feature_set="desc", min_reliable_train=150,
    ),
    "logOH": EndpointSpec(
        "logOH", "regression", "log10 (cm3 molecule-1 s-1)",
        "Gas-phase OH radical reaction rate constant at 298 K", "OPERA AOH_QR",
        feature_set="desc", min_reliable_train=150,
    ),
    "logHalfLife": EndpointSpec(
        "logHalfLife", "regression", "log10 (days)",
        "Aerobic biodegradable half-life", "OPERA Biodeg_QR",
        feature_set="desc", min_reliable_train=100,
    ),
    "readyBiodeg": EndpointSpec(
        "readyBiodeg", "classification", "probability",
        "Ready biodegradability (binary)", "OPERA RBiodeg_QR",
        positive_label="ready", feature_set="desc", min_reliable_train=300,
    ),
    # --- toxicity --------------------------------------------------------
    "LD50_oral": EndpointSpec(
        "LD50_oral", "regression", "log10 (mg/kg)",
        "Rat oral acute lethal dose 50 (LD50)", "OPERA CATMoS",
        target_mean=False, feature_set="desc_fp", min_reliable_train=1000,
    ),
    "GHS_acute": EndpointSpec(
        "GHS_acute", "classification", "probability",
        "Acute oral toxicity GHS category 1-5 derived from rat LD50",
        "OPERA CATMoS (derived)", feature_set="desc_fp", min_reliable_train=1000,
    ),
    "ER_binding": EndpointSpec(
        "ER_binding", "classification", "probability",
        "Estrogen receptor (ER) binding activity", "OPERA CERAPP",
        positive_label="active", feature_set="desc_fp", min_reliable_train=500,
    ),
    "ER_agonist": EndpointSpec(
        "ER_agonist", "classification", "probability",
        "Estrogen receptor (ER) agonism", "OPERA CERAPP",
        positive_label="active", feature_set="desc_fp", min_reliable_train=500,
    ),
    "ER_antagonist": EndpointSpec(
        "ER_antagonist", "classification", "probability",
        "Estrogen receptor (ER) antagonism", "OPERA CERAPP",
        positive_label="active", feature_set="desc_fp", min_reliable_train=500,
    ),
    "AR_binding": EndpointSpec(
        "AR_binding", "classification", "probability",
        "Androgen receptor (AR) binding activity", "OPERA CoMPARA",
        positive_label="active", feature_set="desc_fp", min_reliable_train=300,
    ),
    "AR_agonist": EndpointSpec(
        "AR_agonist", "classification", "probability",
        "Androgen receptor (AR) agonism", "OPERA CoMPARA",
        positive_label="active", feature_set="desc_fp", min_reliable_train=300,
    ),
    "AR_antagonist": EndpointSpec(
        "AR_antagonist", "classification", "probability",
        "Androgen receptor (AR) antagonism", "OPERA CoMPARA",
        positive_label="active", feature_set="desc_fp", min_reliable_train=300,
    ),
    "LC50_fish": EndpointSpec(
        "LC50_fish", "regression", "log10 (mg/L)",
        "Freshwater/saltwater fish acute LC50 (96 h typical)", "AquaSSD PFAS",
        feature_set="desc", min_reliable_train=50,
    ),
    "EC50_daphnia": EndpointSpec(
        "EC50_daphnia", "regression", "log10 (mg/L)",
        "Aquatic invertebrate (Daphnia-type) acute EC50/LC50", "AquaSSD PFAS",
        feature_set="desc", min_reliable_train=50,
    ),
}

ENDPOINT_NAMES = list(ENDPOINTS)
