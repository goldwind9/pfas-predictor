# -*- coding: utf-8 -*-
"""Download the public datasets used by the PFAS predictor."""
from __future__ import annotations

import os
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

URLS = {
    "opera_data.zip": "https://raw.githubusercontent.com/NIEHS/OPERA/master/OPERA_Data.zip",
    "aquassd_freshwater_pfas.csv": "https://zenodo.org/api/records/23266504/files/Freshwater_PFAS_EF_template.csv/content",
    "aquassd_saltwater_pfas.csv": "https://zenodo.org/api/records/23266504/files/Saltwater_PFAS_EF_template.csv/content",
}


def download(url: str, path: Path) -> None:
    if path.exists() and path.stat().st_size > 0:
        print("exists", path.name, path.stat().st_size)
        return
    print("downloading", url)
    req = urllib.request.Request(url, headers={"User-Agent": "pfas-predictor/0.1"})
    with urllib.request.urlopen(req, timeout=600) as r, open(path, "wb") as f:
        while True:
            block = r.read(1 << 20)
            if not block:
                break
            f.write(block)
    print("  saved", path.name, path.stat().st_size)


def download_all() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in URLS.items():
        download(url, RAW / name)


if __name__ == "__main__":
    download_all()
