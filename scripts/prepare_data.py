# -*- coding: utf-8 -*-
"""Prepare all processed endpoint datasets from raw downloads."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pfas.datasets import prepare_all, build_cas_map, extract_aquatic, CAS_MAP  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true", help="download raw datasets if missing")
    ap.add_argument("--map-cas", action="store_true", help="look up missing CAS numbers on PubChem")
    ap.add_argument("--skip-opera", action="store_true")
    args = ap.parse_args()
    if args.download:
        from scripts.download_data import download_all  # type: ignore
        download_all()
    if args.skip_opera:
        if args.map_cas:
            build_cas_map()
        extract_aquatic()
    else:
        if args.map_cas:
            build_cas_map()
        prepare_all()


if __name__ == "__main__":
    main()
