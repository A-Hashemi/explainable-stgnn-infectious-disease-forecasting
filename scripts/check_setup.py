#!/usr/bin/env python3
"""Check Python syntax, dependencies, and expected data files."""
from __future__ import annotations

import argparse
import compileall
import importlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_DATA = [
    "Table_1_static_deso_level_features_2020_.csv",
    "Table_2_dynamic_daily_deso_level_features_2020_.csv",
    "deso_nodes.csv",
    "edge_index.npy",
    "DeSO_2025_fixed.geojson",
]
IMPORTS = [
    "numpy", "pandas", "matplotlib", "seaborn", "sklearn", "joblib",
    "xgboost", "torch", "torch_geometric", "geopandas", "shapely",
]

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-imports", action="store_true")
    args = parser.parse_args()

    syntax_ok = compileall.compile_dir(ROOT / "offline", quiet=1)
    syntax_ok &= compileall.compile_dir(ROOT / "online", quiet=1)
    print(f"Python syntax: {'OK' if syntax_ok else 'FAILED'}")

    if not args.skip_imports:
        missing_packages = []
        for name in IMPORTS:
            try:
                importlib.import_module(name)
            except Exception as exc:
                missing_packages.append(f"{name}: {exc}")
        if missing_packages:
            print("Missing/unavailable packages:")
            for item in missing_packages:
                print(f"  - {item}")
        else:
            print("Python dependencies: OK")

    missing_data = [name for name in EXPECTED_DATA if not (ROOT / "data" / name).exists()]
    if missing_data:
        print("Data files not present (expected for a source-only checkout):")
        for name in missing_data:
            print(f"  - data/{name}")
    else:
        print("Data files: OK")

    return 0 if syntax_ok else 1

if __name__ == "__main__":
    raise SystemExit(main())
