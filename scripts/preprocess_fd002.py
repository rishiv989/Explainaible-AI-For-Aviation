from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.artifacts import save_metadata, save_prepared_dataset
from src.config import DEFAULT_PREPROCESSED_PATH
from src.data_loader import load_default_cmapss_dataset
from src.feature_engineering import prepare_datasets


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess NASA C-MAPSS FD002 data for AeroXAI.")
    parser.add_argument("--subset", default="FD002")
    args = parser.parse_args()

    bundle = load_default_cmapss_dataset(args.subset)
    prepared = prepare_datasets(bundle.train, bundle.test)

    save_prepared_dataset(prepared, DEFAULT_PREPROCESSED_PATH)
    metadata = {
        "subset": bundle.subset,
        "feature_columns": prepared.feature_columns,
        "prepared_metadata": prepared.metadata,
        "train_summary": bundle.train_summary,
        "test_summary": bundle.test_summary,
    }
    save_metadata(metadata)

    print(
        json.dumps(
            {
                "saved_preprocessed": str(DEFAULT_PREPROCESSED_PATH),
                "subset": bundle.subset,
                "train_shape": list(prepared.X_train.shape),
                "test_shape": list(prepared.X_test.shape),
                "feature_count": len(prepared.feature_columns),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
