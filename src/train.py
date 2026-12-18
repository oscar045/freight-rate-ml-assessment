from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd

from src.features import RobustFreightModelV2

DATA_PATH = Path("data/train_test.csv")
MODEL_PATH = Path("outputs/model_v2.pkl")
LANE_SHRINK = 5.0


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    model = RobustFreightModelV2(lane_shrink=LANE_SHRINK)
    model.fit(df)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MODEL_PATH.open("wb") as f:
        pickle.dump(model, f)

    print(f"Modelo guardado en {MODEL_PATH} (n_train={len(df)}, c={model.c_:.2f})")


if __name__ == "__main__":
    main()