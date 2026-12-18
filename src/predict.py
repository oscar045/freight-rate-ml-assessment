from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd

MODEL_PATH = Path("outputs/model_v2.pkl")
VAL_PATH = Path("data/validation.csv")
TEMPLATE_PATH = Path("data/validation_predictions_template.csv")
OUT_PATH = Path("outputs/validation_predictions.csv")


def main() -> None:
    with MODEL_PATH.open("rb") as f:
        model = pickle.load(f)

    val_df = pd.read_csv(VAL_PATH)
    preds = model.predict(val_df)

    if TEMPLATE_PATH.exists():
        out = pd.read_csv(TEMPLATE_PATH)
        pred_map = dict(zip(val_df["load_id"], preds))
        out["predicted_rate"] = out["load_id"].map(pred_map)
    else:
        out = pd.DataFrame({
            "load_id": val_df["load_id"],
            "predicted_rate": preds,
        })

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_PATH, index=False)
    print(f"Predicciones guardadas en {OUT_PATH} (rows={len(out)}, nulls={out['predicted_rate'].isna().sum()})")


if __name__ == "__main__":
    main()