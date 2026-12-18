from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score

from src.features import RobustFreightModelV2, V2_FEATURE_COLS

SPLIT_DATE = "2025-09-01"
MI_DECOMP = True
LANE_SHRINK = 5.0


def main() -> None:
    df = pd.read_csv("data/train_test.csv")
    tr_df = df[df["date"] < SPLIT_DATE].copy()
    ho_df = df[df["date"] >= SPLIT_DATE].copy()

    model = RobustFreightModelV2(lane_shrink=LANE_SHRINK)
    model.fit(tr_df)

    pred = model.predict(ho_df)
    y_true = ho_df["posted_rate"].to_numpy(float)

    mae = mean_absolute_error(y_true, pred)
    medae = median_absolute_error(y_true, pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, pred)))
    r2 = r2_score(y_true, pred)
    mape = float(np.mean(np.abs((y_true - pred) / y_true)) * 100.0)

    print(f"MI_DECOMP={MI_DECOMP} | LANE_SHRINK={LANE_SHRINK}")
    print(f"c={model.c_:.2f} | w_center={model.w_center_:.1f} | w_scale={model.w_scale_:.1f}")
    print(f"MAE=${mae:.2f} | MedAE=${medae:.2f} | RMSE=${rmse:.2f} | R2={r2:.4f} | MAPE={mape:.2f}%")
    print("Feature cols:", V2_FEATURE_COLS)
    for k, v in model.raw_coefficients().items():
        print(f"  {k}: {v:.7f}")


if __name__ == "__main__":
    main()