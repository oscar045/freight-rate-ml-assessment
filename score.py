from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODEL_PATH = Path("outputs/model_v2.pkl")
TRAIN_PATH = Path("data/train_test.csv")
CHART_INPUT_PATH = Path("data/december_chart_inputs.csv")
CHART_CSV_OUT = Path("outputs/december_chart_inputs_filled.csv")
CHART_PNG_OUT = Path("outputs/december_prediction_chart.png")


def _fill_market_index(df: pd.DataFrame, model) -> pd.DataFrame:
    out = df.copy()
    if "market_index" in out.columns and out["market_index"].notna().all():
        return out

    dt = pd.to_datetime(out["date"])
    if getattr(model, "mi_harm_beta_", None) is not None and getattr(model, "ref_date_", None) is not None:
        Xh = model._harm_X(dt, model.ref_date_)
        mi_est = Xh @ model.mi_harm_beta_
    else:
        tr = pd.read_csv(TRAIN_PATH)
        tr_dt = pd.to_datetime(tr["date"])
        ref_date = tr_dt.min()
        tr_mi = tr["market_index"].groupby(tr_dt).mean().sort_index()
        delta_tr = (tr_mi.index - ref_date).days.to_numpy(float)
        X_tr = np.column_stack([
            np.ones(len(delta_tr)),
            np.sin(2.0 * np.pi * delta_tr / 365.0), np.cos(2.0 * np.pi * delta_tr / 365.0),
            np.sin(2.0 * np.pi * delta_tr / 182.5), np.cos(2.0 * np.pi * delta_tr / 182.5),
            np.sin(2.0 * np.pi * delta_tr / 7.0), np.cos(2.0 * np.pi * delta_tr / 7.0),
        ])
        beta = np.linalg.lstsq(X_tr, tr_mi.to_numpy(float), rcond=None)[0]
        delta_out = (dt - ref_date).dt.days.to_numpy(float)
        X_out = np.column_stack([
            np.ones(len(delta_out)),
            np.sin(2.0 * np.pi * delta_out / 365.0), np.cos(2.0 * np.pi * delta_out / 365.0),
            np.sin(2.0 * np.pi * delta_out / 182.5), np.cos(2.0 * np.pi * delta_out / 182.5),
            np.sin(2.0 * np.pi * delta_out / 7.0), np.cos(2.0 * np.pi * delta_out / 7.0),
        ])
        mi_est = X_out @ beta

    if "market_index" in out.columns:
        out["market_index"] = out["market_index"].fillna(pd.Series(mi_est, index=out.index))
    else:
        out["market_index"] = mi_est
    return out


def main() -> None:
    with MODEL_PATH.open("rb") as f:
        model = pickle.load(f)

    raw_df = pd.read_csv(CHART_INPUT_PATH)
    pred_df = _fill_market_index(raw_df, model)
    preds = model.predict(pred_df)

    out_df = raw_df.copy()
    out_df["predicted_rate"] = preds

    CHART_CSV_OUT.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(CHART_CSV_OUT, index=False)

    dt = pd.to_datetime(out_df["date"])
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(dt, out_df["predicted_rate"], marker="o", linewidth=2, label="Predicted Rate (USD)")
    ax.set_title("December 2025 Predicted Freight Rate (Lexington -> Fort Wayne, 360 mi, Dry Van)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Predicted Rate (USD)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(CHART_PNG_OUT, dpi=150)
    plt.close(fig)

    print(f"CSV: {CHART_CSV_OUT} | PNG: {CHART_PNG_OUT}")
    print(f"Min=${out_df['predicted_rate'].min():.2f} | Mean=${out_df['predicted_rate'].mean():.2f} | Max=${out_df['predicted_rate'].max():.2f}")


if __name__ == "__main__":
    main()