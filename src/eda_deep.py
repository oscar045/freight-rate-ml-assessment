from pathlib import Path
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"


def main() -> None:
    train = pd.read_csv(DATA_DIR / "train_test.csv")
    val = pd.read_csv(DATA_DIR / "validation.csv")

    train["date_dt"] = pd.to_datetime(train["date"])
    train["month"] = train["date_dt"].dt.month
    train["dow"] = train["date_dt"].dt.dayofweek
    train["log_dist"] = np.log(train["distance"])
    train["rpm"] = train["posted_rate"] / train["distance"]
    train["ratio"] = train["rpm"] / train["quote_signal"]

    val["date_dt"] = pd.to_datetime(val["date"])
    val["month"] = val["date_dt"].dt.month
    val["dow"] = val["date_dt"].dt.dayofweek
    val["log_dist"] = np.log(val["distance"])

    print("=== 1. QUOTE_SIGNAL FORENSICS (TRAIN) ===")
    for m, g in train.groupby("month"):
        clean = g[(g["rpm"] > 1.5) & (g["rpm"] < 3.5)]
        corr_rq = clean["rpm"].corr(clean["quote_signal"])
        exact_pct = ((g["ratio"] >= 0.95) & (g["ratio"] <= 1.05)).mean() * 100
        sum_med = (clean["rpm"] + clean["quote_signal"]).median()
        sum_iqr = (clean["rpm"] + clean["quote_signal"]).quantile(0.75) - (clean["rpm"] + clean["quote_signal"]).quantile(0.25)
        diff_med = (clean["rpm"] - clean["quote_signal"]).median()
        diff_iqr = (clean["rpm"] - clean["quote_signal"]).quantile(0.75) - (clean["rpm"] - clean["quote_signal"]).quantile(0.25)
        print(
            f"M{m:02d} | corr(rpm,q)={corr_rq:+.4f} | exact[0.95-1.05]={exact_pct:5.1f}% | "
            f"diff_med={diff_med:+.3f} (iqr={diff_iqr:.3f}) | sum_med={sum_med:.3f} (iqr={sum_iqr:.3f})"
        )

    print("\n=== 2. CHECK QUOTE_SIGNAL WITHOUT TARGET (TRAIN vs VAL) ===")
    for label, df in [("TRAIN", train), ("VAL", val)]:
        for m, g in df.groupby("month"):
            c_dist = g["log_dist"].corr(g["quote_signal"])
            q_dv = g.loc[g["equipment"] == "Dry Van", "quote_signal"].mean()
            q_rf = g.loc[g["equipment"] == "Reefer", "quote_signal"].mean()
            q_std = g["quote_signal"].std()
            q_skew = g["quote_signal"].skew()
            print(
                f"{label:5s} M{m:02d} | corr(log_dist,q)={c_dist:+.4f} | "
                f"RF-DV={q_rf - q_dv:+.3f} | std={q_std:.3f} | skew={q_skew:+.3f}"
            )

    print("\n=== 3. TARGET OUTLIERS IN CLEAN QUOTE MONTHS (M1,2,3,6,9) ===")
    clean_m = train[train["month"].isin([1, 2, 3, 6, 9])]
    hi = clean_m[clean_m["ratio"] > 1.5]
    lo = clean_m[clean_m["ratio"] < 0.6]
    print(f"Total rows: {len(clean_m)}")
    print(f"ratio > 1.5: {len(hi)} ({len(hi) / len(clean_m) * 100:.2f}%) | min={hi['ratio'].min():.2f}, med={hi['ratio'].median():.2f}, max={hi['ratio'].max():.2f}")
    print(f"ratio < 0.6: {len(lo)} ({len(lo) / len(clean_m) * 100:.2f}%) | min={lo['ratio'].min():.2f}, med={lo['ratio'].median():.2f}, max={lo['ratio'].max():.2f}")

    print("\n=== 4. WEIGHT SIGN-FLIP & CORRUPTION RATES ===")
    pos_w = train.loc[train["weight"] > 0, "weight"]
    abs_neg_w = train.loc[train["weight"] < 0, "weight"].abs()
    print("Positive weight quantiles:", pos_w.quantile([0, 0.25, 0.5, 0.75, 1.0]).round(0).to_dict())
    print("Abs(neg) weight quantiles:", abs_neg_w.quantile([0, 0.25, 0.5, 0.75, 1.0]).round(0).to_dict())
    print(f"Missing weight   : train={train['weight'].isna().mean() * 100:.2f}% | val={val['weight'].isna().mean() * 100:.2f}%")
    print(f"Negative weight  : train={(train['weight'] < 0).mean() * 100:.2f}% | val={(val['weight'] < 0).mean() * 100:.2f}%")
    print(f"Missing mkt_idx  : train={train['market_index'].isna().mean() * 100:.2f}% | val={val['market_index'].isna().mean() * 100:.2f}%")

    print("\n=== 5. MARKET_INDEX BY DAY OF WEEK (0=Mon .. 6=Sun) ===")
    mi_tr = train.groupby("dow")["market_index"].mean().round(3)
    mi_va = val.groupby("dow")["market_index"].mean().round(3)
    print(pd.DataFrame({"train_mi": mi_tr, "val_mi": mi_va}))

    print("\n=== 6. COORDINATES CHECK (UNSEEN VAL CITIES) ===")
    unseen = sorted(set(val["pickup"]) - set(train["pickup"]))
    print(f"Unseen cities count: {len(unseen)}")
    print(
        val[val["pickup"].isin(unseen)]
        .groupby("pickup")[["pickup_lat", "pickup_lon"]]
        .first()
        .round(3)
    )


if __name__ == "__main__":
    main()