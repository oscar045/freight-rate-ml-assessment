from pathlib import Path
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"


def main() -> None:
    train = pd.read_csv(DATA_DIR / "train_test.csv")
    train["date_dt"] = pd.to_datetime(train["date"])
    train["month"] = train["date_dt"].dt.month
    train["day"] = train["date_dt"].dt.day
    train["dow"] = train["date_dt"].dt.dayofweek
    train["rpm"] = train["posted_rate"] / train["distance"]
    train["w_clean"] = train["weight"].abs()

    # Diagnostic inlier mask ONLY to reveal underlying signal
    # (quote_signal is NEVER used as a model feature)
    q = train["quote_signal"]
    m = train["month"]
    ok_pos = m.isin([1, 2, 3, 6, 9]) & (train["rpm"] / q >= 0.9) & (train["rpm"] / q <= 1.1)
    ok_neg = m.isin([4, 5, 7, 10]) & (train["rpm"] + q >= 4.0) & (train["rpm"] + q <= 4.3)
    ok_aug = (m == 8) & (train["rpm"] >= 1.4) & (train["rpm"] <= 3.6)
    inliers = train[ok_pos | ok_neg | ok_aug].copy()

    X = pd.DataFrame({
        "intercept": 1.0,
        "inv_dist": 1.0 / inliers["distance"],
        "log_dist": np.log(inliers["distance"]),
        "w_scaled": inliers["w_clean"].fillna(inliers["w_clean"].median()) / 10000.0,
        "mi_clean": inliers["market_index"].fillna(inliers["market_index"].median()),
        "is_reefer": (inliers["equipment"] == "Reefer").astype(float),
        "is_flatbed": (inliers["equipment"] == "Flatbed").astype(float),
    })
    y = np.log(inliers["rpm"]).to_numpy()
    beta, _, _, _ = np.linalg.lstsq(X.to_numpy(), y, rcond=None)
    inliers["resid"] = y - X.to_numpy() @ beta
    r2 = 1.0 - np.var(inliers["resid"]) / np.var(y)

    print("=== 1. BASE 6-FEATURE OLS ON log(rpm) (NO quote_signal) ===")
    print(f"Inliers used: {len(inliers):,} / {len(train):,} ({len(inliers)/len(train)*100:.2f}%)")
    print(f"R2 = {r2:.4f} | resid_std = {inliers['resid'].std():.4f}")
    for col, coef in zip(X.columns, beta):
        print(f"  {col:11s}: {coef:+.5f}")

    print("\n=== 2. MONTHLY RESIDUAL & END-OF-MONTH EFFECT ===")
    rows = []
    for mm, g in inliers.groupby("month"):
        early = g.loc[g["day"] <= 20, "resid"].mean()
        late = g.loc[g["day"] >= 25, "resid"].mean()
        rows.append({
            "month": mm,
            "days_1_20": early,
            "days_25_end": late,
            "diff_late_early": late - early,
        })
    print(pd.DataFrame(rows).set_index("month").round(4))

    print("\n=== 3. DAY-OF-WEEK RESIDUAL (0=Mon .. 6=Sun) ===")
    print(inliers.groupby("dow")["resid"].mean().round(4).to_dict())

    print("\n=== 4. CITY RESIDUAL SYMMETRY (PICKUP vs DELIVERY) ===")
    p_r = inliers.groupby("pickup")["resid"].mean()
    d_r = inliers.groupby("delivery")["resid"].mean()
    city_df = pd.DataFrame({
        "lat": inliers.groupby("pickup")["pickup_lat"].first(),
        "lon": inliers.groupby("pickup")["pickup_lon"].first(),
        "pickup_r": p_r,
        "delivery_r": d_r,
    })
    print("Corr(pickup_r, delivery_r):", round(city_df["pickup_r"].corr(city_df["delivery_r"]), 4))
    print("\nLowest 5 cities:")
    print(city_df.nsmallest(5, "pickup_r").round(4))
    print("\nHighest 5 cities:")
    print(city_df.nlargest(5, "pickup_r").round(4))

    print("\n=== 5. OUTLIER RATE BY MONTH (EXCLUDING INLIERS) ===")
    inlier_flag = ok_pos | ok_neg | ok_aug
    print((~inlier_flag).groupby(train["month"]).mean().mul(100).round(2).to_dict())


if __name__ == "__main__":
    main()