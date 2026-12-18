from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"


def main() -> None:
    train = pd.read_csv(DATA_DIR / "train_test.csv")
    val = pd.read_csv(DATA_DIR / "validation.csv")
    tpl = pd.read_csv(DATA_DIR / "validation_predictions_template.csv")
    dec = pd.read_csv(DATA_DIR / "december_chart_inputs.csv")

    for name, df in [
        ("train_test", train),
        ("validation", val),
        ("template", tpl),
        ("december", dec),
    ]:
        print(f"\n=== {name} | shape={df.shape} ===")
        print("Columns:", list(df.columns))
        if "date" in df.columns:
            print(f"Date range: {df['date'].min()} -> {df['date'].max()}")
        missing = df.isna().sum()
        missing = missing[missing > 0]
        print("Missing:", missing.to_dict() if len(missing) else "None")

    print("\n=== DATA QUALITY CHECKS ===")
    print("Duplicate load_id (train):", train["load_id"].duplicated().sum())
    print("Duplicate load_id (val):", val["load_id"].duplicated().sum())
    feat_cols = [c for c in train.columns if c != "load_id"]
    print("Duplicate rows excl. load_id (train):", train.duplicated(subset=feat_cols).sum())
    print("Negative weight (train):", int((train["weight"] < 0).sum()), "| (val):", int((val["weight"] < 0).sum()))
    print("Zero weight (train):", int((train["weight"] == 0).sum()), "| (val):", int((val["weight"] == 0).sum()))
    print("Non-positive distance (train):", int((train["distance"] <= 0).sum()), "| (val):", int((val["distance"] <= 0).sum()))
    print("Non-positive posted_rate (train):", int((train["posted_rate"] <= 0).sum()))

    print("\n=== NUMERIC SUMMARY (TRAIN) ===")
    print(train[["distance", "weight", "market_index", "quote_signal", "posted_rate"]].describe().T[["min", "25%", "50%", "75%", "max"]].round(3))

    print("\n=== EQUIPMENT & GEOGRAPHY ===")
    print("Equipment (train):", train["equipment"].value_counts(dropna=False).to_dict())
    print("Equipment (val):", val["equipment"].value_counts(dropna=False).to_dict())
    unseen_pickup = sorted(set(val["pickup"]) - set(train["pickup"]))
    unseen_delivery = sorted(set(val["delivery"]) - set(train["delivery"]))
    print(f"Unseen pickup cities in val ({len(unseen_pickup)}): {unseen_pickup}")
    print(f"Unseen delivery cities in val ({len(unseen_delivery)}): {unseen_delivery}")

    train_lanes = set(zip(train["pickup"], train["delivery"]))
    val_unseen_lanes = sum((p, d) not in train_lanes for p, d in zip(val["pickup"], val["delivery"]))
    print(f"Val rows with unseen lanes: {val_unseen_lanes} / {len(val)} ({val_unseen_lanes / len(val) * 100:.1f}%)")
    lex_fw = int(((train["pickup"] == "Lexington") & (train["delivery"] == "Fort Wayne")).sum())
    print("Lexington -> Fort Wayne rows in train:", lex_fw)

    print("\n=== RATE PER MILE & QUOTE SIGNAL CHECK ===")
    train["rpm"] = train["posted_rate"] / train["distance"]
    train["rpm_vs_quote"] = train["rpm"] / train["quote_signal"]
    print("RPM quantiles:", train["rpm"].quantile([0, 0.005, 0.01, 0.5, 0.99, 0.995, 1.0]).round(3).to_dict())
    print("RPM / quote_signal quantiles:", train["rpm_vs_quote"].quantile([0, 0.005, 0.01, 0.25, 0.5, 0.75, 0.99, 0.995, 1.0]).round(3).to_dict())

    print("\nTop 5 highest RPM/quote_signal rows:")
    print(train.nlargest(5, "rpm_vs_quote")[["load_id", "date", "distance", "equipment", "weight", "quote_signal", "posted_rate", "rpm_vs_quote"]].round(3).to_string(index=False))

    print("\nTop 5 lowest RPM/quote_signal rows:")
    print(train.nsmallest(5, "rpm_vs_quote")[["load_id", "date", "distance", "equipment", "weight", "quote_signal", "posted_rate", "rpm_vs_quote"]].round(3).to_string(index=False))

    print("\n=== MONTHLY TREND (TRAIN) ===")
    train["month"] = pd.to_datetime(train["date"]).dt.to_period("M")
    print(train.groupby("month")[["market_index", "quote_signal", "rpm", "posted_rate"]].mean().round(3))

    print("\n=== MONTHLY TREND (VAL) ===")
    val_m = val.copy()
    val_m["month"] = pd.to_datetime(val_m["date"]).dt.to_period("M")
    print(val_m.groupby("month")[["market_index", "quote_signal"]].mean().round(3))


if __name__ == "__main__":
    main()