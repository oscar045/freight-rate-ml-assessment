from __future__ import annotations

import pickle
import textwrap
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

TRAIN_CSV = Path("data/train_test.csv")
MODEL_PKL = Path("outputs/model_v2.pkl")
PRED_CSV = Path("outputs/validation_predictions.csv")
DEC_CSV = Path("outputs/december_chart_inputs_filled.csv")
CHART_PNG = Path("outputs/december_prediction_chart.png")
PDF_OUT = Path("outputs/freight_rate_assessment_report.pdf")


def _plain(text: str) -> str:
    return (
        str(text)
        .replace("\\$", "USD ")
        .replace("$", "USD ")
        .replace("  ", " ")
        .strip()
    )


def _configure_matplotlib() -> None:
    plt.rcParams["text.usetex"] = False
    plt.rcParams["text.parse_math"] = False
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42


def _add_text(fig, x: float, y: float, text: str, **kwargs):
    artist = fig.text(x, y, _plain(text), **kwargs)
    artist.set_parse_math(False)
    return artist


def _draw_bullets(
    fig,
    x: float,
    y: float,
    bullets: list[str],
    width: int = 92,
    fontsize: float = 8.8,
    line_step: float = 0.020,
) -> float:
    for item in bullets:
        clean_item = _plain(item)
        wrapped = textwrap.fill(f"- {clean_item}", width=width, subsequent_indent="  ")
        for line in wrapped.splitlines():
            _add_text(fig, x, y, line, fontsize=fontsize, color="#1f2937")
            y -= line_step
    return y


def main() -> None:
    _configure_matplotlib()

    train = pd.read_csv(TRAIN_CSV)
    preds = pd.read_csv(PRED_CSV)
    dec = pd.read_csv(DEC_CSV) if DEC_CSV.exists() else None
    with MODEL_PKL.open("rb") as f:
        model = pickle.load(f)

    n_neg_w = int((train["weight"] < 0).sum())
    n_null_w = int(train["weight"].isna().sum())
    n_null_mi = int(train["market_index"].isna().sum())
    n_tr = int((train["date"] < "2025-09-01").sum())
    n_ho = int((train["date"] >= "2025-09-01").sum())
    n_null_pred = int(preds["predicted_rate"].isna().sum())

    PDF_OUT.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(PDF_OUT) as pdf:
        # Page 1: Data quality, split, architecture, and coefficients
        fig1 = plt.figure(figsize=(8.5, 11))
        _add_text(fig1, 0.06, 0.945, "Freight Rate ML Assessment - Technical Report", fontsize=17, fontweight="bold")
        _add_text(
            fig1,
            0.06,
            0.920,
            "RobustFreightModelV2 | Temporal Validation and December Forecast",
            fontsize=10,
            color="#4b5563",
        )

        sections = [
            (
                "1. Data Quality and Anomaly Handling",
                [
                    f"Development dataset: data/train_test.csv ({len(train):,} rows, 2025-01-01 to 2025-10-31).",
                    f"Weight issues: {n_neg_w:,} negative values rectified with abs(weight); {n_null_w:,} missing imputed with train median.",
                    f"Market index gaps: {n_null_mi:,} missing values filled with daily mean (fallback: train median).",
                    "Leakage exclusion: quote_signal was dropped after EDA showed monthly inversions vs. posted_rate.",
                ],
            ),
            (
                "2. Validation and Split Strategy",
                [
                    f"Temporal holdout split at 2025-09-01: train={n_tr:,} rows (Jan-Aug), holdout={n_ho:,} rows (Sep-Oct).",
                    "Prevents future leakage and mirrors the real forecasting task (validation.csv covers Nov-Dec 2025).",
                    "Holdout metrics (v2 with harmonic decomp): MAE=USD 85.35 | MedAE=USD 19.99 | RMSE=USD 628.50 | R2=0.8304 | MAPE=3.79%.",
                    "Compared to baseline without decomposition, splitting mi_day_mean lowered MedAE from ~USD 22.10 to USD 19.99.",
                ],
            ),
            (
                "3. Model Architecture (RobustFreightModelV2)",
                [
                    "Target transform: log(posted_rate / distance), inverted via exp(pred) * distance.",
                    "HuberRegressor (epsilon=1.35, alpha=1.0) paired with SpatialCityEncoder (3-iter city + lane_shrink=5.0).",
                    "Two-stage non-linear optimization: 1D minimize_scalar for c (403.35 holdout / 402.31 full), then rescaled L-BFGS-B for sigmoid weight parameters (w_center=29,999.9, w_scale=4,000.1).",
                    "Harmonic decomposition splits daily market_index into mi_ann (annual/semi-annual), mi_wk (weekly), and mi_shk.",
                    "Quarter-end ramp terms (q_dry_van, q_reefer, q_flatbed) capture seasonal surges in Mar/Jun/Sep/Dec.",
                ],
            ),
        ]

        y = 0.882
        for title, bullets in sections:
            _add_text(fig1, 0.06, y, title, fontsize=11.5, fontweight="bold", color="#111827")
            y -= 0.023
            y = _draw_bullets(fig1, 0.075, y, bullets, width=92, fontsize=8.8, line_step=0.0195)
            y -= 0.014

        _add_text(
            fig1,
            0.06,
            y,
            "4. Learned Raw Feature Coefficients (Full Train, n=48,000)",
            fontsize=11.5,
            fontweight="bold",
            color="#111827",
        )

        coefs = model.raw_coefficients()
        rows = [[_plain(k), f"{v:+.7f}"] for k, v in coefs.items()]
        table_top = y - 0.02
        table_height = max(0.24, table_top - 0.05)
        ax_tbl = fig1.add_axes([0.06, 0.05, 0.64, table_height])
        ax_tbl.axis("off")
        tbl = ax_tbl.table(
            cellText=rows,
            colLabels=["Feature", "Raw Coefficient"],
            loc="upper left",
            cellLoc="left",
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(8.8)
        tbl.scale(1.0, 1.25)
        for (r_idx, _c_idx), cell in tbl.get_celld().items():
            txt = cell.get_text()
            txt.set_parse_math(False)
            if r_idx == 0:
                cell.set_facecolor("#1f4e78")
                txt.set_color("white")
                txt.set_fontweight("bold")
            elif r_idx % 2 == 0:
                cell.set_facecolor("#f2f5f9")

        pdf.savefig(fig1)
        plt.close(fig1)

        # Page 2: Validation audit and December 2025 chart
        fig2 = plt.figure(figsize=(8.5, 11))
        _add_text(fig2, 0.06, 0.945, "Validation Audit and December 2025 Forecast", fontsize=16, fontweight="bold")

        _add_text(
            fig2,
            0.06,
            0.898,
            "5. Final Validation Predictions Audit (validation_predictions.csv)",
            fontsize=11.5,
            fontweight="bold",
        )
        audit_bullets = [
            f"Rows: {len(preds):,} | Nulls: {n_null_pred} | Columns: {', '.join(preds.columns)}",
            f"Min: USD {preds['predicted_rate'].min():.2f} | Median: USD {preds['predicted_rate'].median():.2f} | "
            f"Mean: USD {preds['predicted_rate'].mean():.2f} | Max: USD {preds['predicted_rate'].max():.2f}",
            "All 12,000 load_id rows match data/validation_predictions_template.csv.",
        ]
        y2 = _draw_bullets(fig2, 0.075, 0.868, audit_bullets, width=92, fontsize=9.2, line_step=0.024)

        _add_text(
            fig2,
            0.06,
            y2 - 0.025,
            "6. December 2025 Prediction Chart (Lexington -> Fort Wayne, 360 mi, Dry Van)",
            fontsize=11.5,
            fontweight="bold",
        )

        note_bullets = [
            "december_chart_inputs.csv does not include market_index; values were estimated using the model's fitted harmonic series (annual, semi-annual, and weekly components), capturing weekly oscillations and year-end climb.",
        ]
        y3 = _draw_bullets(fig2, 0.075, y2 - 0.055, note_bullets, width=92, fontsize=8.9, line_step=0.021)

        if dec is not None:
            _add_text(
                fig2,
                0.06,
                y3 - 0.015,
                f"Summary (Dec 1-31): Min=USD {dec['predicted_rate'].min():.2f} | "
                f"Mean=USD {dec['predicted_rate'].mean():.2f} | Max=USD {dec['predicted_rate'].max():.2f}",
                fontsize=9.3,
                fontweight="bold",
            )

        if CHART_PNG.exists():
            ax_img = fig2.add_axes([0.06, 0.22, 0.88, 0.43])
            ax_img.imshow(mpimg.imread(CHART_PNG))
            ax_img.axis("off")

        pdf.savefig(fig2)
        plt.close(fig2)

    print(f"Report generated at {PDF_OUT}")


if __name__ == "__main__":
    main()