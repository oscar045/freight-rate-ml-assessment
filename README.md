# Freight Rate Prediction Assessment

End-to-end pipeline for predicting freight `posted_rate` using `RobustFreightModelV2` (two-stage `HuberRegressor` on `log(posted_rate / distance)` with spatial city/lane encoding, non-linear distance/weight optimization, quarter-end ramp terms, and harmonic `market_index` decomposition without `quote_signal` leakage).

## Setup

```bash
python -m pip install -r requirements.txt
```

**Tested environment:** Python 3.12 with `matplotlib==3.9.2`, `numpy==1.26.4`, `pandas==2.2.2`, `scikit-learn>=1.5.1`, and `scipy>=1.13`.