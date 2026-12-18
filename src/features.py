from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import StandardScaler

V2_FEATURE_COLS = [
    "inv_dist_shift",
    "weight_sigmoid",
    "mi_ann",
    "mi_wk",
    "mi_shk",
    "mi_diff_day",
    "t_days",
    "is_reefer",
    "is_flatbed",
    "q_dry_van",
    "q_reefer",
    "q_flatbed",
]
FEATURE_NAMES = V2_FEATURE_COLS


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def make_lane_key(df: pd.DataFrame) -> pd.Series:
    return df["pickup"].astype(str) + "__" + df["delivery"].astype(str)


class SpatialCityEncoder:
    def __init__(self, lane_shrink: float = 5.0):
        self.lane_shrink = float(lane_shrink)
        self.city_map: dict[str, float] = {}
        self.lane_map: dict[tuple[str, str], float] = {}

    def fit(self, df: pd.DataFrame, residuals: np.ndarray) -> "SpatialCityEncoder":
        r = np.asarray(residuals, dtype=float)
        p = pd.DataFrame({
            "c": df["pickup"].values,
            "lat": df["pickup_lat"].values,
            "lon": df["pickup_lon"].values,
            "r": r,
        })
        dl = pd.DataFrame({
            "c": df["delivery"].values,
            "lat": df["delivery_lat"].values,
            "lon": df["delivery_lon"].values,
            "r": r,
        })
        ct = pd.concat([p, dl], ignore_index=True).groupby("c").agg(
            lat=("lat", "first"),
            lon=("lon", "first"),
            r=("r", "median"),
        )
        ct["r"] = ct["r"] - ct["r"].mean()
        self.city_map = ct["r"].to_dict()

        city_eff = (
            df["pickup"].map(self.city_map).fillna(0.0).to_numpy(float)
            + df["delivery"].map(self.city_map).fillna(0.0).to_numpy(float)
        )
        rf = r - city_eff
        return self.fit_lanes(df, rf)

    def fit_lanes(self, df: pd.DataFrame, residuals: np.ndarray) -> "SpatialCityEncoder":
        rf = np.asarray(residuals, dtype=float)
        lt = (
            pd.DataFrame({"p": df["pickup"].values, "d": df["delivery"].values, "r": rf})
            .groupby(["p", "d"])["r"]
            .agg(["count", "median"])
        )
        shrunk = (lt["count"] / (lt["count"] + self.lane_shrink)) * lt["median"]
        self.lane_map = shrunk.to_dict()
        return self

    def transform_city(self, df: pd.DataFrame) -> np.ndarray:
        return (
            df["pickup"].map(self.city_map).fillna(0.0).to_numpy(float)
            + df["delivery"].map(self.city_map).fillna(0.0).to_numpy(float)
        )

    def transform_lane(self, df: pd.DataFrame) -> np.ndarray:
        return np.array(
            [self.lane_map.get((p, d), 0.0) for p, d in zip(df["pickup"], df["delivery"])],
            dtype=float,
        )


class RobustFreightModelV2:
    def __init__(self, lane_shrink: float = 5.0, huber_alpha: float = 1.0, epsilon: float = 1.35):
        self.lane_shrink = float(lane_shrink)
        self.huber_alpha = float(huber_alpha)
        self.epsilon = float(epsilon)
        self.c_: float = 300.0
        self.w_center_: float = 30000.0
        self.w_scale_: float = 4000.0
        self.ref_date_: pd.Timestamp | None = None
        self.mi_fb_: float = 0.0
        self.w_med_: float = 30000.0
        self.mi_harm_beta_: np.ndarray | None = None
        self.scaler_ = StandardScaler()
        self.regressor_ = HuberRegressor(max_iter=500, epsilon=self.epsilon, alpha=self.huber_alpha)
        self.spatial_ = SpatialCityEncoder(lane_shrink=self.lane_shrink)

    @staticmethod
    def _harm_X(dts, ref_date: pd.Timestamp) -> np.ndarray:
        delta = dts - ref_date
        t = (delta.days if isinstance(delta, pd.TimedeltaIndex) else delta.dt.days).to_numpy(float)
        return np.column_stack([
            np.ones(len(t)),
            np.sin(2.0 * np.pi * t / 365.0),
            np.cos(2.0 * np.pi * t / 365.0),
            np.sin(2.0 * np.pi * t / 182.5),
            np.cos(2.0 * np.pi * t / 182.5),
            np.sin(2.0 * np.pi * t / 7.0),
            np.cos(2.0 * np.pi * t / 7.0),
        ])

    def _build_X(self, df: pd.DataFrame, daily_mi: pd.Series) -> np.ndarray:
        dt = pd.to_datetime(df["date"])
        d = df["distance"].to_numpy(float)
        w = df["weight"].abs().fillna(self.w_med_).to_numpy(float)
        mi_day = dt.map(daily_mi).astype(float).fillna(self.mi_fb_).to_numpy(float)
        mi_cl = df["market_index"].astype(float).fillna(pd.Series(mi_day, index=df.index)).to_numpy(float)
        t = (dt - self.ref_date_).dt.days.to_numpy(float)
        day = dt.dt.day.to_numpy(float)
        dim = dt.dt.days_in_month.to_numpy(float)
        qr = np.where(dt.dt.month.isin([3, 6, 9, 12]), day / dim, 0.0)
        is_rf = (df["equipment"] == "Reefer").to_numpy(float)
        is_fb = (df["equipment"] == "Flatbed").to_numpy(float)

        Xh = self._harm_X(dt, self.ref_date_)
        mi_ann = Xh[:, :5] @ self.mi_harm_beta_[:5]
        mi_wk = Xh[:, 5:] @ self.mi_harm_beta_[5:]
        mi_shk = mi_day - (mi_ann + mi_wk)

        return np.column_stack([
            1.0 / (d + self.c_),
            1.0 / (1.0 + np.exp(-(w - self.w_center_) / self.w_scale_)),
            mi_ann,
            mi_wk,
            mi_shk,
            mi_cl - mi_day,
            t,
            is_rf,
            is_fb,
            qr * (1.0 - is_rf - is_fb),
            qr * is_rf,
            qr * is_fb,
        ])

    def fit(self, df: pd.DataFrame) -> "RobustFreightModelV2":
        dt_tr = pd.to_datetime(df["date"])
        tr_mi = df["market_index"].groupby(dt_tr).mean().sort_index()
        self.ref_date_ = dt_tr.min()
        self.mi_fb_ = float(df["market_index"].median())
        self.w_med_ = float(df["weight"].abs().median())

        d_tr = df["distance"].to_numpy(float)
        w_tr = df["weight"].abs().fillna(self.w_med_).to_numpy(float)
        y_tr_log = np.log(df["posted_rate"].to_numpy(float) / d_tr)
        mi_day_tr = dt_tr.map(tr_mi).astype(float).fillna(self.mi_fb_).to_numpy(float)
        mi_cl_tr = df["market_index"].astype(float).fillna(pd.Series(mi_day_tr, index=df.index)).to_numpy(float)
        t_tr = (dt_tr - self.ref_date_).dt.days.to_numpy(float)
        is_rf_tr = (df["equipment"] == "Reefer").to_numpy(float)
        is_fb_tr = (df["equipment"] == "Flatbed").to_numpy(float)

        Z0 = StandardScaler().fit_transform(np.column_stack([
            1.0 / (d_tr + 340.0),
            1.0 / (1.0 + np.exp(-(w_tr - 30000.0) / 4200.0)),
            mi_cl_tr,
            t_tr,
            is_rf_tr,
            is_fb_tr,
        ]))
        h0 = HuberRegressor(max_iter=300, epsilon=self.epsilon, alpha=self.huber_alpha).fit(Z0, y_tr_log)
        in_m = np.abs(y_tr_log - h0.predict(Z0)) < 0.12

        def loss_c(c_val: float) -> float:
            X = np.column_stack([
                np.ones(in_m.sum()),
                1.0 / (d_tr[in_m] + c_val),
                1.0 / (1.0 + np.exp(-(w_tr[in_m] - 30000.0) / 4200.0)),
                mi_cl_tr[in_m],
                t_tr[in_m],
                is_rf_tr[in_m],
                is_fb_tr[in_m],
            ])
            b = np.linalg.lstsq(X, y_tr_log[in_m], rcond=None)[0]
            return float(np.mean((y_tr_log[in_m] - X @ b) ** 2))

        self.c_ = float(minimize_scalar(loss_c, bounds=(50.0, 1500.0), method="bounded").x)

        def loss_w(p: np.ndarray) -> float:
            w0, ws = p[0] * 10000.0, p[1] * 10000.0
            X = np.column_stack([
                np.ones(in_m.sum()),
                1.0 / (d_tr[in_m] + self.c_),
                1.0 / (1.0 + np.exp(-(w_tr[in_m] - w0) / ws)),
                mi_cl_tr[in_m],
                t_tr[in_m],
                is_rf_tr[in_m],
                is_fb_tr[in_m],
            ])
            b = np.linalg.lstsq(X, y_tr_log[in_m], rcond=None)[0]
            return float(np.mean((y_tr_log[in_m] - X @ b) ** 2))

        res_w = minimize(loss_w, x0=[3.0, 0.4], bounds=[(1.5, 4.5), (0.1, 1.5)], method="L-BFGS-B")
        self.w_center_ = float(res_w.x[0] * 10000.0)
        self.w_scale_ = float(res_w.x[1] * 10000.0)

        self.mi_harm_beta_ = np.linalg.lstsq(
            self._harm_X(tr_mi.index, self.ref_date_),
            tr_mi.to_numpy(float),
            rcond=None,
        )[0]

        X_tr = self._build_X(df, tr_mi)
        Z_tr = self.scaler_.fit_transform(X_tr)

        ce = np.zeros(len(df))
        for _ in range(3):
            self.regressor_.fit(Z_tr, y_tr_log - ce)
            r = y_tr_log - self.regressor_.predict(Z_tr)
            self.spatial_.fit(df, r)
            ce = self.spatial_.transform_city(df)

        self.regressor_.fit(Z_tr, y_tr_log - ce)
        rf = y_tr_log - self.regressor_.predict(Z_tr) - ce
        self.spatial_.fit_lanes(df, rf)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        dt = pd.to_datetime(df["date"])
        daily_mi = df["market_index"].groupby(dt).mean().sort_index()
        X = self._build_X(df, daily_mi)
        Z = self.scaler_.transform(X)
        log_pred = (
            self.regressor_.predict(Z)
            + self.spatial_.transform_city(df)
            + self.spatial_.transform_lane(df)
        )
        return np.exp(log_pred) * df["distance"].to_numpy(float)

    def raw_coefficients(self) -> dict[str, float]:
        coefs = self.regressor_.coef_ / self.scaler_.scale_
        return dict(zip(V2_FEATURE_COLS, coefs))