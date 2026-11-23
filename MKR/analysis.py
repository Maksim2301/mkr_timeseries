from itertools import combinations
import warnings
import numpy as np
import pandas as pd
from scipy import signal, stats
from scipy.spatial.distance import cosine, euclidean
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, adfuller, coint, kpss, pacf
from config import ALPHA, FUEL_CODES
try:
    import pymannkendall as mk
except ImportError:
    mk = None

try:
    import ruptures as rpt
except ImportError:
    rpt = None

def _interpret_stationarity(adf_p: float, kpss_p: float) -> str:
    adf_rej = adf_p < ALPHA
    kpss_rej = kpss_p < ALPHA
    if adf_rej and not kpss_rej:
        return "Стаціонарний"
    if not adf_rej and kpss_rej:
        return "Нестаціонарний (одиничний корінь)"
    if adf_rej and kpss_rej:
        return "Тренд-стаціонарний / структурна нестабільність"
    return "Невизначено"


def run_stationarity_tests(series: pd.Series) -> dict:
    s = series.dropna()
    if len(s) < 20 or float(s.std()) < 1e-12:
        return {"adf_stat": 0.0, "adf_p": 1.0, "kpss_c_stat": 0.0, "kpss_c_p": 1.0, "verdict": "Недостатньо даних"}

    adf_stat, adf_p, used_lag, n_obs, *_ = adfuller(s, autolag="AIC")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kpss_c_stat, kpss_c_p, *_ = kpss(s, regression="c", nlags="auto")
        kpss_ct_stat, kpss_ct_p, *_ = kpss(s, regression="ct", nlags="auto")

    return {
        "adf_stat": round(float(adf_stat), 4),
        "adf_p": float(adf_p),
        "adf_lags": int(used_lag),
        "n_obs": int(n_obs),
        "kpss_c_stat": round(float(kpss_c_stat), 4),
        "kpss_c_p": float(kpss_c_p),
        "kpss_ct_stat": round(float(kpss_ct_stat), 4),
        "kpss_ct_p": float(kpss_ct_p),
        "verdict": _interpret_stationarity(float(adf_p), float(kpss_c_p)),
    }


def run_normality_tests(series: pd.Series) -> dict:
    arr = series.dropna().to_numpy(dtype=float)
    shapiro_stat, shapiro_p = stats.shapiro(arr) if len(arr) <= 5000 else (np.nan, np.nan)
    dag_stat, dag_p = stats.normaltest(arr)
    jb_stat, jb_p = stats.jarque_bera(arr)

    return {
        "shapiro_stat": None if np.isnan(shapiro_stat) else round(float(shapiro_stat), 4),
        "shapiro_p": None if np.isnan(shapiro_p) else float(shapiro_p),
        "dagostino_stat": round(float(dag_stat), 4),
        "dagostino_p": float(dag_p),
        "jarque_bera_stat": round(float(jb_stat), 4),
        "jarque_bera_p": float(jb_p),
        "is_normal": bool(jb_p >= ALPHA and (np.isnan(shapiro_p) or shapiro_p >= ALPHA)),
    }


def analyze_statistics(raw_df: pd.DataFrame, daily_df: pd.DataFrame) -> dict:
    results: dict[str, dict] = {}
    for col in FUEL_CODES:
        s = daily_df[col].dropna()
        arr = s.to_numpy(dtype=float)

        q1, med, q3 = np.percentile(arr, [25, 50, 75])
        mad = float(np.median(np.abs(arr - med)))
        mean_val = float(np.mean(arr))
        std_val = float(np.std(arr, ddof=1))

        diff_raw = raw_df[col].diff().dropna()
        log_ret_raw = np.log(raw_df[col] / raw_df[col].shift(1)).dropna() * 100.0

        results[col] = {
            "descriptives": {
                "n": int(len(arr)),
                "mean": round(mean_val, 3),
                "median": round(float(med), 3),
                "trimmed_mean_5": round(float(stats.trim_mean(arr, 0.05)), 3),
                "std": round(std_val, 3),
                "variance": round(float(np.var(arr, ddof=1)), 3),
                "iqr": round(float(q3 - q1), 3),
                "mad": round(mad, 3),
                "cv_pct": round((std_val / mean_val) * 100.0, 2),
                "skewness": round(float(stats.skew(arr, bias=False)), 3),
                "excess_kurtosis": round(float(stats.kurtosis(arr, fisher=True, bias=False)), 3),
                "min": round(float(s.min()), 2),
                "min_date": s.idxmin().strftime("%Y-%m-%d"),
                "max": round(float(s.max()), 2),
                "max_date": s.idxmax().strftime("%Y-%m-%d"),
                "start_val": round(float(s.iloc[0]), 2),
                "end_val": round(float(s.iloc[-1]), 2),
                "total_change_abs": round(float(s.iloc[-1] - s.iloc[0]), 2),
                "total_change_pct": round(float((s.iloc[-1] / s.iloc[0] - 1.0) * 100.0), 2),
                "daily_return_std_pct": round(float(log_ret_raw.std(ddof=1)), 3),
            },
            "normality_levels": run_normality_tests(s),
            "normality_returns": run_normality_tests(log_ret_raw),
            "stationarity_levels": run_stationarity_tests(s),
            "stationarity_diff": run_stationarity_tests(diff_raw),
            "stationarity_log_returns": run_stationarity_tests(log_ret_raw),
            "rolling_std_30": s.rolling(30).std(),
        }
    return results


# --- 2. ДОСЛІДЖЕННЯ ТРЕНДУ ТА СТРУКТУРНИХ ЗСУВІВ ---

def mann_kendall_and_sen(series: pd.Series) -> dict:
    s = series.dropna()
    y = s.to_numpy(dtype=float)
    n = len(y)

    if mk is not None:
        res = mk.hamed_rao_modification_test(y)
        trend_map = {"increasing": "Зростаючий", "decreasing": "Спадний", "no trend": "Тренд відсутній"}
        return {
            "method": "Hamed–Rao Modified Mann–Kendall",
            "trend": trend_map.get(res.trend, res.trend),
            "p_value": float(res.p),
            "tau": round(float(res.Tau), 4),
            "sens_slope": round(float(res.slope), 5),
            "is_significant": bool(res.p < ALPHA),
        }

    x = np.arange(n, dtype=float)
    tau, p_val = stats.kendalltau(x, y)
    i_idx, j_idx = np.triu_indices(n, k=1)
    sen_slope = float(np.median((y[j_idx] - y[i_idx]) / (j_idx - i_idx)))
    trend_label = ("Зростаючий" if sen_slope > 0 else "Спадний") if p_val < ALPHA else "Тренд відсутній"

    return {
        "method": "Mann–Kendall + Sen's Slope (SciPy)",
        "trend": trend_label,
        "p_value": float(p_val),
        "tau": round(float(tau), 4),
        "sens_slope": round(sen_slope, 5),
        "is_significant": bool(p_val < ALPHA),
    }


def _fallback_binseg(z: np.ndarray, min_size: int = 35, pen: float = 16.0) -> list[int]:
    n = len(z)
    csum = np.concatenate(([0.0], np.cumsum(z)))
    csum2 = np.concatenate(([0.0], np.cumsum(z * z)))

    def seg_sse(a: int, b: int) -> float:
        m = b - a
        s1 = csum[b] - csum[a]
        return float((csum2[b] - csum2[a]) - (s1 * s1) / m)

    bkps: list[int] = []

    def split(a: int, b: int, depth: int = 0) -> None:
        if (b - a) < 2 * min_size or depth >= 5:
            return
        total_err = seg_sse(a, b)
        best_gain, best_k = -1.0, -1
        for k in range(a + min_size, b - min_size + 1):
            gain = total_err - (seg_sse(a, k) + seg_sse(k, b))
            if gain > best_gain:
                best_gain, best_k = gain, k
        if best_gain > pen and best_k != -1:
            bkps.append(best_k)
            split(a, best_k, depth + 1)
            split(best_k, b, depth + 1)

    split(0, n)
    return sorted(bkps)


def detect_changepoints(series: pd.Series, min_size: int = 35, pen: float = 16.0) -> list[dict]:
    y = series.to_numpy(dtype=float)
    z = (y - np.mean(y)) / (np.std(y) + 1e-12)

    if rpt is not None:
        raw_bkps = rpt.Pelt(model="l2", min_size=min_size, jump=1).fit(z.reshape(-1, 1)).predict(pen=pen)
        bkps = [idx for idx in raw_bkps if 0 < idx < len(series)]
    else:
        bkps = _fallback_binseg(z, min_size=min_size, pen=pen)

    boundaries = [0] + bkps + [len(series)]
    changepoints = []
    for i, idx in enumerate(bkps):
        prev_start, cur_end = boundaries[i], boundaries[i + 2]
        mean_before = float(np.mean(y[prev_start:idx]))
        mean_after = float(np.mean(y[idx:cur_end]))
        changepoints.append(
            {
                "index": int(idx),
                "date": series.index[idx].strftime("%Y-%m-%d"),
                "price_at_break": round(float(y[idx]), 2),
                "mean_before": round(mean_before, 2),
                "mean_after": round(mean_after, 2),
                "shift_abs": round(mean_after - mean_before, 2),
            }
        )
    return changepoints


def analyze_trends(daily_df: pd.DataFrame, weekly_df: pd.DataFrame) -> dict:
    results: dict[str, dict] = {}
    for col in FUEL_CODES:
        s_day = daily_df[col].dropna()
        s_week = weekly_df[col].dropna()

        x_day = np.arange(len(s_day), dtype=float)
        y_day = s_day.to_numpy(dtype=float)

        lr = stats.linregress(x_day, y_day)
        y_lin = lr.intercept + lr.slope * x_day

        poly_coef = np.polyfit(x_day, y_day, deg=2)
        y_poly2 = np.polyval(poly_coef, x_day)
        ss_tot = float(np.sum((y_day - np.mean(y_day)) ** 2))
        r2_poly2 = 1.0 - float(np.sum((y_day - y_poly2) ** 2)) / ss_tot

        mk_weekly = mann_kendall_and_sen(s_week)
        mk_weekly["sens_slope_per_year"] = round(mk_weekly["sens_slope"] * 52.14, 2)

        results[col] = {
            "linear": {
                "slope_per_day": round(float(lr.slope), 5),
                "slope_per_year": round(float(lr.slope * 365.25), 2),
                "r2": round(float(lr.rvalue ** 2), 4),
                "p_value": float(lr.pvalue),
            },
            "poly2": {"r2": round(float(r2_poly2), 4)},
            "mann_kendall_weekly": mk_weekly,
            "changepoints": detect_changepoints(s_day, min_size=35, pen=16.0),
            "linear_series": pd.Series(y_lin, index=s_day.index),
            "poly2_series": pd.Series(y_poly2, index=s_day.index),
        }
    return results


# --- 3. ДОСЛІДЖЕННЯ СЕЗОННОСТІ ТА СПЕКТРАЛЬНИХ ВЛАСТИВОСТЕЙ ---

def _hyndman_strengths(stl_res) -> tuple[float, float]:
    t = stl_res.trend.to_numpy(dtype=float)
    s = stl_res.seasonal.to_numpy(dtype=float)
    r = stl_res.resid.to_numpy(dtype=float)

    var_r = float(np.var(r, ddof=1))
    var_tr = float(np.var(t + r, ddof=1))
    var_sr = float(np.var(s + r, ddof=1))

    f_trend = max(0.0, 1.0 - var_r / var_tr) if var_tr > 1e-12 else 0.0
    f_season = max(0.0, 1.0 - var_r / var_sr) if var_sr > 1e-12 else 0.0
    return round(f_trend, 4), round(f_season, 4)


def _dominant_periods(detrended: pd.Series, fs: float = 1.0, top_k: int = 3) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    vals = detrended.dropna().to_numpy(dtype=float)
    vals = vals - np.mean(vals)
    freqs, power = signal.periodogram(vals, fs=fs)

    max_resolvable_period = len(vals) / 2.0
    mask = (freqs > 0) & ((1.0 / np.where(freqs > 0, freqs, np.inf)) <= max_resolvable_period)
    if not np.any(mask):
        mask = freqs > 0

    freqs, power = freqs[mask], power[mask]
    total_power = float(np.sum(power)) + 1e-12

    top_idx = np.argsort(power)[::-1][:top_k]
    periods = [
        {
            "period_weeks": round(float(1.0 / freqs[i]), 1),
            "period_months": round(float(1.0 / freqs[i]) / 4.345, 1),
            "power": round(float(power[i]), 4),
            "power_share_pct": round(float(power[i] / total_power * 100.0), 1),
        }
        for i in top_idx
    ]
    return freqs, power, periods


def analyze_seasonality(raw_df: pd.DataFrame, weekly_df: pd.DataFrame, monthly_df: pd.DataFrame) -> dict:
    results: dict[str, dict] = {}
    for col in FUEL_CODES:
        s_week = weekly_df[col].dropna()
        s_month = monthly_df[col].dropna()

        stl_w = STL(s_week, period=52, robust=True).fit()
        ft_w, fs_w = _hyndman_strengths(stl_w)

        stl_m = STL(s_month, period=12, robust=True).fit()
        ft_m, fs_m = _hyndman_strengths(stl_m)

        detrended_w = s_week - stl_w.trend

        x_w = np.arange(len(s_week), dtype=float)
        poly_w = np.polyval(np.polyfit(x_w, s_week.to_numpy(dtype=float), deg=2), x_w)
        detrended_spec = pd.Series(s_week.to_numpy(dtype=float) - poly_w, index=s_week.index)
        freqs_w, power_w, top_periods = _dominant_periods(detrended_spec, fs=1.0, top_k=3)

        month_groups = [
            grp.to_numpy(dtype=float)
            for _, grp in detrended_w.groupby(detrended_w.index.month)
            if len(grp) >= 2
        ]
        kw_stat, kw_p = stats.kruskal(*month_groups)
        monthly_effect = detrended_w.groupby(detrended_w.index.month).mean().round(3).to_dict()
        peak_month = int(max(monthly_effect, key=monthly_effect.get))
        trough_month = int(min(monthly_effect, key=monthly_effect.get))

        raw_diff = raw_df[col].diff().dropna()
        dow_groups = [
            grp.to_numpy(dtype=float)
            for _, grp in raw_diff.groupby(raw_diff.index.dayofweek)
            if len(grp) >= 5
        ]
        kw_dow_stat, kw_dow_p = stats.kruskal(*dow_groups)

        w_diff = s_week.diff().dropna()
        nlags_w = min(54, len(w_diff) // 2 - 1)
        acf_vals, _ = acf(w_diff, nlags=nlags_w, alpha=0.05)
        pacf_vals, _ = pacf(w_diff, nlags=nlags_w, alpha=0.05, method="ywm")

        results[col] = {
            "weekly_stl": {
                "trend": stl_w.trend,
                "seasonal": stl_w.seasonal,
                "resid": stl_w.resid,
                "detrended": detrended_w,
                "strength_trend": ft_w,
                "strength_seasonality": fs_w,
            },
            "monthly_stl": {"strength_trend": ft_m, "strength_seasonality": fs_m},
            "spectral": {"freqs": freqs_w, "power": power_w, "top_periods": top_periods},
            "kruskal_monthly": {
                "stat": round(float(kw_stat), 3),
                "p_value": float(kw_p),
                "is_significant": bool(kw_p < ALPHA),
                "peak_month": peak_month,
                "trough_month": trough_month,
            },
            "kruskal_dayofweek": {
                "stat": round(float(kw_dow_stat), 3),
                "p_value": float(kw_dow_p),
                "is_significant": bool(kw_dow_p < ALPHA),
            },
            "acf_pacf_weekly_diff": {"acf": acf_vals, "pacf": pacf_vals, "n_obs": int(len(w_diff))},
        }
    return results


# --- 4. ДОСЛІДЖЕННЯ ПОДІБНОСТІ (МІЖРЯДОВОЇ ТА ВНУТРІШНЬОЇ) ---

def z_norm(arr: np.ndarray) -> np.ndarray:
    std = float(np.std(arr))
    return (arr - float(np.mean(arr))) / (std if std > 1e-12 else 1.0)


def compute_dtw_with_path(x: np.ndarray, y: np.ndarray) -> tuple[float, float, list[tuple[int, int]]]:
    n, m = len(x), len(y)
    dp = np.full((n + 1, m + 1), np.inf, dtype=float)
    dp[0, 0] = 0.0

    for i in range(1, n + 1):
        xi = x[i - 1]
        for j in range(1, m + 1):
            cost = abs(xi - y[j - 1])
            dp[i, j] = cost + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])

    raw_dist = float(dp[n, m])
    path: list[tuple[int, int]] = []
    i, j = n, m
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        _, i, j = min(
            [
                (dp[i - 1, j - 1], i - 1, j - 1),
                (dp[i - 1, j], i - 1, j),
                (dp[i, j - 1], i, j - 1),
            ],
            key=lambda t: t[0],
        )
    path.reverse()
    return round(raw_dist, 3), round(raw_dist / len(path), 4), path


def compute_ccf_scan(s1: pd.Series, s2: pd.Series, max_lag: int = 21) -> dict:
    lags = list(range(-max_lag, max_lag + 1))
    corrs = [float(s1.shift(lag).corr(s2)) for lag in lags]
    best_idx = int(np.argmax(np.abs(corrs)))

    return {
        "lags": lags,
        "corrs": corrs,
        "best_lag": int(lags[best_idx]),
        "best_corr": round(float(corrs[best_idx]), 4),
        "lag0_corr": round(float(corrs[lags.index(0)]), 4),
        "conf_bound": round(float(1.96 / np.sqrt(len(s1.dropna()))), 4),
    }


def hurst_exponent_rs(series: pd.Series) -> float | None:
    x = series.dropna().to_numpy(dtype=float)
    n = len(x)
    sizes = [w for w in (8, 12, 16, 24, 32, 48, 64, 96, 128, 192) if w <= n // 2]
    if len(sizes) < 3:
        return None

    log_sizes, log_rs = [], []
    for w in sizes:
        n_blocks = n // w
        rs_blocks = []
        for b in range(n_blocks):
            block = x[b * w : (b + 1) * w]
            s_val = float(np.std(block, ddof=1))
            if s_val <= 1e-12:
                continue
            dev = np.cumsum(block - np.mean(block))
            rs_blocks.append(float(np.max(dev) - np.min(dev)) / s_val)
        if rs_blocks:
            log_sizes.append(np.log(w))
            log_rs.append(np.log(np.mean(rs_blocks)))

    if len(log_sizes) < 3:
        return None
    slope, *_ = stats.linregress(log_sizes, log_rs)
    return round(float(slope), 4)


def analyze_similarity(
    raw_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    weekly_df: pd.DataFrame,
    seasonality_res: dict,
) -> dict:
    diff_daily = daily_df.diff().dropna()
    diff_weekly = weekly_df.diff().dropna()
    log_ret_raw = np.log(raw_df / raw_df.shift(1)).dropna()

    corr_matrices = {
        "levels_pearson": daily_df.corr(method="pearson").round(4),
        "diff_daily_pearson": diff_daily.corr(method="pearson").round(4),
        "diff_daily_spearman": diff_daily.corr(method="spearman").round(4),
        "diff_weekly_pearson": diff_weekly.corr(method="pearson").round(4),
    }

    pairwise: dict[str, dict] = {}
    for c1, c2 in combinations(FUEL_CODES, 2):
        pair_key = f"{c1}_vs_{c2}"

        z1_lvl = z_norm(daily_df[c1].to_numpy(dtype=float))
        z2_lvl = z_norm(daily_df[c2].to_numpy(dtype=float))
        z1_diff = z_norm(diff_daily[c1].to_numpy(dtype=float))
        z2_diff = z_norm(diff_daily[c2].to_numpy(dtype=float))

        ccf_daily = compute_ccf_scan(diff_daily[c1], diff_daily[c2], max_lag=21)
        ccf_weekly = compute_ccf_scan(diff_weekly[c1], diff_weekly[c2], max_lag=12)

        zw1 = z_norm(weekly_df[c1].to_numpy(dtype=float))
        zw2 = z_norm(weekly_df[c2].to_numpy(dtype=float))
        dtw_w_raw, dtw_w_norm, dtw_w_path = compute_dtw_with_path(zw1, zw2)

        coint_t_12, coint_p_12, _ = coint(daily_df[c1], daily_df[c2])
        _, coint_p_21, _ = coint(daily_df[c2], daily_df[c1])
        best_coint_p = min(float(coint_p_12), float(coint_p_21))

        p_lvl_r, _ = stats.pearsonr(daily_df[c1], daily_df[c2])
        p_diff_r, p_diff_pv = stats.pearsonr(diff_daily[c1], diff_daily[c2])
        s_diff_r, _ = stats.spearmanr(diff_daily[c1], diff_daily[c2])
        p_ret_r, _ = stats.pearsonr(log_ret_raw[c1], log_ret_raw[c2])

        pairwise[pair_key] = {
            "c1": c1,
            "c2": c2,
            "pearson_levels": round(float(p_lvl_r), 4),
            "pearson_diff_daily": round(float(p_diff_r), 4),
            "pearson_diff_daily_p": float(p_diff_pv),
            "spearman_diff_daily": round(float(s_diff_r), 4),
            "pearson_log_returns_raw": round(float(p_ret_r), 4),
            "euclidean_z_levels": round(float(euclidean(z1_lvl, z2_lvl)), 3),
            "cosine_sim_z_levels": round(float(1.0 - cosine(z1_lvl, z2_lvl)), 4),
            "cosine_sim_z_diff": round(float(1.0 - cosine(z1_diff, z2_diff)), 4),
            "ccf_daily": ccf_daily,
            "ccf_weekly": ccf_weekly,
            "dtw_weekly_raw": dtw_w_raw,
            "dtw_weekly_norm": dtw_w_norm,
            "dtw_weekly_path": dtw_w_path,
            "cointegration_t": round(float(coint_t_12), 4),
            "cointegration_p": best_coint_p,
            "is_cointegrated": bool(best_coint_p < ALPHA),
        }

    self_similarity: dict[str, dict] = {}
    for col in FUEL_CODES:
        detrended_w = seasonality_res[col]["weekly_stl"]["detrended"]
        df_yoy = pd.DataFrame(
            {
                "week": detrended_w.index.isocalendar().week.astype(int),
                "year": detrended_w.index.year,
                "val": detrended_w.to_numpy(dtype=float),
            }
        )
        yoy_pivot = df_yoy.pivot_table(index="week", columns="year", values="val")
        years_present = [y for y in (2024, 2025, 2026) if y in yoy_pivot.columns]
        yoy_corr = yoy_pivot[years_present].corr().round(4)

        self_similarity[col] = {
            "hurst_trading_diff": hurst_exponent_rs(raw_df[col].diff().dropna()),
            "hurst_weekly_diff": hurst_exponent_rs(weekly_df[col].diff().dropna()),
            "yoy_detrended_corr": {
                str(y1): {str(y2): float(yoy_corr.loc[y1, y2]) for y2 in years_present}
                for y1 in years_present
            },
            "yoy_pivot": yoy_pivot[years_present],
        }

    return {"corr_matrices": corr_matrices, "pairwise": pairwise, "self_similarity": self_similarity}