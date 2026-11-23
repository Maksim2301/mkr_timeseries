import re
import time
from bs4 import BeautifulSoup
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from config import (
    CSV_PATH,
    END_DATE,
    FUEL_CODES,
    FUELS,
    HTTP_HEADERS,
    OUTPUT_DIR,
    START_DATE,
)


def _create_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=4,
        backoff_factor=1.0,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update(HTTP_HEADERS)
    return session


def parse_fuel_html(html: str) -> dict[str, float]:
    soup = BeautifulSoup(html, "html.parser")
    records: dict[str, float] = {}

    for table in soup.find_all("table"):
        for row in table.find_all("tr"):
            cells = [c.get_text(" ", strip=True) for c in row.find_all(["th", "td"])]
            if len(cells) < 2:
                continue

            date_match = re.search(r"\b(\d{1,2}\.\d{2}\.\d{4})\b", cells[0])
            if not date_match:
                continue

            raw_price = cells[1].replace(",", ".").replace("\xa0", "").strip()
            price_match = re.search(r"\d+(?:\.\d+)?", raw_price)
            if not price_match:
                continue

            price = float(price_match.group(0))
            if 5.0 <= price <= 250.0:
                records[date_match.group(1)] = price

    return records


def fetch_month_html(session: requests.Session, slug: str, ym: str) -> tuple[str, dict]:
    url = f"https://index.minfin.com.ua/ua/markets/fuel/{slug}/{ym}/"
    resp = session.get(url, timeout=15)
    resp.raise_for_status()
    resp.encoding = resp.apparent_encoding or "utf-8"
    meta = {"url": url, "status": resp.status_code, "bytes": len(resp.content)}
    time.sleep(0.20)
    return resp.text, meta


def scrape_all_fuels(start_date: str = START_DATE, end_date: str = END_DATE) -> tuple[pd.DataFrame, dict]:
    months = pd.period_range(start=start_date[:7], end=end_date[:7], freq="M")
    series_dict: dict[str, pd.Series] = {}

    t_start = time.perf_counter()
    total_requests = 0
    success_requests = 0
    failed_requests = 0
    total_bytes = 0

    print("\n" + "=" * 72)
    print("ЕТАП 1. ВЕБ-СКРАПІНГ ДАНИХ (index.minfin.com.ua)")
    print("=" * 72)
    print(f"Період: {start_date} .. {end_date} ({len(months)} місячних сторінок на кожен вид пального)")

    with _create_session() as session:
        for fuel_code, meta in FUELS.items():
            slug = meta["slug"]
            print(f"\n[SCRAPE] {fuel_code} ({meta['label']}) | URL: https://index.minfin.com.ua/ua/markets/fuel/{slug}/{{YYYY-MM}}/")
            fuel_records: dict[str, float] = {}
            year_counts: dict[int, int] = {}

            for idx, period in enumerate(months):
                ym = period.strftime("%Y-%m")
                total_requests += 1
                try:
                    html, resp_meta = fetch_month_html(session, slug, ym)
                    parsed = parse_fuel_html(html)
                    success_requests += 1
                    total_bytes += resp_meta["bytes"]
                    fuel_records.update(parsed)
                    year_counts[period.year] = year_counts.get(period.year, 0) + len(parsed)

                    if idx == 0 or idx == len(months) - 1:
                        sample_pairs = dict(list(parsed.items())[:3])
                        print(
                            f"  -> {ym}: HTTP {resp_meta['status']} OK | "
                            f"HTML {resp_meta['bytes'] / 1024:.1f} KB | "
                            f"рядків: {len(parsed)} | приклад: {sample_pairs}"
                        )
                except requests.RequestException as exc:
                    failed_requests += 1
                    print(f"  [WARN] Помилка для {slug}/{ym}: {exc}")

            if not fuel_records:
                raise RuntimeError(f"Не отримано жодного запису для {fuel_code}")

            s = pd.Series(fuel_records, name=fuel_code, dtype=float)
            s.index = pd.to_datetime(s.index, format="%d.%m.%Y")
            s = s[~s.index.duplicated(keep="last")].sort_index()
            series_dict[fuel_code] = s

            yr_str = ", ".join(f"{yr}: {cnt} дн." for yr, cnt in sorted(year_counts.items()))
            print(f"  -> Усього унікальних торгових днів для {fuel_code}: {len(s)} ({yr_str})")

    df = pd.concat(series_dict.values(), axis=1)
    df.index.name = "Date"
    df = df.sort_index().loc[start_date:end_date]
    elapsed = round(time.perf_counter() - t_start, 2)

    scrape_stats = {
        "mode": "Веб-скрапінг (live HTTP + BeautifulSoup)",
        "source": "https://index.minfin.com.ua/ua/markets/fuel/",
        "total_requests": total_requests,
        "success_requests": success_requests,
        "failed_requests": failed_requests,
        "total_html_mb": round(total_bytes / (1024 * 1024), 2),
        "elapsed_sec": elapsed,
        "rows_scraped": int(len(df)),
        "columns": list(df.columns),
    }

    print("\n--- Підсумок роботи веб-скрапера ---")
    print(
        f"HTTP-запитів: {total_requests} (успішних 200 OK: {success_requests}, помилок: {failed_requests}) | "
        f"Завантажено HTML: {scrape_stats['total_html_mb']} МБ | Час: {elapsed} с"
    )
    print(f"Результуюча таблиця: {df.shape[0]} рядків × {df.shape[1]} стовпців | Пропуски (NaN): {df.isna().sum().to_dict()}")
    print("\nПерші 5 спарсених рядків:")
    print(df.head())
    print("\nОстанні 5 спарсених рядків:")
    print(df.tail())

    return df, scrape_stats


def load_or_scrape_data(skip_scrape: bool = False) -> tuple[pd.DataFrame, dict]:
    if skip_scrape and CSV_PATH.exists():
        print(f"\n[DATA] Завантаження локального файлу {CSV_PATH.name} (режим --skip-scrape)")
        df = pd.read_csv(CSV_PATH, parse_dates=["Date"], index_col="Date").sort_index()
        print(f"Розмір таблиці: {df.shape[0]} × {df.shape[1]}")
        print(df.head())
        return df, {
            "mode": "Локальний CSV (--skip-scrape)",
            "source": CSV_PATH.name,
            "rows_scraped": int(len(df)),
            "columns": list(df.columns),
        }

    try:
        df, scrape_stats = scrape_all_fuels()
        df.to_csv(CSV_PATH, index=True, float_format="%.2f")
        print(f"[DATA] Спарсений датасет збережено у {CSV_PATH.name}")
        return df, scrape_stats
    except Exception as exc:
        if CSV_PATH.exists():
            print(f"\n[WARN] Скрапінг перервано ({exc}). Використано резервний {CSV_PATH.name}.")
            df = pd.read_csv(CSV_PATH, parse_dates=["Date"], index_col="Date").sort_index()
            return df, {
                "mode": "Резервний CSV (після помилки мережі)",
                "source": CSV_PATH.name,
                "rows_scraped": int(len(df)),
                "columns": list(df.columns),
            }
        raise


def detect_hampel_outliers(
    series: pd.Series,
    window: int = 21,
    n_sigmas: float = 3.5,
    min_scale: float = 0.30,
) -> pd.DataFrame:
    s = series.dropna()
    rolling_med = s.rolling(window=window, center=True, min_periods=5).median()
    abs_dev = (s - rolling_med).abs()
    rolling_mad = abs_dev.rolling(window=window, center=True, min_periods=5).median()

    scale = np.maximum(1.4826 * rolling_mad, min_scale)
    z_robust = abs_dev / scale
    is_outlier = z_robust > n_sigmas

    return pd.DataFrame(
        {
            "value": s[is_outlier],
            "local_median": rolling_med[is_outlier],
            "deviation": (s - rolling_med)[is_outlier],
            "robust_z": z_robust[is_outlier],
        }
    )


def _safe_monthly_resample(daily_df: pd.DataFrame) -> pd.DataFrame:
    try:
        return daily_df.resample("ME").mean()
    except ValueError:
        return daily_df.resample("M").mean()


def prepare_datasets(raw_df: pd.DataFrame) -> dict:
    df = raw_df[FUEL_CODES].sort_index()
    df = df[~df.index.duplicated(keep="last")]

    raw_missing_per_col = {col: int(df[col].isna().sum()) for col in FUEL_CODES}

    daily_df = df.asfreq("D").ffill().bfill()
    weekly_df = daily_df.resample("W-FRI").mean()
    monthly_df = _safe_monthly_resample(daily_df)

    expected_business = pd.date_range(df.index.min(), df.index.max(), freq="B")
    missing_business = [d.strftime("%Y-%m-%d") for d in expected_business.difference(df.index)]

    outliers_by_fuel: dict[str, list[dict]] = {}
    for col in FUEL_CODES:
        out_df = detect_hampel_outliers(df[col], window=21, n_sigmas=3.5, min_scale=0.30)
        outliers_by_fuel[col] = [
            {
                "date": dt.strftime("%Y-%m-%d"),
                "value": round(float(row["value"]), 2),
                "local_median": round(float(row["local_median"]), 2),
                "deviation": round(float(row["deviation"]), 2),
                "robust_z": round(float(row["robust_z"]), 2),
            }
            for dt, row in out_df.iterrows()
        ]

    daily_df.to_csv(OUTPUT_DIR / "fuel_daily.csv", float_format="%.4f")
    weekly_df.to_csv(OUTPUT_DIR / "fuel_weekly.csv", float_format="%.4f")
    monthly_df.to_csv(OUTPUT_DIR / "fuel_monthly.csv", float_format="%.4f")

    summary = {
        "raw_rows": int(len(df)),
        "daily_rows": int(len(daily_df)),
        "weekly_rows": int(len(weekly_df)),
        "monthly_rows": int(len(monthly_df)),
        "start_date": df.index.min().strftime("%Y-%m-%d"),
        "end_date": df.index.max().strftime("%Y-%m-%d"),
        "raw_missing_per_col": raw_missing_per_col,
        "missing_business_days_count": len(missing_business),
        "calendar_days_filled_pct": round((len(daily_df) - len(df)) / len(daily_df) * 100.0, 2),
        "outliers": outliers_by_fuel,
    }

    return {
        "raw_df": df,
        "daily_df": daily_df,
        "weekly_df": weekly_df,
        "monthly_df": monthly_df,
        "summary": summary,
    }