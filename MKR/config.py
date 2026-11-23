from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
FIGURES_DIR = OUTPUT_DIR / "figures"
CSV_PATH = BASE_DIR / "fuel_prices.csv"

START_DATE = "2023-12-01"
END_DATE = "2026-11-20"
ALPHA = 0.05

FUELS = {
    "A95": {"slug": "a95", "label": "Бензин А-95", "color": "#1f77b4"},
    "DT": {"slug": "dt", "label": "Дизельне пальне (ДП)", "color": "#d62728"},
    "LPG": {"slug": "lpg", "label": "Автогаз (LPG)", "color": "#2ca02c"},
}
FUEL_CODES = list(FUELS.keys())

MONTH_NAMES_UK = {
    1: "Січень", 2: "Лютий", 3: "Березень", 4: "Квітень",
    5: "Травень", 6: "Червень", 7: "Липень", 8: "Серпень",
    9: "Вересень", 10: "Жовтень", 11: "Листопад", 12: "Грудень",
}

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "uk-UA,uk;q=0.9,en-US;q=0.8,en;q=0.7",
    "Referer": "https://index.minfin.com.ua/ua/markets/fuel/",
}

def ensure_dirs() -> None:
    for d in (OUTPUT_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)