import argparse
from analysis import (
    analyze_seasonality,
    analyze_similarity,
    analyze_statistics,
    analyze_trends,
)
from config import FIGURES_DIR, ensure_dirs
from output_builder import (
    generate_all_plots,
    generate_markdown_report,
    print_console_summary,
    save_metrics_json,
)
from scraper_etl import load_or_scrape_data, prepare_datasets

def main(skip_scrape: bool = False) -> None:
    ensure_dirs()

    raw_df, scrape_info = load_or_scrape_data(skip_scrape=skip_scrape)
    etl = prepare_datasets(raw_df)

    stats_res = analyze_statistics(etl["raw_df"], etl["daily_df"])
    trend_res = analyze_trends(etl["daily_df"], etl["weekly_df"])
    seasonality_res = analyze_seasonality(etl["raw_df"], etl["weekly_df"], etl["monthly_df"])
    similarity_res = analyze_similarity(etl["raw_df"], etl["daily_df"], etl["weekly_df"], seasonality_res)

    figures = generate_all_plots(
        raw_df=etl["raw_df"],
        daily_df=etl["daily_df"],
        weekly_df=etl["weekly_df"],
        etl_summary=etl["summary"],
        stats_res=stats_res,
        trend_res=trend_res,
        seasonality_res=seasonality_res,
        similarity_res=similarity_res,
    )
    metrics_path = save_metrics_json(
        scrape_info, etl["summary"], stats_res, trend_res, seasonality_res, similarity_res
    )
    report_path = generate_markdown_report(
        raw_df=etl["raw_df"],
        scrape_info=scrape_info,
        etl_summary=etl["summary"],
        stats_res=stats_res,
        trend_res=trend_res,
        seasonality_res=seasonality_res,
        similarity_res=similarity_res,
        figures=figures,
    )

    print_console_summary(etl["summary"], stats_res, trend_res, seasonality_res, similarity_res)
    print(f"\nМетрики       : {metrics_path}")
    print(f"Markdown-звіт : {report_path}")
    print(f"Графіків      : {len(figures['stl']) + 7} у папці {FIGURES_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Повне дослідження часових рядів цін на пальне.")
    parser.add_argument("--skip-scrape", action="store_true", help="Використати локальний CSV замість веб-скрапінгу.")
    args = parser.parse_args()
    main(skip_scrape=args.skip_scrape)