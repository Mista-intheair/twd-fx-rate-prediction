from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from .data import assemble_market_data, align_market_data
from .model import forecast_next_period, fit_linear_model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="TWD exchange-rate prediction and interest-differential model")
    parser.add_argument("--domestic-rate-csv", default=None, help="Optional CSV fallback with date and domestic rate columns")
    parser.add_argument("--domestic-rate-column", default=None, help="Optional domestic rate column name for CSV fallback")
    parser.add_argument("--fx-ticker", default="TWD=X", help="Yahoo Finance FX ticker for CSV fallback")
    parser.add_argument("--fx-period", default="10y", help="Yahoo Finance download period for CSV fallback")
    parser.add_argument("--us-series-id", default="DGS1", help="FRED series id for the U.S. rate")
    parser.add_argument("--cbc-fx-series-id", default="BP01D01", help="CBC API series id for exchange rates")
    parser.add_argument("--cbc-rate-series-id", default="EG2AM01", help="CBC API series id for Taiwan interest rates")
    parser.add_argument("--use-cbc-api", action="store_true", default=True, help="Use the CBC API as the primary data source")
    parser.add_argument("--no-cbc-api", dest="use_cbc_api", action="store_false", help="Disable CBC API and use the CSV/Yahoo fallback")
    parser.add_argument("--output-dir", default="artifacts", help="Directory for generated plots")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    market_data = assemble_market_data(
        domestic_rate_csv=args.domestic_rate_csv,
        fx_ticker=args.fx_ticker,
        fx_period=args.fx_period,
        us_series_id=args.us_series_id,
        cbc_fx_series_id=args.cbc_fx_series_id,
        cbc_rate_series_id=args.cbc_rate_series_id,
        use_cbc_api=args.use_cbc_api,
    )

    if not args.use_cbc_api and args.domestic_rate_column:
        market_data = market_data.__class__(
            fx=market_data.fx,
            domestic_rate=market_data.domestic_rate.rename(columns={"domestic_rate": args.domestic_rate_column}),
            us_rate=market_data.us_rate,
        )
        aligned = align_market_data(market_data)
        aligned = aligned.rename(columns={args.domestic_rate_column: "domestic_rate"})
    else:
        aligned = align_market_data(market_data)

    result = fit_linear_model(aligned)
    next_return = forecast_next_period(aligned, result.coefficients)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(12, 6))
    result.frame[["actual", "prediction"]].plot(ax=axis, linewidth=1.2)
    axis.set_title("TWD FX Next-Day Return: Actual vs Predicted")
    axis.set_ylabel("Log return")
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_dir / "prediction_vs_actual.png", dpi=160)
    plt.close(figure)

    print("=== Model Summary ===")
    print(result.coefficients.to_string())
    print()
    for key, value in result.metrics.items():
        print(f"{key}: {value:.6f}" if key != "observations" else f"{key}: {int(value)}")
    print()
    print(f"Next-period return forecast: {next_return:.6f}")
    print(f"Plot saved to: {output_dir / 'prediction_vs_actual.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
