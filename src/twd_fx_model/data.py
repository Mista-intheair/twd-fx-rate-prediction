from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd
import requests
import yfinance as yf


FRED_US_YIELD_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
CBC_API_URL = "https://cpx.cbc.gov.tw/API/DataAPI/Get?FileName={series_id}"


@dataclass(frozen=True)
class MarketData:
    fx: pd.DataFrame
    domestic_rate: pd.DataFrame
    us_rate: pd.DataFrame


def _parse_cbc_response(series_id: str) -> dict:
    response = requests.get(CBC_API_URL.format(series_id=series_id), timeout=30)
    response.raise_for_status()
    payload = response.json()
    if "data" not in payload or "dataSets" not in payload["data"]:
        raise ValueError(f"Unexpected CBC response for {series_id}")
    return payload


def _build_cbc_frame(series_id: str, value_name: str) -> pd.DataFrame:
    payload = _parse_cbc_response(series_id)
    data_rows = payload["data"]["dataSets"]
    structure = payload["data"].get("structure", {})
    labels = []
    for key in structure:
        labels.extend([item.get("data", key) for item in structure[key]])

    frame = pd.DataFrame(data_rows)
    if frame.empty:
        raise ValueError(f"No data returned for CBC series: {series_id}")

    columns = ["date"] + labels[: frame.shape[1] - 1]
    frame.columns = columns
    frame = frame.iloc[:, : len(columns)].copy()
    frame["date"] = frame["date"].astype(str)
    frame[value_name] = pd.to_numeric(frame.iloc[:, 1], errors="coerce")
    return frame[["date", value_name]].copy()


def load_cbc_fx_series(series_id: str = "BP01D01", value_name: str = "fx_rate") -> pd.DataFrame:
    frame = _build_cbc_frame(series_id=series_id, value_name=value_name)
    frame["date"] = pd.to_datetime(frame["date"], format="%Y%m%d", errors="coerce")
    frame = frame.dropna(subset=["date", value_name]).set_index("date").sort_index()
    return frame


def load_cbc_rate_series(series_id: str = "EG2AM01", value_name: str = "domestic_rate") -> pd.DataFrame:
    frame = _build_cbc_frame(series_id=series_id, value_name=value_name)
    frame["date"] = frame["date"].astype(str)
    frame["date"] = pd.to_datetime(frame["date"].str.replace("M", "-", regex=False) + "-01", format="%Y-%m-%d", errors="coerce")
    frame = frame.dropna(subset=["date", value_name]).set_index("date").sort_index()
    return frame


def download_fx_series(ticker: str = "TWD=X", period: str = "10y") -> pd.DataFrame:
    data = yf.download(ticker, period=period, interval="1d", progress=False)
    if data.empty:
        raise ValueError(f"No FX data returned for ticker: {ticker}")

    if isinstance(data.columns, pd.MultiIndex):
        close = data["Close"].copy()
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
    else:
        close = data["Close"].copy()

    fx = close.to_frame(name="fx_rate")
    fx.index = pd.to_datetime(fx.index)
    fx = fx.sort_index().dropna()
    return fx


def load_rate_csv(path: str | Path, value_column: Optional[str] = None) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "date" not in frame.columns:
        raise ValueError("Domestic rate CSV must contain a 'date' column")

    if value_column is None:
        candidates = [column for column in frame.columns if column != "date"]
        if not candidates:
            raise ValueError("Domestic rate CSV must contain at least one rate column")
        value_column = candidates[0]

    if value_column not in frame.columns:
        raise ValueError(f"Column '{value_column}' was not found in {path}")

    rate = frame[["date", value_column]].copy()
    rate["date"] = pd.to_datetime(rate["date"])
    rate = rate.rename(columns={value_column: "domestic_rate"}).set_index("date")
    rate["domestic_rate"] = pd.to_numeric(rate["domestic_rate"], errors="coerce")
    rate = rate.sort_index().dropna()
    return rate


def download_us_rate(series_id: str = "DGS1") -> pd.DataFrame:
    url = FRED_US_YIELD_URL.format(series_id=series_id)
    frame = pd.read_csv(url)
    if "observation_date" in frame.columns:
        date_column = "observation_date"
    elif "DATE" in frame.columns:
        date_column = "DATE"
    else:
        raise ValueError(f"Unexpected FRED response for {series_id}")

    value_column = series_id if series_id in frame.columns else next(
        (column for column in frame.columns if column != date_column),
        None,
    )
    if value_column is None:
        raise ValueError(f"Unexpected FRED response for {series_id}")

    rate = frame.rename(columns={date_column: "date", value_column: "us_rate"})[["date", "us_rate"]].copy()
    rate["date"] = pd.to_datetime(rate["date"])
    rate["us_rate"] = pd.to_numeric(rate["us_rate"], errors="coerce")
    rate = rate.set_index("date").sort_index().dropna()
    return rate


def assemble_market_data(
    domestic_rate_csv: str | Path | None = None,
    fx_ticker: str = "TWD=X",
    fx_period: str = "10y",
    us_series_id: str = "DGS1",
    cbc_fx_series_id: str = "BP01D01",
    cbc_rate_series_id: str = "EG2AM01",
    use_cbc_api: bool = True,
) -> MarketData:
    if use_cbc_api:
        fx = load_cbc_fx_series(series_id=cbc_fx_series_id)
        domestic_rate = load_cbc_rate_series(series_id=cbc_rate_series_id)
    else:
        if domestic_rate_csv is None:
            raise ValueError("domestic_rate_csv is required when use_cbc_api is False")
        fx = download_fx_series(ticker=fx_ticker, period=fx_period)
        domestic_rate = load_rate_csv(domestic_rate_csv)
    us_rate = download_us_rate(series_id=us_series_id)
    return MarketData(fx=fx, domestic_rate=domestic_rate, us_rate=us_rate)


def align_market_data(market_data: MarketData) -> pd.DataFrame:
    fx = market_data.fx.copy().rename(columns={"fx_rate": "fx_rate"})
    domestic = market_data.domestic_rate.copy()
    us = market_data.us_rate.copy()

    daily_index = pd.date_range(
        start=max(frame.index.min() for frame in [fx, domestic, us]),
        end=min(frame.index.max() for frame in [fx, domestic, us]),
        freq="B",
    )

    merged = pd.DataFrame(index=daily_index)
    merged = merged.join(fx, how="left")
    merged = merged.join(domestic, how="left")
    merged = merged.join(us, how="left")
    merged = merged.ffill().dropna()
    return merged
