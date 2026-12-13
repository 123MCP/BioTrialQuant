"""Public biotech ETF and large-cap biopharma benchmark ingestion and statistics."""

from __future__ import annotations

import datetime as dt
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yfinance as yf

from biotrialquant.schemas import MarketBenchmarkSummary

logger = logging.getLogger(__name__)

BENCHMARK_TICKERS: tuple[str, ...] = ("XBI", "IBB", "LLY", "MRK", "BMY", "PFE", "AMGN", "GILD")
SPONSOR_BENCHMARK_TICKERS: tuple[str, ...] = ("LLY", "MRK", "BMY", "PFE", "AMGN", "GILD")


def _extract_close_series(raw: Any, ticker: str) -> Any:
    """Extract a 1D close-price Series for ``ticker`` across yfinance >= 1.x column shapes."""
    if raw is None or getattr(raw, "empty", True):
        return None

    columns = raw.columns
    if hasattr(columns, "nlevels") and columns.nlevels > 1:
        for price_col in ("Close", "Adj Close"):
            if (price_col, ticker) in columns:
                series = raw[(price_col, ticker)]
                if not series.isna().all():
                    return series
            if (ticker, price_col) in columns:
                series = raw[(ticker, price_col)]
                if not series.isna().all():
                    return series
        return None

    for col in ("Close", "Adj Close", ticker):
        if col in columns:
            series = raw[col]
            if hasattr(series, "ndim") and series.ndim > 1:
                if ticker in series.columns:
                    series = series[ticker]
                else:
                    series = series.iloc[:, 0]
            if not series.isna().all():
                return series
    return None


def _normalize_date_index(index: Any) -> list[dt.date]:
    """Convert a pandas DatetimeIndex/Index into naive ``datetime.date`` objects."""
    dates: list[dt.date] = []
    for ts in index:
        if hasattr(ts, "date"):
            dates.append(ts.date())
        else:
            dates.append(dt.date.fromisoformat(str(ts)[:10]))
    return dates


def _series_to_polars(series: Any, ticker: str) -> pl.DataFrame:
    """Convert a 1D price Series (from yfinance) to a deduplicated 2-column Polars DataFrame."""
    dates = _normalize_date_index(series.index)
    raw_vals = np.asarray(series.to_numpy(), dtype=np.float64)
    clean_vals: list[float | None] = [
        None if not math.isfinite(float(v)) else float(v) for v in raw_vals
    ]
    return (
        pl.DataFrame(
            {"date": dates, ticker: clean_vals},
            schema={"date": pl.Date(), ticker: pl.Float64()},
        )
        .unique(subset=["date"], keep="last")
        .sort("date")
    )


def fetch_and_save_market_benchmarks(output_csv: Path, period: str = "5y") -> pl.DataFrame:
    """Fetch 5-year daily close prices for biotech benchmarks and write CSV."""
    raw_multi = yf.download(
        list(BENCHMARK_TICKERS),
        period=period,
        auto_adjust=True,
        progress=False,
        threads=True,
    )

    frames: dict[str, pl.DataFrame] = {}
    for ticker in BENCHMARK_TICKERS:
        extracted = _extract_close_series(raw_multi, ticker)
        if extracted is not None:
            frames[ticker] = _series_to_polars(extracted, ticker)

    # Individual fallback retry for any missing/empty ticker column
    missing = [t for t in BENCHMARK_TICKERS if t not in frames]
    for ticker in missing:
        for use_history in (False, True):
            try:
                if use_history:
                    hist = yf.Ticker(ticker).history(period=period, auto_adjust=True)
                else:
                    hist = yf.download(
                        ticker,
                        period=period,
                        auto_adjust=True,
                        progress=False,
                    )
                extracted = _extract_close_series(hist, ticker)
                if extracted is not None:
                    frames[ticker] = _series_to_polars(extracted, ticker)
                    break
            except Exception as exc:
                logger.warning("yfinance fallback attempt failed for %s: %s", ticker, exc)
                continue

    if len(frames) < len(BENCHMARK_TICKERS):
        absent = [t for t in BENCHMARK_TICKERS if t not in frames]
        raise RuntimeError(f"Failed to download benchmark price series for: {absent}")

    df = frames[BENCHMARK_TICKERS[0]]
    for ticker in BENCHMARK_TICKERS[1:]:
        df = df.join(frames[ticker], on="date", how="full", coalesce=True)

    df = (
        df.sort("date")
        .with_columns([pl.col(t).forward_fill() for t in BENCHMARK_TICKERS])
        .drop_nulls()
        .select(["date", *BENCHMARK_TICKERS])
    )

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(out_path)
    return df


def load_market_benchmarks(
    csv_path: Path, allow_network_fallback: bool = False
) -> pl.DataFrame:
    """Load market benchmark CSV into a typed Polars DataFrame."""
    path = Path(csv_path)
    if not path.exists():
        if allow_network_fallback:
            return fetch_and_save_market_benchmarks(path)
        raise FileNotFoundError(f"Market benchmark CSV not found: {path}")

    df = pl.read_csv(path, try_parse_dates=True)
    casts: list[pl.Expr] = [pl.col("date").cast(pl.Date)]
    for col in df.columns:
        if col != "date":
            casts.append(pl.col(col).cast(pl.Float64))
    return df.with_columns(casts).sort("date")


def summarize_market_benchmarks(prices_df: pl.DataFrame) -> MarketBenchmarkSummary:
    """Compute volatility, return, max drawdown, and return correlation statistics."""
    if "date" not in prices_df.columns:
        raise ValueError("prices_df must contain a 'date' column")

    ordered = prices_df.sort("date")
    tickers = [col for col in ordered.columns if col != "date"]
    if not tickers or ordered.height < 2:
        raise ValueError("prices_df must have at least 2 trading days and 1 ticker column")

    dates = ordered["date"].to_list()
    start_date = dates[0].isoformat() if hasattr(dates[0], "isoformat") else str(dates[0])
    end_date = dates[-1].isoformat() if hasattr(dates[-1], "isoformat") else str(dates[-1])

    price_mat = ordered.select(tickers).to_numpy().astype(np.float64)
    returns = price_mat[1:] / price_mat[:-1] - 1.0

    ann_vol: dict[str, float] = {}
    ann_ret: dict[str, float] = {}
    max_dd: dict[str, float] = {}
    sqrt_252 = math.sqrt(252.0)

    for idx, ticker in enumerate(tickers):
        ret_col = returns[:, idx]
        price_col = price_mat[:, idx]
        std_val = float(np.std(ret_col, ddof=1)) if ret_col.shape[0] > 1 else 0.0
        ann_vol[ticker] = std_val * sqrt_252
        ann_ret[ticker] = float(np.mean(ret_col) * 252.0)
        running_peak = np.maximum.accumulate(price_col)
        drawdowns = price_col / running_peak - 1.0
        max_dd[ticker] = float(np.min(drawdowns))

    n_tickers = len(tickers)
    if n_tickers == 1:
        corr_mat = np.ones((1, 1), dtype=np.float64)
    else:
        raw_corr = np.corrcoef(returns, rowvar=False)
        corr_mat = np.atleast_2d(np.asarray(raw_corr, dtype=np.float64))
        corr_mat = np.nan_to_num(corr_mat, nan=0.0)
        corr_mat = np.clip(corr_mat, -1.0, 1.0)
        np.fill_diagonal(corr_mat, 1.0)

    correlation_matrix: dict[str, dict[str, float]] = {
        ti: {tj: float(corr_mat[i, j]) for j, tj in enumerate(tickers)}
        for i, ti in enumerate(tickers)
    }

    sponsor_present = [t for t in SPONSOR_BENCHMARK_TICKERS if t in correlation_matrix]
    pairwise_corrs = [
        correlation_matrix[ti][tj]
        for i, ti in enumerate(sponsor_present)
        for tj in sponsor_present[i + 1 :]
    ]
    mean_sponsor_pairwise_corr = float(np.mean(pairwise_corrs)) if pairwise_corrs else 0.0
    xbi_ibb_corr = float(correlation_matrix.get("XBI", {}).get("IBB", 0.0))

    return MarketBenchmarkSummary(
        tickers=tickers,
        start_date=start_date,
        end_date=end_date,
        n_trading_days=ordered.height,
        annualized_volatility=ann_vol,
        max_drawdown=max_dd,
        annualized_return=ann_ret,
        correlation_matrix=correlation_matrix,
        mean_sponsor_pairwise_corr=mean_sponsor_pairwise_corr,
        xbi_ibb_corr=xbi_ibb_corr,
    )


__all__ = [
    "BENCHMARK_TICKERS",
    "SPONSOR_BENCHMARK_TICKERS",
    "fetch_and_save_market_benchmarks",
    "load_market_benchmarks",
    "summarize_market_benchmarks",
]
