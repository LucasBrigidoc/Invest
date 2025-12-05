"""
Data providers for fetching market data.

This module implements an abstract DataProvider interface and concrete
implementations for different data sources (Yahoo Finance, etc.).
"""

import os
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Dict, Any, List

import pandas as pd
import yfinance as yf

from ..utils.logger import get_logger
from ..utils.config import config

logger = get_logger(__name__)


class DataProvider(ABC):
    """Abstract base class for data providers."""
    
    @abstractmethod
    def fetch_ohlcv(
        self,
        ticker: str,
        start: str,
        end: str,
        interval: str = "1d"
    ) -> pd.DataFrame:
        """
        Fetch OHLCV data for a given ticker.
        
        Args:
            ticker: Stock ticker symbol
            start: Start date (YYYY-MM-DD)
            end: End date (YYYY-MM-DD)
            interval: Data interval (1d, 1h, etc.)
        
        Returns:
            DataFrame with OHLCV data
        """
        pass
    
    @abstractmethod
    def get_info(self, ticker: str) -> Dict[str, Any]:
        """
        Get fundamental information for a ticker.
        
        Args:
            ticker: Stock ticker symbol
        
        Returns:
            Dictionary with stock information
        """
        pass


class YFinanceProvider(DataProvider):
    """Yahoo Finance data provider implementation."""
    
    def __init__(self, cache_dir: Optional[str] = None) -> None:
        """
        Initialize the Yahoo Finance provider.
        
        Args:
            cache_dir: Directory for caching data (optional)
        """
        self.cache_dir = Path(cache_dir or config.data_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_enabled = config.cache_enabled
        self.cache_expiry = timedelta(hours=config.cache_expiry_hours)
        
    def _get_cache_path(self, ticker: str, start: str, end: str, interval: str) -> Path:
        """Generate cache file path for a query."""
        filename = f"{ticker}_{start}_{end}_{interval}.csv"
        return self.cache_dir / filename
    
    def _is_cache_valid(self, cache_path: Path) -> bool:
        """Check if cache file exists and is not expired."""
        if not cache_path.exists():
            return False
        
        mtime = datetime.fromtimestamp(cache_path.stat().st_mtime)
        return datetime.now() - mtime < self.cache_expiry
    
    def _load_from_cache(self, cache_path: Path) -> Optional[pd.DataFrame]:
        """Load data from cache file."""
        try:
            df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
            logger.debug(f"Loaded data from cache: {cache_path}")
            return df
        except Exception as e:
            logger.warning(f"Failed to load cache: {e}")
            return None
    
    def _save_to_cache(self, df: pd.DataFrame, cache_path: Path) -> None:
        """Save data to cache file."""
        try:
            df.to_csv(cache_path)
            logger.debug(f"Saved data to cache: {cache_path}")
        except Exception as e:
            logger.warning(f"Failed to save cache: {e}")
    
    def fetch_ohlcv(
        self,
        ticker: str,
        start: str,
        end: str,
        interval: str = "1d"
    ) -> pd.DataFrame:
        """
        Fetch OHLCV data from Yahoo Finance with caching.
        
        Args:
            ticker: Stock ticker symbol (e.g., 'AAPL', 'PETR4.SA')
            start: Start date (YYYY-MM-DD)
            end: End date (YYYY-MM-DD)
            interval: Data interval (1d, 1h, 5m, etc.)
        
        Returns:
            DataFrame with columns: Open, High, Low, Close, Adj Close, Volume
        
        Raises:
            ValueError: If ticker is invalid or no data available
        """
        cache_path = self._get_cache_path(ticker, start, end, interval)
        
        if self.cache_enabled and self._is_cache_valid(cache_path):
            cached_data = self._load_from_cache(cache_path)
            if cached_data is not None:
                return cached_data
        
        logger.info(f"Fetching data for {ticker} from {start} to {end}")
        
        try:
            stock = yf.Ticker(ticker)
            df = stock.history(start=start, end=end, interval=interval, auto_adjust=False)
            
            if df.empty:
                raise ValueError(f"No data available for ticker: {ticker}")
            
            df = df.rename(columns={
                "Stock Splits": "Splits",
                "Capital Gains": "CapGains"
            })
            
            expected_cols = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
            for col in expected_cols:
                if col not in df.columns:
                    if col == "Adj Close" and "Close" in df.columns:
                        df["Adj Close"] = df["Close"]
            
            if self.cache_enabled:
                self._save_to_cache(df, cache_path)
            
            logger.info(f"Successfully fetched {len(df)} rows for {ticker}")
            return df
            
        except Exception as e:
            logger.error(f"Error fetching data for {ticker}: {e}")
            raise ValueError(f"Failed to fetch data for {ticker}: {e}")
    
    def get_info(self, ticker: str) -> Dict[str, Any]:
        """
        Get fundamental information for a ticker from Yahoo Finance.
        
        Args:
            ticker: Stock ticker symbol
        
        Returns:
            Dictionary with stock information including:
            - longName, sector, industry
            - marketCap, trailingPE, forwardPE
            - dividendYield, beta, etc.
        """
        try:
            stock = yf.Ticker(ticker)
            info = stock.info
            
            relevant_fields = [
                "longName", "shortName", "symbol", "currency",
                "sector", "industry", "country",
                "marketCap", "enterpriseValue", "ebitda",
                "trailingPE", "forwardPE", "pegRatio",
                "priceToBook", "priceToSalesTrailing12Months",
                "dividendYield", "payoutRatio",
                "beta", "52WeekChange",
                "fiftyTwoWeekHigh", "fiftyTwoWeekLow",
                "fiftyDayAverage", "twoHundredDayAverage",
                "averageVolume", "averageVolume10days",
                "profitMargins", "operatingMargins", "grossMargins",
                "returnOnAssets", "returnOnEquity",
                "revenueGrowth", "earningsGrowth",
                "totalRevenue", "totalDebt", "totalCash",
                "debtToEquity", "currentRatio", "quickRatio",
                "longBusinessSummary"
            ]
            
            return {k: info.get(k) for k in relevant_fields if k in info}
            
        except Exception as e:
            logger.warning(f"Could not fetch info for {ticker}: {e}")
            return {"symbol": ticker, "error": str(e)}
    
    def fetch_benchmark(
        self,
        benchmark: str,
        start: str,
        end: str,
        interval: str = "1d"
    ) -> pd.DataFrame:
        """
        Fetch benchmark data for beta calculation.
        
        Args:
            benchmark: Benchmark ticker (e.g., '^BVSP', '^GSPC')
            start: Start date
            end: End date
            interval: Data interval
        
        Returns:
            DataFrame with benchmark OHLCV data
        """
        return self.fetch_ohlcv(benchmark, start, end, interval)
    
    def fetch_vix(self, start: str, end: str) -> Dict[str, Any]:
        """
        Fetch VIX (volatility index) data for macro context.
        
        Args:
            start: Start date
            end: End date
        
        Returns:
            Dictionary with VIX metrics
        """
        try:
            vix = yf.Ticker("^VIX")
            df = vix.history(start=start, end=end)
            
            if df.empty:
                return {"current": None, "avg_20d": None, "regime": "unknown"}
            
            current = float(df["Close"].iloc[-1])
            avg_20d = float(df["Close"].tail(20).mean())
            
            if current < 15:
                regime = "low_fear"
            elif current < 20:
                regime = "normal"
            elif current < 30:
                regime = "elevated"
            else:
                regime = "high_fear"
            
            return {
                "current": current,
                "avg_20d": avg_20d,
                "high_52w": float(df["High"].tail(252).max()) if len(df) >= 252 else float(df["High"].max()),
                "low_52w": float(df["Low"].tail(252).min()) if len(df) >= 252 else float(df["Low"].min()),
                "regime": regime,
                "change_1d": float(df["Close"].pct_change().iloc[-1]) if len(df) > 1 else 0
            }
        except Exception as e:
            logger.warning(f"Could not fetch VIX: {e}")
            return {"current": None, "avg_20d": None, "regime": "unknown", "error": str(e)}
    
    def compare_with_benchmark(
        self,
        ticker_df: pd.DataFrame,
        benchmark_df: pd.DataFrame
    ) -> Dict[str, Any]:
        """
        Compare ticker performance with a benchmark.
        
        Args:
            ticker_df: DataFrame with ticker data
            benchmark_df: DataFrame with benchmark data
        
        Returns:
            Dictionary with comparison metrics
        """
        try:
            price_col = "Adj Close" if "Adj Close" in ticker_df.columns else "Close"
            bench_price_col = "Adj Close" if "Adj Close" in benchmark_df.columns else "Close"
            
            ticker_returns = ticker_df[price_col].pct_change().dropna()
            bench_returns = benchmark_df[bench_price_col].pct_change().dropna()
            
            aligned = pd.DataFrame({
                "ticker": ticker_returns,
                "benchmark": bench_returns
            }).dropna()
            
            if len(aligned) < 20:
                return {"error": "Insufficient data for comparison"}
            
            ticker_total = (1 + aligned["ticker"]).prod() - 1
            bench_total = (1 + aligned["benchmark"]).prod() - 1
            
            ticker_vol = aligned["ticker"].std() * (252 ** 0.5)
            bench_vol = aligned["benchmark"].std() * (252 ** 0.5)
            
            correlation = aligned["ticker"].corr(aligned["benchmark"])
            
            periods = {
                "1m": 21,
                "3m": 63,
                "6m": 126,
                "1y": 252
            }
            
            period_returns = {}
            for period_name, days in periods.items():
                if len(aligned) >= days:
                    ticker_ret = (1 + aligned["ticker"].tail(days)).prod() - 1
                    bench_ret = (1 + aligned["benchmark"].tail(days)).prod() - 1
                    period_returns[period_name] = {
                        "ticker": float(ticker_ret),
                        "benchmark": float(bench_ret),
                        "outperformance": float(ticker_ret - bench_ret)
                    }
            
            return {
                "total_return": {
                    "ticker": float(ticker_total),
                    "benchmark": float(bench_total),
                    "outperformance": float(ticker_total - bench_total)
                },
                "volatility": {
                    "ticker": float(ticker_vol),
                    "benchmark": float(bench_vol)
                },
                "correlation": float(correlation),
                "period_returns": period_returns,
                "trading_days": len(aligned)
            }
        except Exception as e:
            logger.error(f"Comparison error: {e}")
            return {"error": str(e)}
    
    def get_company_profile(self, ticker: str) -> Dict[str, Any]:
        """
        Get detailed company profile information.
        
        Returns:
            Dictionary with company details including name, description,
            sector, industry, address, website, employees, and executives.
        """
        try:
            stock = yf.Ticker(ticker)
            info = stock.info
            
            officers = []
            if "companyOfficers" in info:
                for officer in info.get("companyOfficers", [])[:5]:
                    officers.append({
                        "name": officer.get("name", ""),
                        "title": officer.get("title", ""),
                        "age": officer.get("age"),
                        "totalPay": officer.get("totalPay")
                    })
            
            return {
                "name": info.get("longName") or info.get("shortName", ticker),
                "description": info.get("longBusinessSummary", ""),
                "sector": info.get("sector", ""),
                "industry": info.get("industry", ""),
                "country": info.get("country", ""),
                "city": info.get("city", ""),
                "state": info.get("state", ""),
                "address": info.get("address1", ""),
                "website": info.get("website", ""),
                "phone": info.get("phone", ""),
                "employees": info.get("fullTimeEmployees"),
                "officers": officers
            }
        except Exception as e:
            logger.warning(f"Could not fetch company profile for {ticker}: {e}")
            return {"name": ticker, "error": str(e)}
    
    def get_analyst_recommendations(self, ticker: str) -> Dict[str, Any]:
        """
        Get analyst recommendations and summary.
        
        Returns:
            Dictionary with recommendation summary and recent upgrades/downgrades.
        """
        try:
            stock = yf.Ticker(ticker)
            
            summary = {}
            try:
                rec_summary = stock.recommendations_summary
                if rec_summary is not None and not rec_summary.empty:
                    latest = rec_summary.iloc[0]
                    summary = {
                        "strongBuy": int(latest.get("strongBuy", 0)),
                        "buy": int(latest.get("buy", 0)),
                        "hold": int(latest.get("hold", 0)),
                        "sell": int(latest.get("sell", 0)),
                        "strongSell": int(latest.get("strongSell", 0))
                    }
            except:
                pass
            
            upgrades_downgrades = []
            try:
                ud = stock.upgrades_downgrades
                if ud is not None and not ud.empty:
                    recent = ud.head(10)
                    for idx, row in recent.iterrows():
                        upgrades_downgrades.append({
                            "date": str(idx.date()) if hasattr(idx, 'date') else str(idx),
                            "firm": row.get("Firm", ""),
                            "toGrade": row.get("ToGrade", ""),
                            "fromGrade": row.get("FromGrade", ""),
                            "action": row.get("Action", "")
                        })
            except:
                pass
            
            return {
                "summary": summary,
                "recentActions": upgrades_downgrades
            }
        except Exception as e:
            logger.warning(f"Could not fetch recommendations for {ticker}: {e}")
            return {"summary": {}, "recentActions": [], "error": str(e)}
    
    def get_price_targets(self, ticker: str) -> Dict[str, Any]:
        """
        Get analyst price targets.
        
        Returns:
            Dictionary with current, low, high, mean, and median price targets.
        """
        try:
            stock = yf.Ticker(ticker)
            targets = stock.analyst_price_targets
            
            if targets is None:
                return {}
            
            return {
                "current": targets.get("current"),
                "low": targets.get("low"),
                "high": targets.get("high"),
                "mean": targets.get("mean"),
                "median": targets.get("median")
            }
        except Exception as e:
            logger.warning(f"Could not fetch price targets for {ticker}: {e}")
            return {"error": str(e)}
    
    def get_earnings_data(self, ticker: str) -> Dict[str, Any]:
        """
        Get earnings dates and calendar.
        
        Returns:
            Dictionary with upcoming earnings dates and recent earnings history.
        """
        try:
            stock = yf.Ticker(ticker)
            
            earnings_dates = []
            try:
                ed = stock.earnings_dates
                if ed is not None and not ed.empty:
                    for idx, row in ed.head(4).iterrows():
                        earnings_dates.append({
                            "date": str(idx.date()) if hasattr(idx, 'date') else str(idx),
                            "epsEstimate": row.get("EPS Estimate"),
                            "epsActual": row.get("Reported EPS"),
                            "surprise": row.get("Surprise(%)")
                        })
            except:
                pass
            
            calendar = {}
            try:
                cal = stock.calendar
                if cal is not None:
                    if isinstance(cal, dict):
                        calendar = {
                            "earningsDate": str(cal.get("Earnings Date", [""])[0]) if cal.get("Earnings Date") else None,
                            "dividendDate": str(cal.get("Dividend Date", "")) if cal.get("Dividend Date") else None,
                            "exDividendDate": str(cal.get("Ex-Dividend Date", "")) if cal.get("Ex-Dividend Date") else None
                        }
            except:
                pass
            
            return {
                "upcomingDates": earnings_dates,
                "calendar": calendar
            }
        except Exception as e:
            logger.warning(f"Could not fetch earnings data for {ticker}: {e}")
            return {"upcomingDates": [], "calendar": {}, "error": str(e)}
    
    def get_news(self, ticker: str, limit: int = 5) -> List[Dict[str, Any]]:
        """
        Get recent financial news for the ticker.
        
        Returns:
            List of news articles with title, publisher, link, and timestamp.
        """
        try:
            stock = yf.Ticker(ticker)
            news = stock.news
            
            if not news:
                return []
            
            articles = []
            for item in news[:limit]:
                articles.append({
                    "title": item.get("title", ""),
                    "publisher": item.get("publisher", ""),
                    "link": item.get("link", ""),
                    "publishedAt": item.get("providerPublishTime"),
                    "type": item.get("type", "")
                })
            
            return articles
        except Exception as e:
            logger.warning(f"Could not fetch news for {ticker}: {e}")
            return []
