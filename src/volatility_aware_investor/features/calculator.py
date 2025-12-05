"""
Feature engineering calculator for market data.

Computes technical indicators, volatility metrics, and other features
used for regime detection and trading strategies.
"""

import numpy as np
import pandas as pd
from typing import Optional, Tuple

from ..utils.logger import get_logger
from ..utils.config import config

logger = get_logger(__name__)


class FeatureCalculator:
    """
    Calculate technical features from OHLCV data.
    
    Features include:
    - Returns (simple and log)
    - Volatilities (rolling 20/60/120 day)
    - ATR (Average True Range)
    - Moving Averages (50/200 day)
    - Momentum
    - Drawdown
    - Beta (relative to benchmark)
    - Volume metrics
    """
    
    def __init__(self, benchmark_returns: Optional[pd.Series] = None) -> None:
        """
        Initialize the feature calculator.
        
        Args:
            benchmark_returns: Series of benchmark returns for beta calculation
        """
        self.benchmark_returns = benchmark_returns
    
    def calculate_returns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate simple and log returns.
        
        Args:
            df: DataFrame with 'Adj Close' column
        
        Returns:
            DataFrame with added return columns
        """
        df = df.copy()
        price_col = "Adj Close" if "Adj Close" in df.columns else "Close"
        
        df["returns"] = df[price_col].pct_change()
        df["log_returns"] = np.log(df[price_col] / df[price_col].shift(1))
        
        return df
    
    def calculate_volatilities(
        self,
        df: pd.DataFrame,
        windows: Tuple[int, ...] = (20, 60, 120)
    ) -> pd.DataFrame:
        """
        Calculate rolling volatilities (annualized).
        
        Args:
            df: DataFrame with 'returns' column
            windows: Tuple of rolling window sizes
        
        Returns:
            DataFrame with volatility columns
        """
        df = df.copy()
        
        if "returns" not in df.columns:
            df = self.calculate_returns(df)
        
        for window in windows:
            col_name = f"volatility_{window}d"
            df[col_name] = df["returns"].rolling(window=window).std() * np.sqrt(252)
        
        return df
    
    def calculate_atr(self, df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
        """
        Calculate Average True Range (ATR).
        
        Args:
            df: DataFrame with High, Low, Close columns
            period: ATR period (default 14)
        
        Returns:
            DataFrame with ATR column
        """
        df = df.copy()
        
        high = df["High"]
        low = df["Low"]
        close = df["Close"].shift(1)
        
        tr1 = high - low
        tr2 = abs(high - close)
        tr3 = abs(low - close)
        
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        df["atr"] = true_range.rolling(window=period).mean()
        df["atr_pct"] = df["atr"] / df["Close"] * 100
        
        return df
    
    def calculate_moving_averages(
        self,
        df: pd.DataFrame,
        periods: Tuple[int, ...] = (50, 200)
    ) -> pd.DataFrame:
        """
        Calculate simple moving averages.
        
        Args:
            df: DataFrame with price columns
            periods: Tuple of MA periods
        
        Returns:
            DataFrame with MA columns
        """
        df = df.copy()
        price_col = "Adj Close" if "Adj Close" in df.columns else "Close"
        
        for period in periods:
            df[f"sma_{period}"] = df[price_col].rolling(window=period).mean()
        
        if 50 in periods and 200 in periods:
            df["ma_cross"] = (df["sma_50"] > df["sma_200"]).astype(int)
            df["ma_distance"] = (df[price_col] - df["sma_200"]) / df["sma_200"] * 100
        
        return df
    
    def calculate_momentum(self, df: pd.DataFrame, period: int = 21) -> pd.DataFrame:
        """
        Calculate momentum indicator.
        
        Args:
            df: DataFrame with price columns
            period: Momentum lookback period
        
        Returns:
            DataFrame with momentum column
        """
        df = df.copy()
        price_col = "Adj Close" if "Adj Close" in df.columns else "Close"
        
        df["momentum"] = df[price_col].pct_change(periods=period)
        df["momentum_score"] = df["momentum"].rolling(window=5).mean()
        
        rsi_delta = df[price_col].diff()
        gain = (rsi_delta.where(rsi_delta > 0, 0)).rolling(window=14).mean()
        loss = (-rsi_delta.where(rsi_delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df["rsi"] = 100 - (100 / (1 + rs))
        
        return df
    
    def calculate_drawdown(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate drawdown metrics.
        
        Args:
            df: DataFrame with price columns
        
        Returns:
            DataFrame with drawdown columns
        """
        df = df.copy()
        price_col = "Adj Close" if "Adj Close" in df.columns else "Close"
        
        rolling_max = df[price_col].cummax()
        df["drawdown"] = (df[price_col] - rolling_max) / rolling_max
        df["drawdown_pct"] = df["drawdown"] * 100
        
        return df
    
    def calculate_beta(
        self,
        df: pd.DataFrame,
        benchmark_returns: Optional[pd.Series] = None,
        window: int = 252
    ) -> pd.DataFrame:
        """
        Calculate rolling beta relative to benchmark.
        
        Args:
            df: DataFrame with returns column
            benchmark_returns: Benchmark return series
            window: Rolling window for beta calculation
        
        Returns:
            DataFrame with beta column
        """
        df = df.copy()
        
        bench_ret = benchmark_returns if benchmark_returns is not None else self.benchmark_returns
        
        if bench_ret is None:
            df["beta"] = np.nan
            logger.warning("No benchmark returns provided, beta set to NaN")
            return df
        
        if "returns" not in df.columns:
            df = self.calculate_returns(df)
        
        aligned = pd.DataFrame({
            "stock": df["returns"],
            "benchmark": bench_ret
        }).dropna()
        
        if len(aligned) < window:
            df["beta"] = np.nan
            return df
        
        cov = aligned["stock"].rolling(window=window).cov(aligned["benchmark"])
        var = aligned["benchmark"].rolling(window=window).var()
        beta = cov / var
        
        df["beta"] = beta.reindex(df.index)
        
        return df
    
    def calculate_volume_metrics(self, df: pd.DataFrame, periods: Tuple[int, ...] = (20, 50)) -> pd.DataFrame:
        """
        Calculate volume-based metrics.
        
        Args:
            df: DataFrame with Volume column
            periods: Tuple of averaging periods
        
        Returns:
            DataFrame with volume metric columns
        """
        df = df.copy()
        
        for period in periods:
            df[f"volume_avg_{period}d"] = df["Volume"].rolling(window=period).mean()
        
        if 20 in periods:
            df["volume_ratio"] = df["Volume"] / df["volume_avg_20d"]
        
        price_col = "Adj Close" if "Adj Close" in df.columns else "Close"
        if 20 in periods:
            df["dollar_volume"] = df[price_col] * df["Volume"]
            df["dollar_volume_avg"] = df["dollar_volume"].rolling(window=20).mean()
        
        return df
    
    def calculate_all_features(
        self,
        df: pd.DataFrame,
        benchmark_returns: Optional[pd.Series] = None
    ) -> pd.DataFrame:
        """
        Calculate all features for the dataset.
        
        Args:
            df: Raw OHLCV DataFrame
            benchmark_returns: Optional benchmark returns for beta
        
        Returns:
            DataFrame with all calculated features
        """
        logger.info("Calculating all features...")
        
        df = self.calculate_returns(df)
        df = self.calculate_volatilities(df)
        df = self.calculate_atr(df)
        df = self.calculate_moving_averages(df)
        df = self.calculate_momentum(df)
        df = self.calculate_drawdown(df)
        df = self.calculate_beta(df, benchmark_returns)
        df = self.calculate_volume_metrics(df)
        
        logger.info(f"Calculated {len(df.columns)} features")
        
        return df
    
    def get_regime_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract features used for regime detection.
        
        Args:
            df: DataFrame with all features
        
        Returns:
            DataFrame with regime detection features only
        """
        regime_cols = [
            "returns", "volatility_20d", "volatility_60d",
            "momentum", "rsi", "drawdown"
        ]
        
        available_cols = [c for c in regime_cols if c in df.columns]
        
        return df[available_cols].dropna()
