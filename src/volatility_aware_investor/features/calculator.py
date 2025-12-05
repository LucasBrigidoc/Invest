"""
Feature engineering calculator for market data.

Computes technical indicators, volatility metrics, and other features
used for regime detection and trading strategies.
"""

import numpy as np
import pandas as pd
from typing import Optional, Tuple, Dict, Any
from scipy import stats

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
    - Advanced risk metrics (VaR, Sharpe, Alpha)
    - Support/Resistance levels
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
    
    def calculate_advanced_risk_metrics(
        self,
        df: pd.DataFrame,
        benchmark_returns: Optional[pd.Series] = None,
        risk_free_rate: float = 0.05
    ) -> pd.DataFrame:
        """
        Calculate advanced risk metrics: VaR, CVaR, Sharpe, Sortino, Alpha.
        
        Args:
            df: DataFrame with returns column
            benchmark_returns: Benchmark returns for alpha calculation
            risk_free_rate: Annual risk-free rate (default 5%)
        
        Returns:
            DataFrame with advanced risk metrics
        """
        df = df.copy()
        
        if "returns" not in df.columns:
            df = self.calculate_returns(df)
        
        daily_rf = risk_free_rate / 252
        
        df["var_95"] = df["returns"].rolling(window=252).apply(
            lambda x: np.percentile(x.dropna(), 5) if len(x.dropna()) > 20 else np.nan
        )
        df["var_99"] = df["returns"].rolling(window=252).apply(
            lambda x: np.percentile(x.dropna(), 1) if len(x.dropna()) > 20 else np.nan
        )
        
        def cvar(returns, percentile=5):
            if len(returns.dropna()) < 20:
                return np.nan
            var = np.percentile(returns.dropna(), percentile)
            return returns[returns <= var].mean()
        
        df["cvar_95"] = df["returns"].rolling(window=252).apply(
            lambda x: cvar(x, 5)
        )
        
        excess_returns = df["returns"] - daily_rf
        df["sharpe_ratio"] = (
            excess_returns.rolling(window=252).mean() /
            df["returns"].rolling(window=252).std()
        ) * np.sqrt(252)
        
        downside_returns = df["returns"].copy()
        downside_returns[downside_returns > 0] = 0
        downside_std = downside_returns.rolling(window=252).std() * np.sqrt(252)
        df["sortino_ratio"] = (
            excess_returns.rolling(window=252).mean() * 252 / downside_std
        )
        
        bench_ret = benchmark_returns if benchmark_returns is not None else self.benchmark_returns
        if bench_ret is not None:
            aligned = pd.DataFrame({
                "stock": df["returns"],
                "benchmark": bench_ret
            }).dropna()
            
            if len(aligned) >= 252:
                def calc_alpha(window_data):
                    if len(window_data) < 60:
                        return np.nan
                    stock_ret = window_data["stock"].values
                    bench_ret_vals = window_data["benchmark"].values
                    
                    try:
                        slope, intercept, _, _, _ = stats.linregress(bench_ret_vals, stock_ret)
                        return intercept * 252
                    except:
                        return np.nan
                
                alpha_values = []
                for i in range(len(aligned)):
                    if i < 252:
                        alpha_values.append(np.nan)
                    else:
                        window = aligned.iloc[i-252:i]
                        alpha_values.append(calc_alpha(window))
                
                alpha_series = pd.Series(alpha_values, index=aligned.index)
                df["alpha"] = alpha_series.reindex(df.index)
            else:
                df["alpha"] = np.nan
        else:
            df["alpha"] = np.nan
        
        return df
    
    def calculate_support_resistance(self, df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
        """
        Calculate support and resistance levels.
        
        Args:
            df: DataFrame with High, Low, Close columns
            window: Lookback window for pivot points
        
        Returns:
            DataFrame with support/resistance levels
        """
        df = df.copy()
        
        df["pivot"] = (df["High"] + df["Low"] + df["Close"]) / 3
        df["resistance_1"] = 2 * df["pivot"] - df["Low"].rolling(window=window).min()
        df["support_1"] = 2 * df["pivot"] - df["High"].rolling(window=window).max()
        df["resistance_2"] = df["pivot"] + (df["High"].rolling(window=window).max() - df["Low"].rolling(window=window).min())
        df["support_2"] = df["pivot"] - (df["High"].rolling(window=window).max() - df["Low"].rolling(window=window).min())
        
        df["52w_high"] = df["High"].rolling(window=252).max()
        df["52w_low"] = df["Low"].rolling(window=252).min()
        
        price_col = "Adj Close" if "Adj Close" in df.columns else "Close"
        df["distance_to_52w_high"] = (df["52w_high"] - df[price_col]) / df[price_col] * 100
        df["distance_to_52w_low"] = (df[price_col] - df["52w_low"]) / df[price_col] * 100
        
        return df
    
    def calculate_bollinger_bands(self, df: pd.DataFrame, window: int = 20, num_std: float = 2.0) -> pd.DataFrame:
        """
        Calculate Bollinger Bands.
        
        Args:
            df: DataFrame with price data
            window: Moving average window
            num_std: Number of standard deviations
        
        Returns:
            DataFrame with Bollinger Band columns
        """
        df = df.copy()
        price_col = "Adj Close" if "Adj Close" in df.columns else "Close"
        
        df["bb_middle"] = df[price_col].rolling(window=window).mean()
        rolling_std = df[price_col].rolling(window=window).std()
        df["bb_upper"] = df["bb_middle"] + (rolling_std * num_std)
        df["bb_lower"] = df["bb_middle"] - (rolling_std * num_std)
        df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / df["bb_middle"] * 100
        df["bb_position"] = (df[price_col] - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"])
        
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
        benchmark_returns: Optional[pd.Series] = None,
        include_advanced: bool = True
    ) -> pd.DataFrame:
        """
        Calculate all features for the dataset.
        
        Args:
            df: Raw OHLCV DataFrame
            benchmark_returns: Optional benchmark returns for beta
            include_advanced: Include advanced risk metrics (slower)
        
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
        df = self.calculate_bollinger_bands(df)
        df = self.calculate_support_resistance(df)
        
        if include_advanced:
            df = self.calculate_advanced_risk_metrics(df, benchmark_returns)
        
        logger.info(f"Calculated {len(df.columns)} features")
        
        return df
    
    def get_signal_rationale(self, df: pd.DataFrame, signal: str) -> Dict[str, Any]:
        """
        Generate rationale for a trading signal.
        
        Args:
            df: DataFrame with all features
            signal: Current signal (LONG, SHORT, NEUTRAL)
        
        Returns:
            Dictionary with signal rationale
        """
        last = df.iloc[-1]
        price_col = "Adj Close" if "Adj Close" in df.columns else "Close"
        current_price = last[price_col]
        
        reasons = []
        score = 0
        
        if last.get("rsi", 50) < 30:
            reasons.append("RSI indica sobrevenda (< 30)")
            score += 1
        elif last.get("rsi", 50) > 70:
            reasons.append("RSI indica sobrecompra (> 70)")
            score -= 1
        
        sma_50 = last.get("sma_50", 0)
        sma_200 = last.get("sma_200", 0)
        if sma_50 > 0 and sma_200 > 0:
            if current_price > sma_50 > sma_200:
                reasons.append("Preco acima das medias moveis (tendencia de alta)")
                score += 1
            elif current_price < sma_50 < sma_200:
                reasons.append("Preco abaixo das medias moveis (tendencia de baixa)")
                score -= 1
        
        momentum = last.get("momentum", 0)
        if momentum > 0.05:
            reasons.append(f"Momentum positivo forte ({momentum*100:.1f}%)")
            score += 1
        elif momentum < -0.05:
            reasons.append(f"Momentum negativo forte ({momentum*100:.1f}%)")
            score -= 1
        
        vol = last.get("volatility_20d", 0)
        if vol > 0.4:
            reasons.append("Alta volatilidade - maior risco")
        elif vol < 0.15:
            reasons.append("Baixa volatilidade - menor risco")
        
        bb_pos = last.get("bb_position", 0.5)
        if bb_pos < 0:
            reasons.append("Preco abaixo da banda inferior de Bollinger")
            score += 1
        elif bb_pos > 1:
            reasons.append("Preco acima da banda superior de Bollinger")
            score -= 1
        
        drawdown = last.get("drawdown", 0)
        if drawdown < -0.2:
            reasons.append(f"Drawdown significativo ({drawdown*100:.1f}%)")
        
        return {
            "signal": signal,
            "reasons": reasons,
            "score": score,
            "support_1": float(last.get("support_1", 0)),
            "resistance_1": float(last.get("resistance_1", 0)),
            "support_2": float(last.get("support_2", 0)),
            "resistance_2": float(last.get("resistance_2", 0)),
            "52w_high": float(last.get("52w_high", 0)),
            "52w_low": float(last.get("52w_low", 0)),
            "distance_to_52w_high": float(last.get("distance_to_52w_high", 0)),
            "distance_to_52w_low": float(last.get("distance_to_52w_low", 0))
        }
    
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
