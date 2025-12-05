"""
Momentum + Volatility Targeting Strategy.

Generates long/short/flat signals based on momentum and RSI,
with position sizing adjusted by volatility targeting.
"""

import numpy as np
import pandas as pd
from typing import Optional

from .base import BaseStrategy, Signal
from ..utils.config import config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class MomentumVolatilityStrategy(BaseStrategy):
    """
    Momentum strategy with volatility-based position sizing.
    
    Signal Generation:
    - Long: Momentum > threshold AND RSI < overbought
    - Short: Momentum < -threshold AND RSI > oversold
    - Flat: Otherwise
    
    Position Sizing:
    - Target volatility / Realized volatility
    - Capped at max_position_size
    """
    
    def __init__(
        self,
        momentum_threshold: float = 0.02,
        rsi_overbought: float = 70,
        rsi_oversold: float = 30,
        volatility_target: Optional[float] = None,
        max_position: float = 1.0,
        lookback: int = 21
    ) -> None:
        """
        Initialize the momentum volatility strategy.
        
        Args:
            momentum_threshold: Minimum momentum for signal
            rsi_overbought: RSI level for overbought condition
            rsi_oversold: RSI level for oversold condition
            volatility_target: Target annualized volatility
            max_position: Maximum position size (0-1)
            lookback: Lookback period for momentum
        """
        super().__init__("Momentum + Volatility Targeting")
        
        self.momentum_threshold = momentum_threshold
        self.rsi_overbought = rsi_overbought
        self.rsi_oversold = rsi_oversold
        self.volatility_target = volatility_target or config.volatility_target
        self.max_position = max_position
        self.lookback = lookback
    
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """
        Generate momentum-based trading signals.
        
        Args:
            df: DataFrame with momentum and RSI features
        
        Returns:
            Series with signals (-1, 0, 1)
        """
        signals = pd.Series(0, index=df.index, name="signal")
        
        if "momentum" not in df.columns or "rsi" not in df.columns:
            logger.warning("Missing momentum or RSI features, returning flat signals")
            return signals
        
        momentum = df["momentum"]
        rsi = df["rsi"]
        
        long_condition = (momentum > self.momentum_threshold) & (rsi < self.rsi_overbought)
        short_condition = (momentum < -self.momentum_threshold) & (rsi > self.rsi_oversold)
        
        signals[long_condition] = 1
        signals[short_condition] = -1
        
        if "sma_50" in df.columns and "sma_200" in df.columns:
            trend_filter = df["sma_50"] > df["sma_200"]
            signals[~trend_filter & (signals == 1)] = 0
            signals[trend_filter & (signals == -1)] = 0
        
        logger.debug(f"Generated signals: {(signals == 1).sum()} long, {(signals == -1).sum()} short")
        
        return signals
    
    def calculate_position_sizes(self, df: pd.DataFrame, signals: pd.Series) -> pd.Series:
        """
        Calculate volatility-adjusted position sizes.
        
        Args:
            df: DataFrame with volatility features
            signals: Trading signals series
        
        Returns:
            Series with position sizes (-max_position to max_position)
        """
        positions = pd.Series(0.0, index=df.index, name="position")
        
        vol_col = "volatility_20d" if "volatility_20d" in df.columns else None
        
        if vol_col is None:
            logger.warning("No volatility column found, using raw signals as positions")
            return signals.astype(float) * self.max_position
        
        volatility = df[vol_col]
        
        vol_scalar = self.volatility_target / volatility
        vol_scalar = vol_scalar.clip(lower=0.1, upper=2.0)
        
        positions = signals * vol_scalar * self.max_position
        positions = positions.clip(lower=-self.max_position, upper=self.max_position)
        
        return positions
    
    def _get_rationale(self, df: pd.DataFrame, signal: Signal) -> str:
        """Generate detailed rationale for the signal."""
        if df.empty:
            return "Insufficient data for analysis"
        
        last = df.iloc[-1]
        
        parts = [f"Momentum: {last.get('momentum', 0)*100:.1f}%"]
        
        if "rsi" in df.columns:
            parts.append(f"RSI: {last['rsi']:.1f}")
        
        if "volatility_20d" in df.columns:
            parts.append(f"Vol(20d): {last['volatility_20d']*100:.1f}%")
        
        if "sma_50" in df.columns and "sma_200" in df.columns:
            trend = "Bullish" if last["sma_50"] > last["sma_200"] else "Bearish"
            parts.append(f"Trend: {trend}")
        
        return f"{signal.name} - " + ", ".join(parts)
