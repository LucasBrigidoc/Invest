"""
Base strategy interface and signal definitions.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import pandas as pd


class Signal(Enum):
    """Trading signal enumeration."""
    LONG = 1
    SHORT = -1
    FLAT = 0


@dataclass
class PositionRecommendation:
    """Position sizing and risk management recommendation."""
    signal: Signal
    position_size: float
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    stop_distance_pct: Optional[float] = None
    target_distance_pct: Optional[float] = None
    confidence: float = 0.5
    rationale: str = ""


class BaseStrategy(ABC):
    """Abstract base class for trading strategies."""
    
    def __init__(self, name: str) -> None:
        """
        Initialize the strategy.
        
        Args:
            name: Strategy name
        """
        self.name = name
    
    @abstractmethod
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """
        Generate trading signals for the given data.
        
        Args:
            df: DataFrame with price and feature data
        
        Returns:
            Series with signal values (-1, 0, 1)
        """
        pass
    
    @abstractmethod
    def calculate_position_sizes(self, df: pd.DataFrame, signals: pd.Series) -> pd.Series:
        """
        Calculate position sizes based on signals and risk management.
        
        Args:
            df: DataFrame with price and feature data
            signals: Series with trading signals
        
        Returns:
            Series with position sizes (-1 to 1)
        """
        pass
    
    def get_recommendation(
        self,
        df: pd.DataFrame,
        current_price: float
    ) -> PositionRecommendation:
        """
        Get current position recommendation.
        
        Args:
            df: DataFrame with price and feature data
            current_price: Current stock price
        
        Returns:
            PositionRecommendation object
        """
        signals = self.generate_signals(df)
        positions = self.calculate_position_sizes(df, signals)
        
        current_signal = Signal(int(signals.iloc[-1]))
        current_position = positions.iloc[-1]
        
        atr = df["atr"].iloc[-1] if "atr" in df.columns else current_price * 0.02
        
        stop_distance = 2 * atr
        target_distance = 3 * atr
        
        if current_signal == Signal.LONG:
            stop_loss = current_price - stop_distance
            take_profit = current_price + target_distance
        elif current_signal == Signal.SHORT:
            stop_loss = current_price + stop_distance
            take_profit = current_price - target_distance
        else:
            stop_loss = None
            take_profit = None
        
        return PositionRecommendation(
            signal=current_signal,
            position_size=abs(current_position),
            stop_loss=stop_loss,
            take_profit=take_profit,
            stop_distance_pct=stop_distance / current_price * 100 if current_signal != Signal.FLAT else None,
            target_distance_pct=target_distance / current_price * 100 if current_signal != Signal.FLAT else None,
            confidence=min(abs(current_position) + 0.3, 1.0),
            rationale=self._get_rationale(df, current_signal)
        )
    
    def _get_rationale(self, df: pd.DataFrame, signal: Signal) -> str:
        """Generate rationale for the signal."""
        return f"{self.name} strategy generated {signal.name} signal"
