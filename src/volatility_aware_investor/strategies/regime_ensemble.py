"""
Regime-Aware Ensemble Strategy.

Switches between different sub-strategies based on detected market regime:
- Low volatility: Mean reversion strategy
- High volatility: Risk-off / reduced exposure
- Trending: Momentum strategy
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict

from .base import BaseStrategy, Signal
from .momentum import MomentumVolatilityStrategy
from ..regime.detector import RegimeDetector
from ..utils.logger import get_logger

logger = get_logger(__name__)


class MeanReversionStrategy(BaseStrategy):
    """Simple mean reversion strategy for low-volatility regimes."""
    
    def __init__(
        self,
        lookback: int = 20,
        entry_zscore: float = 1.5,
        exit_zscore: float = 0.5
    ) -> None:
        super().__init__("Mean Reversion")
        self.lookback = lookback
        self.entry_zscore = entry_zscore
        self.exit_zscore = exit_zscore
    
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """Generate mean reversion signals based on z-score."""
        signals = pd.Series(0, index=df.index, name="signal")
        
        price_col = "Adj Close" if "Adj Close" in df.columns else "Close"
        
        if price_col not in df.columns:
            return signals
        
        price = df[price_col]
        ma = price.rolling(window=self.lookback).mean()
        std = price.rolling(window=self.lookback).std()
        zscore = (price - ma) / std
        
        signals[zscore < -self.entry_zscore] = 1
        signals[zscore > self.entry_zscore] = -1
        
        return signals
    
    def calculate_position_sizes(self, df: pd.DataFrame, signals: pd.Series) -> pd.Series:
        """Calculate position sizes (fixed for mean reversion)."""
        return signals.astype(float) * 0.5


class RiskOffStrategy(BaseStrategy):
    """Risk-off strategy for high-volatility regimes."""
    
    def __init__(self, max_exposure: float = 0.25) -> None:
        super().__init__("Risk Off")
        self.max_exposure = max_exposure
    
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """Generate conservative signals during high volatility."""
        signals = pd.Series(0, index=df.index, name="signal")
        
        if "momentum" in df.columns:
            strong_momentum = df["momentum"].abs() > 0.05
            signals[strong_momentum & (df["momentum"] > 0)] = 1
            signals[strong_momentum & (df["momentum"] < 0)] = -1
        
        return signals
    
    def calculate_position_sizes(self, df: pd.DataFrame, signals: pd.Series) -> pd.Series:
        """Calculate reduced position sizes."""
        return signals.astype(float) * self.max_exposure


class RegimeEnsembleStrategy(BaseStrategy):
    """
    Ensemble strategy that adapts to market regimes.
    
    Uses different sub-strategies based on detected regime:
    - Regime 0 (Low Vol): Mean reversion
    - Regime 1 (High Vol): Risk-off with reduced exposure
    - Regime 2 (Trending): Momentum following
    """
    
    def __init__(
        self,
        regime_detector: Optional[RegimeDetector] = None,
        momentum_params: Optional[Dict] = None,
        mean_reversion_params: Optional[Dict] = None
    ) -> None:
        """
        Initialize the regime ensemble strategy.
        
        Args:
            regime_detector: Pre-fitted regime detector
            momentum_params: Parameters for momentum strategy
            mean_reversion_params: Parameters for mean reversion strategy
        """
        super().__init__("Regime-Aware Ensemble")
        
        self.regime_detector = regime_detector or RegimeDetector()
        self._detector_fitted = regime_detector is not None
        
        momentum_params = momentum_params or {}
        mean_reversion_params = mean_reversion_params or {}
        
        self.strategies = {
            0: MeanReversionStrategy(**mean_reversion_params),
            1: RiskOffStrategy(max_exposure=0.25),
            2: MomentumVolatilityStrategy(**momentum_params)
        }
        
        self._current_regimes: Optional[pd.Series] = None
    
    def fit_regime_detector(self, df: pd.DataFrame) -> None:
        """
        Fit the regime detector on historical data.
        
        Args:
            df: DataFrame with features
        """
        self.regime_detector.fit(df)
        self._detector_fitted = True
        logger.info("Regime detector fitted")
    
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """
        Generate signals based on current regime.
        
        Args:
            df: DataFrame with features
        
        Returns:
            Series with signals
        """
        if not self._detector_fitted:
            self.fit_regime_detector(df)
        
        self._current_regimes = self.regime_detector.predict(df)
        
        signals = pd.Series(0, index=df.index, name="signal")
        
        for regime, strategy in self.strategies.items():
            mask = (self._current_regimes == regime).reindex(df.index, fill_value=False)
            
            if mask.any():
                regime_df = df.loc[mask]
                regime_signals = strategy.generate_signals(regime_df)
                signals.loc[mask] = regime_signals
        
        return signals
    
    def calculate_position_sizes(self, df: pd.DataFrame, signals: pd.Series) -> pd.Series:
        """
        Calculate position sizes based on regime-specific strategies.
        
        Args:
            df: DataFrame with features
            signals: Trading signals
        
        Returns:
            Series with position sizes
        """
        if self._current_regimes is None:
            self._current_regimes = self.regime_detector.predict(df)
        
        positions = pd.Series(0.0, index=df.index, name="position")
        
        for regime, strategy in self.strategies.items():
            mask = (self._current_regimes == regime).reindex(df.index, fill_value=False)
            
            if mask.any():
                regime_df = df.loc[mask]
                regime_signals = signals.loc[mask]
                regime_positions = strategy.calculate_position_sizes(regime_df, regime_signals)
                positions.loc[mask] = regime_positions
        
        return positions
    
    def get_regime_allocation(self) -> Dict[str, float]:
        """
        Get the current regime allocation statistics.
        
        Returns:
            Dictionary with regime percentages
        """
        if self._current_regimes is None:
            return {}
        
        total = len(self._current_regimes)
        return {
            RegimeDetector.REGIME_NAMES.get(i, f"regime_{i}"): (self._current_regimes == i).sum() / total * 100
            for i in range(self.regime_detector.n_regimes)
        }
    
    def _get_rationale(self, df: pd.DataFrame, signal: Signal) -> str:
        """Generate rationale including regime information."""
        if self._current_regimes is None or df.empty:
            return "Insufficient data"
        
        current_regime = self._current_regimes.iloc[-1]
        regime_name = RegimeDetector.REGIME_NAMES.get(current_regime, f"regime_{current_regime}")
        strategy = self.strategies[current_regime]
        
        base_rationale = strategy._get_rationale(df, signal)
        
        return f"Regime: {regime_name.replace('_', ' ').title()} | {base_rationale}"
