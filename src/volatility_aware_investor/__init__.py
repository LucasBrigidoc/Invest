"""
VolatilityAwareInvestor - A comprehensive quantitative trading system.

This package provides tools for analyzing stocks in volatile markets,
generating trading signals, backtesting strategies, and producing
automated investment reports.
"""

__version__ = "1.0.0"
__author__ = "VolatilityAwareInvestor Team"

from .data.provider import DataProvider, YFinanceProvider
from .features.calculator import FeatureCalculator
from .regime.detector import RegimeDetector
from .strategies.momentum import MomentumVolatilityStrategy
from .strategies.regime_ensemble import RegimeEnsembleStrategy
from .backtest.engine import BacktestEngine
from .report.generator import ReportGenerator

__all__ = [
    "DataProvider",
    "YFinanceProvider", 
    "FeatureCalculator",
    "RegimeDetector",
    "MomentumVolatilityStrategy",
    "RegimeEnsembleStrategy",
    "BacktestEngine",
    "ReportGenerator",
]
