"""
Tests for strategies module.
"""

import pytest
import pandas as pd
import numpy as np

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from volatility_aware_investor.strategies.base import Signal, PositionRecommendation
from volatility_aware_investor.strategies.momentum import MomentumVolatilityStrategy
from volatility_aware_investor.strategies.regime_ensemble import RegimeEnsembleStrategy
from volatility_aware_investor.features.calculator import FeatureCalculator


class TestSignal:
    """Tests for Signal enum."""
    
    def test_signal_values(self):
        """Test signal enum values."""
        assert Signal.LONG.value == 1
        assert Signal.SHORT.value == -1
        assert Signal.FLAT.value == 0


class TestMomentumVolatilityStrategy:
    """Tests for MomentumVolatilityStrategy."""
    
    @pytest.fixture
    def sample_data_with_features(self):
        """Create sample data with calculated features."""
        np.random.seed(42)
        dates = pd.date_range(start="2023-01-01", periods=300, freq="D")
        
        base_price = 100
        returns = np.random.randn(300) * 0.02
        prices = base_price * np.cumprod(1 + returns)
        
        df = pd.DataFrame({
            "Open": prices * (1 + np.random.randn(300) * 0.005),
            "High": prices * (1 + np.abs(np.random.randn(300) * 0.01)),
            "Low": prices * (1 - np.abs(np.random.randn(300) * 0.01)),
            "Close": prices,
            "Adj Close": prices,
            "Volume": np.random.randint(1000000, 10000000, 300)
        }, index=dates)
        
        calculator = FeatureCalculator()
        return calculator.calculate_all_features(df)
    
    @pytest.fixture
    def strategy(self):
        """Create a MomentumVolatilityStrategy instance."""
        return MomentumVolatilityStrategy()
    
    def test_generate_signals(self, strategy, sample_data_with_features):
        """Test signal generation."""
        signals = strategy.generate_signals(sample_data_with_features)
        
        assert isinstance(signals, pd.Series)
        assert signals.name == "signal"
        assert set(signals.unique()).issubset({-1, 0, 1})
    
    def test_calculate_position_sizes(self, strategy, sample_data_with_features):
        """Test position size calculation."""
        signals = strategy.generate_signals(sample_data_with_features)
        positions = strategy.calculate_position_sizes(sample_data_with_features, signals)
        
        assert isinstance(positions, pd.Series)
        valid_positions = positions.dropna()
        assert (valid_positions.abs() <= 1).all()
    
    def test_get_recommendation(self, strategy, sample_data_with_features):
        """Test getting position recommendation."""
        current_price = sample_data_with_features["Adj Close"].iloc[-1]
        recommendation = strategy.get_recommendation(sample_data_with_features, current_price)
        
        assert isinstance(recommendation, PositionRecommendation)
        assert isinstance(recommendation.signal, Signal)
        assert 0 <= recommendation.position_size <= 1
        assert 0 <= recommendation.confidence <= 1


class TestRegimeEnsembleStrategy:
    """Tests for RegimeEnsembleStrategy."""
    
    @pytest.fixture
    def sample_data_with_features(self):
        """Create sample data with calculated features."""
        np.random.seed(42)
        dates = pd.date_range(start="2023-01-01", periods=300, freq="D")
        
        base_price = 100
        returns = np.random.randn(300) * 0.02
        prices = base_price * np.cumprod(1 + returns)
        
        df = pd.DataFrame({
            "Open": prices * (1 + np.random.randn(300) * 0.005),
            "High": prices * (1 + np.abs(np.random.randn(300) * 0.01)),
            "Low": prices * (1 - np.abs(np.random.randn(300) * 0.01)),
            "Close": prices,
            "Adj Close": prices,
            "Volume": np.random.randint(1000000, 10000000, 300)
        }, index=dates)
        
        calculator = FeatureCalculator()
        return calculator.calculate_all_features(df)
    
    @pytest.fixture
    def strategy(self):
        """Create a RegimeEnsembleStrategy instance."""
        return RegimeEnsembleStrategy()
    
    def test_generate_signals(self, strategy, sample_data_with_features):
        """Test signal generation with regime detection."""
        signals = strategy.generate_signals(sample_data_with_features)
        
        assert isinstance(signals, pd.Series)
        assert set(signals.unique()).issubset({-1, 0, 1})
    
    def test_fit_regime_detector(self, strategy, sample_data_with_features):
        """Test fitting the regime detector."""
        strategy.fit_regime_detector(sample_data_with_features)
        
        assert strategy._detector_fitted
    
    def test_get_regime_allocation(self, strategy, sample_data_with_features):
        """Test getting regime allocation statistics."""
        strategy.generate_signals(sample_data_with_features)
        
        allocation = strategy.get_regime_allocation()
        
        assert isinstance(allocation, dict)
        assert sum(allocation.values()) == pytest.approx(100, rel=0.1)
