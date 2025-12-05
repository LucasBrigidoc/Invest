"""
Tests for features module.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from volatility_aware_investor.features.calculator import FeatureCalculator


class TestFeatureCalculator:
    """Tests for FeatureCalculator."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample OHLCV data for testing."""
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
        
        return df
    
    @pytest.fixture
    def calculator(self):
        """Create a FeatureCalculator instance."""
        return FeatureCalculator()
    
    def test_calculate_returns(self, calculator, sample_data):
        """Test returns calculation."""
        df = calculator.calculate_returns(sample_data)
        
        assert "returns" in df.columns
        assert "log_returns" in df.columns
        assert df["returns"].iloc[1:].notna().all()
    
    def test_calculate_volatilities(self, calculator, sample_data):
        """Test volatility calculation."""
        df = calculator.calculate_returns(sample_data)
        df = calculator.calculate_volatilities(df)
        
        assert "volatility_20d" in df.columns
        assert "volatility_60d" in df.columns
        assert "volatility_120d" in df.columns
        
        assert df["volatility_20d"].iloc[25:].notna().all()
    
    def test_calculate_atr(self, calculator, sample_data):
        """Test ATR calculation."""
        df = calculator.calculate_atr(sample_data)
        
        assert "atr" in df.columns
        assert "atr_pct" in df.columns
        assert df["atr"].iloc[15:].notna().all()
    
    def test_calculate_moving_averages(self, calculator, sample_data):
        """Test moving average calculation."""
        df = calculator.calculate_moving_averages(sample_data)
        
        assert "sma_50" in df.columns
        assert "sma_200" in df.columns
        assert "ma_cross" in df.columns
        assert "ma_distance" in df.columns
    
    def test_calculate_momentum(self, calculator, sample_data):
        """Test momentum calculation."""
        df = calculator.calculate_momentum(sample_data)
        
        assert "momentum" in df.columns
        assert "momentum_score" in df.columns
        assert "rsi" in df.columns
        
        assert (df["rsi"].dropna() >= 0).all()
        assert (df["rsi"].dropna() <= 100).all()
    
    def test_calculate_drawdown(self, calculator, sample_data):
        """Test drawdown calculation."""
        df = calculator.calculate_drawdown(sample_data)
        
        assert "drawdown" in df.columns
        assert "drawdown_pct" in df.columns
        assert (df["drawdown"] <= 0).all()
    
    def test_calculate_volume_metrics(self, calculator, sample_data):
        """Test volume metrics calculation."""
        df = calculator.calculate_volume_metrics(sample_data)
        
        assert "volume_avg_20d" in df.columns
        assert "volume_avg_50d" in df.columns
        assert "volume_ratio" in df.columns
    
    def test_calculate_all_features(self, calculator, sample_data):
        """Test calculating all features at once."""
        df = calculator.calculate_all_features(sample_data)
        
        expected_cols = [
            "returns", "log_returns",
            "volatility_20d", "volatility_60d", "volatility_120d",
            "atr", "atr_pct",
            "sma_50", "sma_200",
            "momentum", "rsi",
            "drawdown",
            "volume_avg_20d"
        ]
        
        for col in expected_cols:
            assert col in df.columns, f"Missing column: {col}"
    
    def test_get_regime_features(self, calculator, sample_data):
        """Test extracting regime features."""
        df = calculator.calculate_all_features(sample_data)
        regime_df = calculator.get_regime_features(df)
        
        assert len(regime_df.columns) > 0
        assert regime_df.notna().all().all()
