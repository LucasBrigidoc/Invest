"""
Tests for backtest module.
"""

import pytest
import pandas as pd
import numpy as np

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from volatility_aware_investor.backtest.engine import BacktestEngine, BacktestResult
from volatility_aware_investor.backtest.metrics import (
    calculate_metrics,
    calculate_cagr,
    calculate_sharpe,
    calculate_sortino,
    calculate_max_drawdown,
    calculate_cvar,
    BacktestMetrics
)
from volatility_aware_investor.strategies.momentum import MomentumVolatilityStrategy
from volatility_aware_investor.features.calculator import FeatureCalculator


class TestMetrics:
    """Tests for performance metrics calculations."""
    
    @pytest.fixture
    def sample_returns(self):
        """Create sample returns for testing."""
        np.random.seed(42)
        return pd.Series(np.random.randn(252) * 0.01)
    
    def test_calculate_cagr(self, sample_returns):
        """Test CAGR calculation."""
        cagr = calculate_cagr(sample_returns)
        
        assert isinstance(cagr, float)
        assert -1 < cagr < 10
    
    def test_calculate_sharpe(self, sample_returns):
        """Test Sharpe ratio calculation."""
        sharpe = calculate_sharpe(sample_returns)
        
        assert isinstance(sharpe, float)
        assert -10 < sharpe < 10
    
    def test_calculate_sortino(self, sample_returns):
        """Test Sortino ratio calculation."""
        sortino = calculate_sortino(sample_returns)
        
        assert isinstance(sortino, float)
    
    def test_calculate_max_drawdown(self, sample_returns):
        """Test max drawdown calculation."""
        max_dd = calculate_max_drawdown(sample_returns)
        
        assert isinstance(max_dd, float)
        assert 0 <= max_dd <= 1
    
    def test_calculate_cvar(self, sample_returns):
        """Test CVaR calculation."""
        cvar = calculate_cvar(sample_returns, 0.95)
        
        assert isinstance(cvar, float)
        assert cvar <= 0
    
    def test_calculate_metrics_comprehensive(self, sample_returns):
        """Test comprehensive metrics calculation."""
        positions = pd.Series(np.random.choice([-1, 0, 1], len(sample_returns)))
        
        metrics = calculate_metrics(sample_returns, positions)
        
        assert isinstance(metrics, BacktestMetrics)
        assert hasattr(metrics, 'cagr')
        assert hasattr(metrics, 'sharpe_ratio')
        assert hasattr(metrics, 'max_drawdown')
        assert hasattr(metrics, 'hit_rate')
    
    def test_metrics_to_dict(self, sample_returns):
        """Test metrics to dictionary conversion."""
        metrics = calculate_metrics(sample_returns)
        metrics_dict = metrics.to_dict()
        
        assert isinstance(metrics_dict, dict)
        assert 'cagr' in metrics_dict
        assert 'sharpe_ratio' in metrics_dict


class TestBacktestEngine:
    """Tests for BacktestEngine."""
    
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
    def engine(self):
        """Create a BacktestEngine instance."""
        return BacktestEngine(commission=0.001, slippage=0.0005)
    
    @pytest.fixture
    def strategy(self):
        """Create a strategy instance."""
        return MomentumVolatilityStrategy()
    
    def test_run_backtest(self, engine, strategy, sample_data_with_features):
        """Test running a basic backtest."""
        result = engine.run(strategy, sample_data_with_features, "TEST")
        
        assert isinstance(result, BacktestResult)
        assert isinstance(result.returns, pd.Series)
        assert isinstance(result.positions, pd.Series)
        assert isinstance(result.equity_curve, pd.Series)
        assert isinstance(result.metrics, BacktestMetrics)
    
    def test_backtest_result_attributes(self, engine, strategy, sample_data_with_features):
        """Test backtest result attributes."""
        result = engine.run(strategy, sample_data_with_features, "TEST")
        
        assert result.ticker == "TEST"
        assert result.strategy_name == strategy.name
        assert result.start_date
        assert result.end_date
    
    def test_backtest_to_dict(self, engine, strategy, sample_data_with_features):
        """Test backtest result to dictionary."""
        result = engine.run(strategy, sample_data_with_features, "TEST")
        result_dict = result.to_dict()
        
        assert isinstance(result_dict, dict)
        assert 'ticker' in result_dict
        assert 'metrics' in result_dict
    
    def test_transaction_costs_applied(self, engine, strategy, sample_data_with_features):
        """Test that transaction costs are applied."""
        no_cost_engine = BacktestEngine(commission=0, slippage=0)
        
        result_with_costs = engine.run(strategy, sample_data_with_features, "TEST")
        result_no_costs = no_cost_engine.run(strategy, sample_data_with_features, "TEST")
        
        assert result_no_costs.metrics.total_return >= result_with_costs.metrics.total_return
    
    def test_compare_strategies(self, engine, sample_data_with_features):
        """Test comparing multiple strategies."""
        from volatility_aware_investor.strategies.regime_ensemble import RegimeEnsembleStrategy
        
        strategy1 = MomentumVolatilityStrategy(momentum_threshold=0.01)
        strategy2 = RegimeEnsembleStrategy()
        
        results = engine.compare_strategies(
            [strategy1, strategy2],
            sample_data_with_features,
            "TEST"
        )
        
        assert len(results) == 2
        for name, result in results.items():
            assert isinstance(result, BacktestResult)
