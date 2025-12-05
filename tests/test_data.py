"""
Tests for data module.
"""

import pytest
import pandas as pd
from datetime import datetime, timedelta

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from volatility_aware_investor.data.provider import YFinanceProvider


class TestYFinanceProvider:
    """Tests for YFinanceProvider."""
    
    @pytest.fixture
    def provider(self, tmp_path):
        """Create a provider with temporary cache directory."""
        return YFinanceProvider(cache_dir=str(tmp_path))
    
    def test_fetch_ohlcv_valid_ticker(self, provider):
        """Test fetching data for a valid ticker."""
        end = datetime.now().strftime("%Y-%m-%d")
        start = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")
        
        df = provider.fetch_ohlcv("AAPL", start, end)
        
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0
        assert "Open" in df.columns
        assert "High" in df.columns
        assert "Low" in df.columns
        assert "Close" in df.columns
        assert "Volume" in df.columns
    
    def test_fetch_ohlcv_invalid_ticker(self, provider):
        """Test fetching data for an invalid ticker."""
        end = datetime.now().strftime("%Y-%m-%d")
        start = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")
        
        with pytest.raises(ValueError):
            provider.fetch_ohlcv("INVALID_TICKER_XYZ123", start, end)
    
    def test_cache_functionality(self, provider):
        """Test that caching works correctly."""
        end = datetime.now().strftime("%Y-%m-%d")
        start = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")
        
        df1 = provider.fetch_ohlcv("AAPL", start, end)
        
        df2 = provider.fetch_ohlcv("AAPL", start, end)
        
        assert len(df1) == len(df2)
    
    def test_get_info(self, provider):
        """Test fetching stock information."""
        info = provider.get_info("AAPL")
        
        assert isinstance(info, dict)
        assert "symbol" in info or "longName" in info


class TestDataIntegration:
    """Integration tests for data module."""
    
    def test_fetch_brazilian_stock(self, tmp_path):
        """Test fetching Brazilian stock data."""
        provider = YFinanceProvider(cache_dir=str(tmp_path))
        end = datetime.now().strftime("%Y-%m-%d")
        start = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")
        
        try:
            df = provider.fetch_ohlcv("PETR4.SA", start, end)
            assert len(df) > 0
        except ValueError:
            pytest.skip("PETR4.SA data not available")
    
    def test_fetch_benchmark(self, tmp_path):
        """Test fetching benchmark data."""
        provider = YFinanceProvider(cache_dir=str(tmp_path))
        end = datetime.now().strftime("%Y-%m-%d")
        start = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")
        
        df = provider.fetch_benchmark("^GSPC", start, end)
        
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0
