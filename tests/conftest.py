"""
Pytest configuration and shared fixtures.
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


@pytest.fixture(scope="session")
def test_config():
    """Provide test configuration."""
    return {
        "test_ticker": "AAPL",
        "test_start": "2023-01-01",
        "test_end": "2023-12-31"
    }
