#!/usr/bin/env python3
"""
VolatilityAwareInvestor - API Entry Point

Alternative entry point specifically for the FastAPI server.

Usage:
    python api.py
    uvicorn api:app --host 0.0.0.0 --port 5000
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.volatility_aware_investor.api.routes import app

if __name__ == "__main__":
    import uvicorn
    from src.volatility_aware_investor.utils.config import config
    
    uvicorn.run(
        app,
        host=config.api_host,
        port=config.api_port,
        log_level="info"
    )
