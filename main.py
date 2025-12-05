#!/usr/bin/env python3
"""
VolatilityAwareInvestor - Main Entry Point

This script provides the main entry point for running the application.
It can start the API server or run CLI commands.

Usage:
    python main.py                    # Start API server
    python main.py --cli analyze AAPL # Run CLI command
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import uvicorn

from src.volatility_aware_investor.utils.config import config
from src.volatility_aware_investor.utils.logger import get_logger

logger = get_logger(__name__)


def run_api_server() -> None:
    """Start the FastAPI server."""
    logger.info(f"Starting VolatilityAwareInvestor API on {config.api_host}:{config.api_port}")
    
    uvicorn.run(
        "src.volatility_aware_investor.api.routes:app",
        host=config.api_host,
        port=config.api_port,
        reload=False,
        log_level="info"
    )


def run_cli() -> None:
    """Run CLI interface."""
    from src.volatility_aware_investor.cli.main import cli_main
    cli_main()


def main() -> None:
    """Main entry point."""
    if len(sys.argv) > 1 and sys.argv[1] == "--cli":
        sys.argv = sys.argv[1:]
        sys.argv[0] = "volatility-aware-investor"
        run_cli()
    else:
        run_api_server()


if __name__ == "__main__":
    main()
