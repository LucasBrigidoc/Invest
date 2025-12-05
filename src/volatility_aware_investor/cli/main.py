"""
Command-line interface for VolatilityAwareInvestor.

Usage:
    python -m volatility_aware_investor.cli analyze AAPL
    python -m volatility_aware_investor.cli backtest AAPL --strategy momentum
    python -m volatility_aware_investor.cli report AAPL
"""

import argparse
import sys
from datetime import datetime, timedelta
from typing import Optional

from ..data.provider import YFinanceProvider
from ..features.calculator import FeatureCalculator
from ..regime.detector import RegimeDetector
from ..strategies.momentum import MomentumVolatilityStrategy
from ..strategies.regime_ensemble import RegimeEnsembleStrategy
from ..backtest.engine import BacktestEngine
from ..report.generator import ReportGenerator
from ..utils.logger import get_logger
from ..utils.config import config

logger = get_logger(__name__)


def analyze_command(args: argparse.Namespace) -> None:
    """Execute analyze command."""
    print(f"\n{'='*60}")
    print(f"Analyzing {args.ticker}")
    print(f"{'='*60}\n")
    
    provider = YFinanceProvider()
    calculator = FeatureCalculator()
    
    end = args.end or datetime.now().strftime("%Y-%m-%d")
    start = args.start or (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")
    
    print(f"Fetching data from {start} to {end}...")
    df = provider.fetch_ohlcv(args.ticker, start, end)
    print(f"Retrieved {len(df)} data points")
    
    print("Calculating features...")
    df = calculator.calculate_all_features(df)
    
    print("Detecting market regime...")
    detector = RegimeDetector()
    detector.fit(df)
    regime_id, regime_name = detector.get_current_regime(df)
    
    if args.strategy == "ensemble":
        strategy = RegimeEnsembleStrategy(regime_detector=detector)
    else:
        strategy = MomentumVolatilityStrategy()
    
    price_col = "Adj Close" if "Adj Close" in df.columns else "Close"
    current_price = df[price_col].iloc[-1]
    recommendation = strategy.get_recommendation(df, current_price)
    
    print(f"\n{'='*60}")
    print("ANALYSIS RESULTS")
    print(f"{'='*60}")
    print(f"\nTicker: {args.ticker}")
    print(f"Current Price: ${current_price:.2f}")
    print(f"Current Regime: {regime_name.replace('_', ' ').title()}")
    
    last = df.iloc[-1]
    print(f"\nKey Indicators:")
    print(f"  - 20-Day Volatility: {last.get('volatility_20d', 0)*100:.1f}%")
    print(f"  - Momentum (21d): {last.get('momentum', 0)*100:.2f}%")
    print(f"  - RSI (14): {last.get('rsi', 50):.1f}")
    print(f"  - Current Drawdown: {last.get('drawdown_pct', 0):.1f}%")
    
    print(f"\n{'='*60}")
    print("RECOMMENDATION")
    print(f"{'='*60}")
    print(f"\nSignal: {recommendation.signal.name}")
    print(f"Position Size: {recommendation.position_size*100:.1f}% of portfolio")
    if recommendation.stop_loss:
        print(f"Stop Loss: ${recommendation.stop_loss:.2f} ({recommendation.stop_distance_pct:.1f}%)")
    if recommendation.take_profit:
        print(f"Take Profit: ${recommendation.take_profit:.2f} ({recommendation.target_distance_pct:.1f}%)")
    print(f"Confidence: {recommendation.confidence*100:.0f}%")
    print(f"\nRationale: {recommendation.rationale}")
    print()


def backtest_command(args: argparse.Namespace) -> None:
    """Execute backtest command."""
    print(f"\n{'='*60}")
    print(f"Running Backtest for {args.ticker}")
    print(f"{'='*60}\n")
    
    provider = YFinanceProvider()
    calculator = FeatureCalculator()
    engine = BacktestEngine()
    
    end = args.end or datetime.now().strftime("%Y-%m-%d")
    start = args.start or (datetime.now() - timedelta(days=730)).strftime("%Y-%m-%d")
    
    print(f"Fetching data from {start} to {end}...")
    df = provider.fetch_ohlcv(args.ticker, start, end)
    print(f"Retrieved {len(df)} data points")
    
    print("Calculating features...")
    df = calculator.calculate_all_features(df)
    
    if args.strategy == "ensemble":
        strategy = RegimeEnsembleStrategy()
    else:
        strategy = MomentumVolatilityStrategy()
    
    print(f"Running backtest with {strategy.name}...")
    
    if args.walk_forward:
        result = engine.run_walk_forward(strategy, df, args.ticker)
    else:
        result = engine.run(strategy, df, args.ticker)
    
    m = result.metrics
    
    print(f"\n{'='*60}")
    print("BACKTEST RESULTS")
    print(f"{'='*60}")
    print(f"\nStrategy: {result.strategy_name}")
    print(f"Period: {result.start_date} to {result.end_date}")
    
    print(f"\nPerformance Metrics:")
    print(f"  - Total Return: {m.total_return*100:.2f}%")
    print(f"  - CAGR: {m.cagr*100:.2f}%")
    print(f"  - Volatility: {m.volatility*100:.1f}%")
    print(f"  - Sharpe Ratio: {m.sharpe_ratio:.2f}")
    print(f"  - Sortino Ratio: {m.sortino_ratio:.2f}")
    print(f"  - Calmar Ratio: {m.calmar_ratio:.2f}")
    
    print(f"\nRisk Metrics:")
    print(f"  - Max Drawdown: {m.max_drawdown*100:.2f}%")
    print(f"  - VaR (95%): {m.var_95*100:.2f}%")
    print(f"  - CVaR (95%): {m.cvar_95*100:.2f}%")
    
    print(f"\nTrade Statistics:")
    print(f"  - Total Trades: {m.total_trades}")
    print(f"  - Hit Rate: {m.hit_rate*100:.1f}%")
    print(f"  - Profit Factor: {m.profit_factor:.2f}")
    print(f"  - Win/Loss Ratio: {m.win_loss_ratio:.2f}")
    
    print(f"\nFinal Portfolio Value: ${result.equity_curve.iloc[-1]:,.2f}")
    print()


def report_command(args: argparse.Namespace) -> None:
    """Execute report command."""
    print(f"\n{'='*60}")
    print(f"Generating Report for {args.ticker}")
    print(f"{'='*60}\n")
    
    provider = YFinanceProvider()
    calculator = FeatureCalculator()
    engine = BacktestEngine()
    generator = ReportGenerator()
    
    end = args.end or datetime.now().strftime("%Y-%m-%d")
    start = args.start or (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")
    
    print(f"Fetching data from {start} to {end}...")
    df = provider.fetch_ohlcv(args.ticker, start, end)
    df = calculator.calculate_all_features(df)
    
    print("Fetching stock information...")
    stock_info = provider.get_info(args.ticker)
    
    print("Detecting market regimes...")
    detector = RegimeDetector()
    detector.fit(df)
    regimes = detector.predict(df)
    regime_stats = detector.get_regime_statistics(df, regimes)
    
    if args.strategy == "ensemble":
        strategy = RegimeEnsembleStrategy(regime_detector=detector)
    else:
        strategy = MomentumVolatilityStrategy()
    
    print("Running backtest...")
    backtest_result = engine.run(strategy, df, args.ticker)
    
    price_col = "Adj Close" if "Adj Close" in df.columns else "Close"
    current_price = df[price_col].iloc[-1]
    recommendation = strategy.get_recommendation(df, current_price)
    
    print("Generating report...")
    report_path = generator.generate_report(
        ticker=args.ticker,
        df=df,
        backtest_result=backtest_result,
        recommendation=recommendation,
        stock_info=stock_info,
        regime_stats=regime_stats
    )
    
    print(f"\n{'='*60}")
    print("REPORT GENERATED")
    print(f"{'='*60}")
    print(f"\nReport saved to: {report_path}")
    print(f"Charts saved to: {config.charts_dir}")
    print()


def cli_main() -> None:
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="volatility-aware-investor",
        description="Quantitative trading analysis and backtesting system"
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    analyze_parser = subparsers.add_parser("analyze", help="Analyze a stock ticker")
    analyze_parser.add_argument("ticker", help="Stock ticker symbol (e.g., AAPL, PETR4.SA)")
    analyze_parser.add_argument("--start", help="Start date (YYYY-MM-DD)")
    analyze_parser.add_argument("--end", help="End date (YYYY-MM-DD)")
    analyze_parser.add_argument("--strategy", default="momentum", 
                               choices=["momentum", "ensemble"],
                               help="Trading strategy to use")
    
    backtest_parser = subparsers.add_parser("backtest", help="Run strategy backtest")
    backtest_parser.add_argument("ticker", help="Stock ticker symbol")
    backtest_parser.add_argument("--start", help="Start date (YYYY-MM-DD)")
    backtest_parser.add_argument("--end", help="End date (YYYY-MM-DD)")
    backtest_parser.add_argument("--strategy", default="momentum",
                                choices=["momentum", "ensemble"],
                                help="Trading strategy to use")
    backtest_parser.add_argument("--walk-forward", action="store_true",
                                help="Use walk-forward validation")
    
    report_parser = subparsers.add_parser("report", help="Generate investment report")
    report_parser.add_argument("ticker", help="Stock ticker symbol")
    report_parser.add_argument("--start", help="Start date (YYYY-MM-DD)")
    report_parser.add_argument("--end", help="End date (YYYY-MM-DD)")
    report_parser.add_argument("--strategy", default="momentum",
                              choices=["momentum", "ensemble"],
                              help="Trading strategy to use")
    
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        sys.exit(1)
    
    try:
        if args.command == "analyze":
            analyze_command(args)
        elif args.command == "backtest":
            backtest_command(args)
        elif args.command == "report":
            report_command(args)
    except ValueError as e:
        print(f"\nError: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"\nUnexpected error: {e}", file=sys.stderr)
        logger.exception("CLI error")
        sys.exit(1)


if __name__ == "__main__":
    cli_main()
