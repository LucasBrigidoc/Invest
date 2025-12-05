"""
Backtesting engine for strategy simulation.

Handles position management, transaction costs, and performance tracking.
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict, Any, Union
from dataclasses import dataclass

from .metrics import BacktestMetrics, calculate_metrics
from ..strategies.base import BaseStrategy
from ..utils.config import config
from ..utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class BacktestResult:
    """Container for backtest results."""
    returns: pd.Series
    positions: pd.Series
    signals: pd.Series
    equity_curve: pd.Series
    trades: pd.DataFrame
    metrics: BacktestMetrics
    strategy_name: str
    ticker: str
    start_date: str
    end_date: str
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert results to dictionary."""
        return {
            "strategy": self.strategy_name,
            "ticker": self.ticker,
            "period": f"{self.start_date} to {self.end_date}",
            "metrics": self.metrics.to_dict(),
            "total_trades": len(self.trades),
            "final_equity": float(self.equity_curve.iloc[-1]) if len(self.equity_curve) > 0 else 1.0
        }


class BacktestEngine:
    """
    Engine for backtesting trading strategies.
    
    Features:
    - Transaction cost modeling (commission + slippage)
    - Position tracking
    - Performance metrics calculation
    - Trade logging
    """
    
    def __init__(
        self,
        commission: Optional[float] = None,
        slippage: Optional[float] = None,
        initial_capital: float = 100000.0
    ) -> None:
        """
        Initialize the backtest engine.
        
        Args:
            commission: Commission per trade (as decimal, e.g., 0.001 = 0.1%)
            slippage: Slippage per trade (as decimal, e.g., 0.0005 = 0.05%)
            initial_capital: Starting capital
        """
        self.commission = commission if commission is not None else config.default_commission
        self.slippage = slippage if slippage is not None else config.default_slippage
        self.initial_capital = initial_capital
    
    def _calculate_transaction_costs(
        self,
        positions: pd.Series,
        prices: pd.Series
    ) -> pd.Series:
        """
        Calculate transaction costs from position changes.
        
        Args:
            positions: Series of position sizes
            prices: Series of prices
        
        Returns:
            Series of transaction costs as returns
        """
        position_changes = positions.diff().abs()
        
        trade_value = position_changes * prices
        
        total_cost = self.commission + self.slippage
        
        costs = position_changes * total_cost
        
        return costs.fillna(0)
    
    def run(
        self,
        strategy: BaseStrategy,
        df: pd.DataFrame,
        ticker: str = "UNKNOWN"
    ) -> BacktestResult:
        """
        Run backtest for a strategy on given data.
        
        Args:
            strategy: Trading strategy to backtest
            df: DataFrame with price and feature data
            ticker: Ticker symbol for reporting
        
        Returns:
            BacktestResult with performance data
        """
        logger.info(f"Running backtest for {strategy.name} on {ticker}")
        
        price_col = "Adj Close" if "Adj Close" in df.columns else "Close"
        prices = df[price_col]
        asset_returns = prices.pct_change()
        
        signals = strategy.generate_signals(df)
        positions = strategy.calculate_position_sizes(df, signals)
        
        shifted_positions = positions.shift(1).fillna(0)
        
        gross_returns = shifted_positions * asset_returns
        
        costs = self._calculate_transaction_costs(shifted_positions, prices)
        
        net_returns = gross_returns - costs
        net_returns = net_returns.fillna(0)
        
        equity_curve = self.initial_capital * (1 + net_returns).cumprod()
        
        trades = self._extract_trades(positions, prices, signals)
        
        metrics = calculate_metrics(net_returns, positions)
        
        result = BacktestResult(
            returns=net_returns,
            positions=positions,
            signals=signals,
            equity_curve=equity_curve,
            trades=trades,
            metrics=metrics,
            strategy_name=strategy.name,
            ticker=ticker,
            start_date=str(df.index[0].date()) if len(df) > 0 else "",
            end_date=str(df.index[-1].date()) if len(df) > 0 else ""
        )
        
        logger.info(f"Backtest complete. CAGR: {metrics.cagr:.2%}, Sharpe: {metrics.sharpe_ratio:.2f}")
        
        return result
    
    def _extract_trades(
        self,
        positions: pd.Series,
        prices: pd.Series,
        signals: pd.Series
    ) -> pd.DataFrame:
        """
        Extract individual trades from position changes.
        
        Args:
            positions: Series of positions
            prices: Series of prices
            signals: Series of signals
        
        Returns:
            DataFrame with trade details
        """
        position_changes = positions.diff()
        trade_mask = position_changes.abs() > 0.01
        
        trades = []
        
        for date in positions.index[trade_mask]:
            change = position_changes.loc[date]
            trades.append({
                "date": date,
                "action": "BUY" if change > 0 else "SELL",
                "size": abs(change),
                "price": prices.loc[date],
                "signal": signals.loc[date],
                "position_after": positions.loc[date]
            })
        
        return pd.DataFrame(trades)
    
    def run_walk_forward(
        self,
        strategy: BaseStrategy,
        df: pd.DataFrame,
        ticker: str = "UNKNOWN",
        train_window: int = 252,
        test_window: int = 63,
        step: int = 21
    ) -> BacktestResult:
        """
        Run walk-forward backtest to avoid overfitting.
        
        Args:
            strategy: Trading strategy
            df: DataFrame with data
            ticker: Ticker symbol
            train_window: Training window size (days)
            test_window: Testing window size (days)
            step: Step size between windows
        
        Returns:
            Combined BacktestResult
        """
        logger.info(f"Running walk-forward backtest with train={train_window}, test={test_window}")
        
        all_returns = []
        all_positions = []
        all_signals = []
        
        start = train_window
        
        while start + test_window <= len(df):
            train_end = start
            test_end = min(start + test_window, len(df))
            
            train_data = df.iloc[:train_end]
            test_data = df.iloc[train_end:test_end]
            
            if hasattr(strategy, 'fit_regime_detector'):
                strategy.fit_regime_detector(train_data)
            
            test_signals = strategy.generate_signals(test_data)
            test_positions = strategy.calculate_position_sizes(test_data, test_signals)
            
            price_col = "Adj Close" if "Adj Close" in df.columns else "Close"
            test_returns = test_data[price_col].pct_change() * test_positions.shift(1)
            
            all_returns.append(test_returns)
            all_positions.append(test_positions)
            all_signals.append(test_signals)
            
            start += step
        
        combined_returns = pd.concat(all_returns)
        combined_positions = pd.concat(all_positions)
        combined_signals = pd.concat(all_signals)
        
        combined_returns = combined_returns[~combined_returns.index.duplicated(keep='last')]
        combined_positions = combined_positions[~combined_positions.index.duplicated(keep='last')]
        combined_signals = combined_signals[~combined_signals.index.duplicated(keep='last')]
        
        equity_curve = self.initial_capital * (1 + combined_returns.fillna(0)).cumprod()
        
        metrics = calculate_metrics(combined_returns, combined_positions)
        
        price_col = "Adj Close" if "Adj Close" in df.columns else "Close"
        trades = self._extract_trades(combined_positions, df[price_col], combined_signals)
        
        return BacktestResult(
            returns=combined_returns,
            positions=combined_positions,
            signals=combined_signals,
            equity_curve=equity_curve,
            trades=trades,
            metrics=metrics,
            strategy_name=f"{strategy.name} (Walk-Forward)",
            ticker=ticker,
            start_date=str(df.index[train_window].date()),
            end_date=str(df.index[-1].date())
        )
    
    def compare_strategies(
        self,
        strategies: list,
        df: pd.DataFrame,
        ticker: str = "UNKNOWN"
    ) -> Dict[str, BacktestResult]:
        """
        Compare multiple strategies on the same data.
        
        Args:
            strategies: List of strategies to compare
            df: DataFrame with data
            ticker: Ticker symbol
        
        Returns:
            Dictionary mapping strategy names to results
        """
        results = {}
        
        for strategy in strategies:
            result = self.run(strategy, df, ticker)
            results[strategy.name] = result
        
        logger.info("Strategy comparison complete:")
        for name, result in results.items():
            logger.info(f"  {name}: CAGR={result.metrics.cagr:.2%}, Sharpe={result.metrics.sharpe_ratio:.2f}")
        
        return results
