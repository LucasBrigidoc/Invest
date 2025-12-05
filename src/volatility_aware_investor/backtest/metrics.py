"""
Performance metrics calculation for backtesting.

Includes: CAGR, Sharpe, Sortino, Max Drawdown, Calmar, Hit Rate, CVaR, etc.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional
from dataclasses import dataclass


@dataclass
class BacktestMetrics:
    """Container for backtest performance metrics."""
    total_return: float
    cagr: float
    volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    calmar_ratio: float
    hit_rate: float
    profit_factor: float
    avg_win: float
    avg_loss: float
    win_loss_ratio: float
    total_trades: int
    turnover: float
    cvar_95: float
    var_95: float
    skewness: float
    kurtosis: float
    best_day: float
    worst_day: float
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to dictionary."""
        return {
            "total_return": self.total_return,
            "cagr": self.cagr,
            "volatility": self.volatility,
            "sharpe_ratio": self.sharpe_ratio,
            "sortino_ratio": self.sortino_ratio,
            "max_drawdown": self.max_drawdown,
            "calmar_ratio": self.calmar_ratio,
            "hit_rate": self.hit_rate,
            "profit_factor": self.profit_factor,
            "avg_win": self.avg_win,
            "avg_loss": self.avg_loss,
            "win_loss_ratio": self.win_loss_ratio,
            "total_trades": self.total_trades,
            "turnover": self.turnover,
            "cvar_95": self.cvar_95,
            "var_95": self.var_95,
            "skewness": self.skewness,
            "kurtosis": self.kurtosis,
            "best_day": self.best_day,
            "worst_day": self.worst_day
        }


def calculate_cagr(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Calculate Compound Annual Growth Rate."""
    if len(returns) == 0:
        return 0.0
    
    total_return = (1 + returns).prod() - 1
    n_years = len(returns) / periods_per_year
    
    if n_years <= 0 or total_return <= -1:
        return 0.0
    
    return (1 + total_return) ** (1 / n_years) - 1


def calculate_sharpe(returns: pd.Series, risk_free: float = 0.02, periods_per_year: int = 252) -> float:
    """Calculate Sharpe Ratio."""
    if len(returns) == 0 or returns.std() == 0:
        return 0.0
    
    excess_returns = returns - risk_free / periods_per_year
    return np.sqrt(periods_per_year) * excess_returns.mean() / returns.std()


def calculate_sortino(returns: pd.Series, risk_free: float = 0.02, periods_per_year: int = 252) -> float:
    """Calculate Sortino Ratio (uses downside deviation)."""
    if len(returns) == 0:
        return 0.0
    
    excess_returns = returns - risk_free / periods_per_year
    downside_returns = returns[returns < 0]
    
    if len(downside_returns) == 0 or downside_returns.std() == 0:
        return np.inf if excess_returns.mean() > 0 else 0.0
    
    downside_std = downside_returns.std()
    return np.sqrt(periods_per_year) * excess_returns.mean() / downside_std


def calculate_max_drawdown(returns: pd.Series) -> float:
    """Calculate Maximum Drawdown."""
    if len(returns) == 0:
        return 0.0
    
    cumulative = (1 + returns).cumprod()
    running_max = cumulative.cummax()
    drawdown = (cumulative - running_max) / running_max
    
    return abs(drawdown.min())


def calculate_calmar(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Calculate Calmar Ratio (CAGR / Max Drawdown)."""
    cagr = calculate_cagr(returns, periods_per_year)
    max_dd = calculate_max_drawdown(returns)
    
    if max_dd == 0:
        return np.inf if cagr > 0 else 0.0
    
    return cagr / max_dd


def calculate_var(returns: pd.Series, confidence: float = 0.95) -> float:
    """Calculate Value at Risk at given confidence level."""
    if len(returns) == 0:
        return 0.0
    
    return np.percentile(returns, (1 - confidence) * 100)


def calculate_cvar(returns: pd.Series, confidence: float = 0.95) -> float:
    """Calculate Conditional Value at Risk (Expected Shortfall)."""
    if len(returns) == 0:
        return 0.0
    
    var = calculate_var(returns, confidence)
    return returns[returns <= var].mean()


def calculate_hit_rate(returns: pd.Series) -> float:
    """Calculate percentage of positive returns."""
    if len(returns) == 0:
        return 0.0
    
    return (returns > 0).sum() / len(returns)


def calculate_profit_factor(returns: pd.Series) -> float:
    """Calculate profit factor (gross profit / gross loss)."""
    gains = returns[returns > 0].sum()
    losses = abs(returns[returns < 0].sum())
    
    if losses == 0:
        return np.inf if gains > 0 else 0.0
    
    return gains / losses


def calculate_turnover(positions: pd.Series) -> float:
    """Calculate average turnover (position changes)."""
    if len(positions) <= 1:
        return 0.0
    
    position_changes = positions.diff().abs()
    return position_changes.mean()


def calculate_metrics(
    returns: pd.Series,
    positions: Optional[pd.Series] = None,
    risk_free: float = 0.02,
    periods_per_year: int = 252
) -> BacktestMetrics:
    """
    Calculate comprehensive backtest metrics.
    
    Args:
        returns: Series of strategy returns
        positions: Series of position sizes (for turnover calculation)
        risk_free: Annual risk-free rate
        periods_per_year: Trading periods per year (252 for daily)
    
    Returns:
        BacktestMetrics object with all calculated metrics
    """
    returns = returns.dropna()
    
    if len(returns) == 0:
        return BacktestMetrics(
            total_return=0.0, cagr=0.0, volatility=0.0,
            sharpe_ratio=0.0, sortino_ratio=0.0, max_drawdown=0.0,
            calmar_ratio=0.0, hit_rate=0.0, profit_factor=0.0,
            avg_win=0.0, avg_loss=0.0, win_loss_ratio=0.0,
            total_trades=0, turnover=0.0, cvar_95=0.0, var_95=0.0,
            skewness=0.0, kurtosis=0.0, best_day=0.0, worst_day=0.0
        )
    
    winning_returns = returns[returns > 0]
    losing_returns = returns[returns < 0]
    
    avg_win = winning_returns.mean() if len(winning_returns) > 0 else 0.0
    avg_loss = abs(losing_returns.mean()) if len(losing_returns) > 0 else 0.0
    win_loss_ratio = avg_win / avg_loss if avg_loss > 0 else np.inf
    
    if positions is not None:
        trade_mask = positions.diff().abs() > 0
        total_trades = trade_mask.sum()
        turnover = calculate_turnover(positions)
    else:
        total_trades = len(returns)
        turnover = 0.0
    
    return BacktestMetrics(
        total_return=(1 + returns).prod() - 1,
        cagr=calculate_cagr(returns, periods_per_year),
        volatility=returns.std() * np.sqrt(periods_per_year),
        sharpe_ratio=calculate_sharpe(returns, risk_free, periods_per_year),
        sortino_ratio=calculate_sortino(returns, risk_free, periods_per_year),
        max_drawdown=calculate_max_drawdown(returns),
        calmar_ratio=calculate_calmar(returns, periods_per_year),
        hit_rate=calculate_hit_rate(returns),
        profit_factor=calculate_profit_factor(returns),
        avg_win=avg_win,
        avg_loss=avg_loss,
        win_loss_ratio=win_loss_ratio,
        total_trades=int(total_trades),
        turnover=turnover,
        cvar_95=calculate_cvar(returns, 0.95),
        var_95=calculate_var(returns, 0.95),
        skewness=returns.skew() if len(returns) > 2 else 0.0,
        kurtosis=returns.kurtosis() if len(returns) > 3 else 0.0,
        best_day=returns.max(),
        worst_day=returns.min()
    )
