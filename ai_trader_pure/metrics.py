"""
Pure performance metrics calculators extracted from AI-Trader.

This module contains deterministic financial metrics calculations with:
- NO file I/O operations
- NO environment variable reads
- NO network calls
- NO MCP/FastMCP dependencies
- ONLY pure mathematical transformations

Intended for integration with Stock-Investor for risk scoring (Signal C).
"""

from typing import Dict, List, Tuple
import numpy as np
from datetime import datetime, timedelta


def calculate_daily_returns(portfolio_values: Dict[str, float]) -> List[float]:
    """
    Calculate daily returns from portfolio value history.
    
    Args:
        portfolio_values: Dictionary mapping date strings to portfolio values
                         e.g., {"2025-01-01": 10000.0, "2025-01-02": 10100.0}
    
    Returns:
        List of daily return percentages as decimals (e.g., 0.01 for 1% return)
    """
    if not portfolio_values or len(portfolio_values) < 2:
        return []
    
    sorted_dates = sorted(portfolio_values.keys())
    returns = []
    
    for i in range(1, len(sorted_dates)):
        prev_value = portfolio_values[sorted_dates[i-1]]
        curr_value = portfolio_values[sorted_dates[i]]
        
        if prev_value > 0:
            daily_return = (curr_value - prev_value) / prev_value
            returns.append(daily_return)
    
    return returns


def calculate_sharpe_ratio(returns: List[float], risk_free_rate: float = 0.02) -> float:
    """
    Calculate Sharpe ratio from return series.
    
    Args:
        returns: List of periodic returns (as decimals, e.g., 0.01 for 1%)
        risk_free_rate: Annual risk-free rate (default: 0.02 for 2%)
    
    Returns:
        Sharpe ratio (annualized). Returns 0.0 if insufficient data or zero volatility.
    """
    if not returns or len(returns) < 2:
        return 0.0
    
    returns_array = np.array(returns)
    
    # Calculate average return and standard deviation
    avg_return = np.mean(returns_array)
    std_return = np.std(returns_array, ddof=1)
    
    if std_return == 0:
        return 0.0
    
    # Annualize (assuming daily returns, 252 trading days per year)
    annual_return = avg_return * 252
    annual_std = std_return * np.sqrt(252)
    
    sharpe = (annual_return - risk_free_rate) / annual_std
    
    return float(sharpe)


def calculate_max_drawdown(portfolio_values: Dict[str, float]) -> Tuple[float, str, str]:
    """
    Calculate maximum drawdown from peak to trough.
    
    Args:
        portfolio_values: Dictionary mapping date strings to portfolio values
    
    Returns:
        Tuple of (max_drawdown, start_date, end_date)
        - max_drawdown: Maximum drawdown as decimal (e.g., -0.15 for 15% drawdown)
        - start_date: Date of peak before drawdown
        - end_date: Date of trough (lowest point)
    """
    if not portfolio_values:
        return 0.0, "", ""
    
    sorted_dates = sorted(portfolio_values.keys())
    values = [portfolio_values[date] for date in sorted_dates]
    
    max_dd = 0.0
    max_dd_start = ""
    max_dd_end = ""
    
    peak_value = values[0]
    peak_date = sorted_dates[0]
    
    for i, date in enumerate(sorted_dates):
        value = values[i]
        
        # Update peak
        if value > peak_value:
            peak_value = value
            peak_date = date
        
        # Calculate drawdown from peak
        if peak_value > 0:
            drawdown = (value - peak_value) / peak_value
            
            if drawdown < max_dd:
                max_dd = drawdown
                max_dd_start = peak_date
                max_dd_end = date
    
    return float(max_dd), max_dd_start, max_dd_end


def calculate_cumulative_return(portfolio_values: Dict[str, float]) -> float:
    """
    Calculate total cumulative return from start to end.
    
    Args:
        portfolio_values: Dictionary mapping date strings to portfolio values
    
    Returns:
        Cumulative return as decimal (e.g., 0.25 for 25% return)
    """
    if not portfolio_values:
        return 0.0
    
    sorted_dates = sorted(portfolio_values.keys())
    initial_value = portfolio_values[sorted_dates[0]]
    final_value = portfolio_values[sorted_dates[-1]]
    
    if initial_value <= 0:
        return 0.0
    
    cumulative_return = (final_value - initial_value) / initial_value
    
    return float(cumulative_return)


def calculate_annualized_return(portfolio_values: Dict[str, float]) -> float:
    """
    Calculate annualized return from portfolio value history.
    
    Args:
        portfolio_values: Dictionary mapping date strings to portfolio values
    
    Returns:
        Annualized return as decimal (e.g., 0.15 for 15% annual return)
    """
    if not portfolio_values or len(portfolio_values) < 2:
        return 0.0
    
    sorted_dates = sorted(portfolio_values.keys())
    
    # Parse dates to calculate time period
    try:
        start_date = datetime.strptime(sorted_dates[0].split()[0], "%Y-%m-%d")
        end_date = datetime.strptime(sorted_dates[-1].split()[0], "%Y-%m-%d")
    except (ValueError, IndexError):
        # Fallback if date parsing fails
        return 0.0
    
    days = (end_date - start_date).days
    
    if days <= 0:
        return 0.0
    
    years = days / 365.0
    
    initial_value = portfolio_values[sorted_dates[0]]
    final_value = portfolio_values[sorted_dates[-1]]
    
    if initial_value <= 0 or years <= 0:
        return 0.0
    
    # Compound annual growth rate (CAGR)
    annualized_return = (final_value / initial_value) ** (1 / years) - 1
    
    return float(annualized_return)


def calculate_volatility(returns: List[float]) -> float:
    """
    Calculate annualized volatility from return series.
    
    Args:
        returns: List of periodic returns (as decimals)
    
    Returns:
        Annualized volatility (standard deviation) as decimal
    """
    if not returns or len(returns) < 2:
        return 0.0
    
    returns_array = np.array(returns)
    std_return = np.std(returns_array, ddof=1)
    
    # Annualize (assuming daily returns, 252 trading days)
    annual_volatility = std_return * np.sqrt(252)
    
    return float(annual_volatility)


def calculate_win_rate(returns: List[float]) -> float:
    """
    Calculate win rate (percentage of positive returns).
    
    Args:
        returns: List of periodic returns (as decimals)
    
    Returns:
        Win rate as decimal (e.g., 0.6 for 60% win rate)
    """
    if not returns:
        return 0.0
    
    positive_returns = sum(1 for r in returns if r > 0)
    win_rate = positive_returns / len(returns)
    
    return float(win_rate)


def calculate_profit_loss_ratio(returns: List[float]) -> float:
    """
    Calculate average profit to average loss ratio.
    
    Args:
        returns: List of periodic returns (as decimals)
    
    Returns:
        Profit/loss ratio. Returns 0.0 if no losses or insufficient data.
    """
    if not returns:
        return 0.0
    
    profits = [r for r in returns if r > 0]
    losses = [abs(r) for r in returns if r < 0]
    
    if not profits or not losses:
        return 0.0
    
    avg_profit = np.mean(profits)
    avg_loss = np.mean(losses)
    
    if avg_loss == 0:
        return 0.0
    
    pl_ratio = avg_profit / avg_loss
    
    return float(pl_ratio)
