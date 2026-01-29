"""
AI-Trader Pure Library

Extracted pure, deterministic financial calculations from AI-Trader.
Safe for integration into governed systems with no side effects.

Zero dependencies on:
- File I/O
- Environment variables
- Network calls
- MCP/FastMCP
- Secrets

Only dependencies: numpy (for math operations)
"""

from .metrics import (
    calculate_daily_returns,
    calculate_sharpe_ratio,
    calculate_max_drawdown,
    calculate_cumulative_return,
    calculate_annualized_return,
    calculate_volatility,
    calculate_win_rate,
    calculate_profit_loss_ratio,
)

__version__ = "0.1.0"
__all__ = [
    "calculate_daily_returns",
    "calculate_sharpe_ratio",
    "calculate_max_drawdown",
    "calculate_cumulative_return",
    "calculate_annualized_return",
    "calculate_volatility",
    "calculate_win_rate",
    "calculate_profit_loss_ratio",
]
