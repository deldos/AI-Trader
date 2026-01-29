# AI-Trader Pure Library

**Pure, deterministic financial metrics extracted from AI-Trader.**

## Purpose

Provides battle-tested performance calculation functions with **zero side effects**:
- ✅ **Pure math only** — no file I/O, no env vars, no network
- ✅ **Deterministic** — same input always produces same output
- ✅ **Tested** — comprehensive unit tests proving purity
- ✅ **Safe for governance** — no MCP, no secrets, no mutations

## Functions

### Portfolio Performance Metrics

| Function | Purpose | Input | Output |
|----------|---------|-------|--------|
| `calculate_sharpe_ratio()` | Risk-adjusted return | List of returns | Annualized Sharpe ratio |
| `calculate_max_drawdown()` | Peak-to-trough decline | Portfolio values dict | (max_dd, start_date, end_date) |
| `calculate_volatility()` | Return variability | List of returns | Annualized volatility |
| `calculate_cumulative_return()` | Total return | Portfolio values dict | Cumulative return % |
| `calculate_annualized_return()` | CAGR | Portfolio values dict | Annualized return % |
| `calculate_win_rate()` | Win percentage | List of returns | Win rate (0-1) |
| `calculate_profit_loss_ratio()` | Avg profit / avg loss | List of returns | P/L ratio |
| `calculate_daily_returns()` | Return series | Portfolio values dict | List of daily returns |

## Usage

```python
from ai_trader_pure.metrics import calculate_sharpe_ratio, calculate_max_drawdown

# Example: Portfolio value over time
portfolio_history = {
    "2025-01-01": 10000.0,
    "2025-01-02": 10100.0,
    "2025-01-03": 10200.0,
    "2025-01-04": 10050.0,
    "2025-01-05": 10300.0,
}

# Calculate returns
from ai_trader_pure.metrics import calculate_daily_returns
returns = calculate_daily_returns(portfolio_history)
# [0.01, 0.0099..., -0.0147..., 0.0248...]

# Calculate Sharpe ratio
sharpe = calculate_sharpe_ratio(returns, risk_free_rate=0.02)
# 1.234 (example)

# Calculate max drawdown
max_dd, start, end = calculate_max_drawdown(portfolio_history)
# (-0.0147, "2025-01-03", "2025-01-04")
```

## Integration with Stock-Investor

**Recommended use:** Signal C (risk scoring)

```python
# In Stock-Investor config.py
from ai_trader_pure.metrics import calculate_sharpe_ratio, calculate_max_drawdown

def _calculate_risk_score(portfolio_history: dict) -> float:
    """Calculate risk score using AI-Trader metrics."""
    returns = calculate_daily_returns(portfolio_history)
    sharpe = calculate_sharpe_ratio(returns)
    max_dd, _, _ = calculate_max_drawdown(portfolio_history)
    
    # Combine metrics into risk score (0-1 range)
    risk_score = 1.0 - (sharpe * 0.6 + (1 - abs(max_dd)) * 0.4)
    return max(0.0, min(1.0, risk_score))
```

## Dependencies

- `numpy` — for mathematical operations only
- **NO** `dotenv`, `fastmcp`, `requests`, file I/O libs

## Testing

Run unit tests to verify determinism:

```bash
cd AI-Trader
pytest tests/test_ai_trader_pure.py -v
```

Expected: All tests pass, proving pure behavior and no side effects.

## License

Same as AI-Trader (MIT)

## Version

0.1.0 — Initial extraction (2026-01-29)
