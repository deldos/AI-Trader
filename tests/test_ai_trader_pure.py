"""
Unit tests for ai_trader_pure.metrics module.

Tests verify:
1. Determinism (same input → same output, always)
2. Pure behavior (no side effects)
3. Mathematical correctness
4. Edge case handling
"""

import pytest
import numpy as np
from ai_trader_pure.metrics import (
    calculate_daily_returns,
    calculate_sharpe_ratio,
    calculate_max_drawdown,
    calculate_cumulative_return,
    calculate_annualized_return,
    calculate_volatility,
    calculate_win_rate,
    calculate_profit_loss_ratio,
)


class TestDeterminism:
    """Test that all functions are deterministic (pure)."""
    
    def test_sharpe_ratio_determinism(self):
        """Sharpe ratio must return identical results for identical inputs."""
        returns = [0.01, -0.005, 0.02, -0.01, 0.015]
        
        result1 = calculate_sharpe_ratio(returns)
        result2 = calculate_sharpe_ratio(returns)
        result3 = calculate_sharpe_ratio(returns)
        
        assert result1 == result2 == result3
    
    def test_max_drawdown_determinism(self):
        """Max drawdown must return identical results for identical inputs."""
        portfolio = {
            "2025-01-01": 10000.0,
            "2025-01-02": 10500.0,
            "2025-01-03": 9800.0,
            "2025-01-04": 11000.0,
        }
        
        dd1, start1, end1 = calculate_max_drawdown(portfolio)
        dd2, start2, end2 = calculate_max_drawdown(portfolio)
        
        assert (dd1, start1, end1) == (dd2, start2, end2)
    
    def test_all_functions_determinism(self):
        """All metrics functions must be deterministic."""
        portfolio = {
            "2025-01-01": 10000.0,
            "2025-01-02": 10100.0,
            "2025-01-03": 10200.0,
            "2025-01-04": 10050.0,
            "2025-01-05": 10300.0,
        }
        returns = [0.01, 0.01, -0.015, 0.025]
        
        # Run each function twice, verify identical results
        assert calculate_cumulative_return(portfolio) == calculate_cumulative_return(portfolio)
        assert calculate_annualized_return(portfolio) == calculate_annualized_return(portfolio)
        assert calculate_volatility(returns) == calculate_volatility(returns)
        assert calculate_win_rate(returns) == calculate_win_rate(returns)
        assert calculate_profit_loss_ratio(returns) == calculate_profit_loss_ratio(returns)


class TestDailyReturns:
    """Test calculate_daily_returns function."""
    
    def test_basic_calculation(self):
        """Test basic daily return calculation."""
        portfolio = {
            "2025-01-01": 10000.0,
            "2025-01-02": 10100.0,  # +1% return
            "2025-01-03": 10200.0,  # +0.99% return (100/10100)
        }
        
        returns = calculate_daily_returns(portfolio)
        
        assert len(returns) == 2
        assert abs(returns[0] - 0.01) < 1e-6  # 1% return
        assert abs(returns[1] - (100.0 / 10100.0)) < 1e-6  # Correct calculation
    
    def test_empty_portfolio(self):
        """Empty portfolio should return empty list."""
        assert calculate_daily_returns({}) == []
    
    def test_single_value(self):
        """Single value should return empty list (no returns to calculate)."""
        portfolio = {"2025-01-01": 10000.0}
        assert calculate_daily_returns(portfolio) == []


class TestSharpeRatio:
    """Test calculate_sharpe_ratio function."""
    
    def test_positive_sharpe(self):
        """Positive returns should yield positive Sharpe ratio."""
        returns = [0.01, 0.015, 0.02, 0.012, 0.018]
        
        sharpe = calculate_sharpe_ratio(returns)
        
        assert sharpe > 0
    
    def test_negative_sharpe(self):
        """Negative returns should yield negative Sharpe ratio."""
        returns = [-0.01, -0.015, -0.02, -0.012, -0.018]
        
        sharpe = calculate_sharpe_ratio(returns)
        
        assert sharpe < 0
    
    def test_zero_volatility(self):
        """Zero volatility should return 0."""
        returns = [0.01, 0.01, 0.01, 0.01]
        
        sharpe = calculate_sharpe_ratio(returns)
        
        assert sharpe == 0.0
    
    def test_empty_returns(self):
        """Empty returns should return 0."""
        assert calculate_sharpe_ratio([]) == 0.0
    
    def test_custom_risk_free_rate(self):
        """Custom risk-free rate should affect calculation."""
        returns = [0.01, 0.015, 0.02]
        
        sharpe1 = calculate_sharpe_ratio(returns, risk_free_rate=0.02)
        sharpe2 = calculate_sharpe_ratio(returns, risk_free_rate=0.05)
        
        assert sharpe1 != sharpe2


class TestMaxDrawdown:
    """Test calculate_max_drawdown function."""
    
    def test_drawdown_calculation(self):
        """Test basic drawdown calculation."""
        portfolio = {
            "2025-01-01": 10000.0,
            "2025-01-02": 12000.0,  # Peak
            "2025-01-03": 9000.0,   # Trough (-25% from peak)
            "2025-01-04": 10000.0,
        }
        
        max_dd, start, end = calculate_max_drawdown(portfolio)
        
        assert abs(max_dd - (-0.25)) < 1e-6  # -25% drawdown
        assert start == "2025-01-02"  # Peak date
        assert end == "2025-01-03"    # Trough date
    
    def test_no_drawdown(self):
        """Monotonically increasing portfolio should have zero drawdown."""
        portfolio = {
            "2025-01-01": 10000.0,
            "2025-01-02": 11000.0,
            "2025-01-03": 12000.0,
        }
        
        max_dd, _, _ = calculate_max_drawdown(portfolio)
        
        assert max_dd == 0.0
    
    def test_empty_portfolio(self):
        """Empty portfolio should return zero drawdown."""
        max_dd, start, end = calculate_max_drawdown({})
        
        assert max_dd == 0.0
        assert start == ""
        assert end == ""


class TestCumulativeReturn:
    """Test calculate_cumulative_return function."""
    
    def test_positive_return(self):
        """Test positive cumulative return."""
        portfolio = {
            "2025-01-01": 10000.0,
            "2025-01-05": 12000.0,  # 20% return
        }
        
        cum_return = calculate_cumulative_return(portfolio)
        
        assert abs(cum_return - 0.2) < 1e-6  # 20% return
    
    def test_negative_return(self):
        """Test negative cumulative return."""
        portfolio = {
            "2025-01-01": 10000.0,
            "2025-01-05": 8000.0,  # -20% return
        }
        
        cum_return = calculate_cumulative_return(portfolio)
        
        assert abs(cum_return - (-0.2)) < 1e-6  # -20% return
    
    def test_zero_return(self):
        """No change should yield zero return."""
        portfolio = {
            "2025-01-01": 10000.0,
            "2025-01-05": 10000.0,
        }
        
        cum_return = calculate_cumulative_return(portfolio)
        
        assert cum_return == 0.0


class TestAnnualizedReturn:
    """Test calculate_annualized_return function."""
    
    def test_one_year_period(self):
        """One year with 20% return should yield ~20% annualized."""
        portfolio = {
            "2025-01-01": 10000.0,
            "2026-01-01": 12000.0,  # 20% over 1 year
        }
        
        annual_return = calculate_annualized_return(portfolio)
        
        assert abs(annual_return - 0.2) < 0.01  # ~20% annualized
    
    def test_half_year_period(self):
        """6 months with 10% return should yield >20% annualized."""
        portfolio = {
            "2025-01-01": 10000.0,
            "2025-07-01": 11000.0,  # 10% over ~6 months
        }
        
        annual_return = calculate_annualized_return(portfolio)
        
        assert annual_return > 0.2  # Should be >20% when annualized


class TestVolatility:
    """Test calculate_volatility function."""
    
    def test_zero_volatility(self):
        """Constant returns should have zero volatility."""
        returns = [0.01, 0.01, 0.01, 0.01]
        
        vol = calculate_volatility(returns)
        
        assert vol == 0.0
    
    def test_positive_volatility(self):
        """Varying returns should have positive volatility."""
        returns = [0.01, -0.02, 0.03, -0.01, 0.02]
        
        vol = calculate_volatility(returns)
        
        assert vol > 0
    
    def test_empty_returns(self):
        """Empty returns should return zero."""
        assert calculate_volatility([]) == 0.0


class TestWinRate:
    """Test calculate_win_rate function."""
    
    def test_100_percent_wins(self):
        """All positive returns should yield 100% win rate."""
        returns = [0.01, 0.02, 0.03, 0.015]
        
        win_rate = calculate_win_rate(returns)
        
        assert win_rate == 1.0
    
    def test_0_percent_wins(self):
        """All negative returns should yield 0% win rate."""
        returns = [-0.01, -0.02, -0.03, -0.015]
        
        win_rate = calculate_win_rate(returns)
        
        assert win_rate == 0.0
    
    def test_50_percent_wins(self):
        """Half positive, half negative should yield 50% win rate."""
        returns = [0.01, -0.01, 0.02, -0.02]
        
        win_rate = calculate_win_rate(returns)
        
        assert win_rate == 0.5


class TestProfitLossRatio:
    """Test calculate_profit_loss_ratio function."""
    
    def test_basic_pl_ratio(self):
        """Test basic profit/loss ratio calculation."""
        returns = [0.02, 0.03, -0.01, -0.01]  # Avg profit: 0.025, Avg loss: 0.01
        
        pl_ratio = calculate_profit_loss_ratio(returns)
        
        assert abs(pl_ratio - 2.5) < 1e-6  # 0.025 / 0.01 = 2.5
    
    def test_no_losses(self):
        """No losses should return 0."""
        returns = [0.01, 0.02, 0.03]
        
        pl_ratio = calculate_profit_loss_ratio(returns)
        
        assert pl_ratio == 0.0
    
    def test_no_profits(self):
        """No profits should return 0."""
        returns = [-0.01, -0.02, -0.03]
        
        pl_ratio = calculate_profit_loss_ratio(returns)
        
        assert pl_ratio == 0.0


class TestEdgeCases:
    """Test edge cases and error handling."""
    
    def test_negative_portfolio_values(self):
        """Negative values should not crash (though unrealistic)."""
        portfolio = {
            "2025-01-01": -1000.0,
            "2025-01-02": -500.0,
        }
        
        # Should not raise exceptions
        calculate_cumulative_return(portfolio)
        calculate_max_drawdown(portfolio)
    
    def test_very_small_values(self):
        """Very small values should be handled correctly."""
        returns = [1e-10, 2e-10, -1e-10]
        
        sharpe = calculate_sharpe_ratio(returns)
        vol = calculate_volatility(returns)
        
        assert isinstance(sharpe, float)
        assert isinstance(vol, float)
    
    def test_very_large_values(self):
        """Very large values should be handled correctly."""
        portfolio = {
            "2025-01-01": 1e15,
            "2025-01-02": 1.1e15,
        }
        
        cum_return = calculate_cumulative_return(portfolio)
        
        assert abs(cum_return - 0.1) < 1e-6


class TestNoPureBehavior:
    """Test that functions have no side effects."""
    
    def test_input_not_modified(self):
        """Input data structures should not be modified."""
        portfolio = {
            "2025-01-01": 10000.0,
            "2025-01-02": 11000.0,
        }
        portfolio_copy = portfolio.copy()
        
        calculate_cumulative_return(portfolio)
        calculate_max_drawdown(portfolio)
        
        assert portfolio == portfolio_copy
    
    def test_returns_not_modified(self):
        """Input returns list should not be modified."""
        returns = [0.01, 0.02, 0.03]
        returns_copy = returns.copy()
        
        calculate_sharpe_ratio(returns)
        calculate_volatility(returns)
        calculate_win_rate(returns)
        
        assert returns == returns_copy
