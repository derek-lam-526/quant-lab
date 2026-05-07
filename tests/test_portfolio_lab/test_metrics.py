from __future__ import annotations

import warnings

import polars as pl

from quantlab.portfolio_lab.metrics import ann_return_from_returns, cagr


def test_cagr_handles_zero_or_negative_terminal_equity_without_warning() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert cagr(pl.Series([100.0, 0.0])) == -1.0
        assert cagr(pl.Series([100.0, -5.0])) == -1.0


def test_annual_return_handles_non_positive_compound_growth_without_warning() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert ann_return_from_returns(pl.Series([0.1, -1.2, 0.05])) == -1.0
