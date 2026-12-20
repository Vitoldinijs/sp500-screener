"""Test suite — runs standalone (`python tests/test_screener.py`) or under pytest.

Covers the things that would silently corrupt results if they broke:
accounting identities, the no-lookahead execution rule, filter and scoring
correctness, and the learning module's guardrails.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from screener import allocation, evaluation, factors, learn, lifecycle, pipeline, portfolio, scoring, universe  # noqa: E402
from screener.data import macro as macro_mod  # noqa: E402
from screener import regime as regime_mod  # noqa: E402
from screener import macro_factors as macro_fac  # noqa: E402
from screener.config import Config  # noqa: E402
from screener.data import fundamentals as fund_mod  # noqa: E402
from screener.data import prices as price_mod  # noqa: E402
from scripts import backtest as backtest_mod  # noqa: E402
from tests import synthetic  # noqa: E402
from tests import edgar_fixtures as efx  # noqa: E402
from screener.data import edgar as edgar_mod  # noqa: E402

TOL = 1e-6


def _weights_sum_tol(weights) -> float:
    """How far renormalised weights may sum from 1 and still be correct.

    The backtest rounds each renormalised weight to 6 decimals, so each
    carries up to 5e-7 of rounding residue. Seven weights can land a full
    1e-6 off — exactly on a 1e-6 tolerance, where the outcome then depends
    on how the interpreter adds floats: Python 3.12+ uses compensated
    summation and lands just under, 3.11 adds naively and lands just over.
    CI runs 3.11, so that test failed there and passed everywhere else.
    """
    return len(weights) * 5e-7 + 1e-12


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _cfg() -> Config:
    return Config.load(ROOT / "config.yml")


def _fixture(n=60, days=520):
    uni = synthetic.make_universe(n)
    px = synthetic.make_prices(uni, days=days)
    fund = synthetic.make_fundamentals(uni, px)
    return uni, px, fund


# ---------------------------------------------------------------------------
# factor maths
# ---------------------------------------------------------------------------
def test_rsi_bounds_and_direction():
    up = pd.Series(np.linspace(100, 200, 60))
    down = pd.Series(np.linspace(200, 100, 60))
    flat = pd.Series([100.0] * 60)

    r_up, r_down, r_flat = factors.rsi(up), factors.rsi(down), factors.rsi(flat)
    assert 95 <= r_up <= 100, f"monotonic rise should pin RSI near 100, got {r_up}"
    assert 0 <= r_down <= 5, f"monotonic fall should pin RSI near 0, got {r_down}"
    assert abs(r_flat - 50.0) < TOL, f"flat series should give RSI 50, got {r_flat}"
    assert np.isnan(factors.rsi(pd.Series([1.0, 2.0])))  # too short


def test_return_windows_are_exact():
    # geometric series: each bar +10%
    s = pd.Series([100 * (1.1 ** i) for i in range(30)])
    assert abs(factors._ret(s, 1) - 0.10) < 1e-9
    assert abs(factors._ret(s, 5) - (1.1 ** 5 - 1)) < 1e-9
    # skip=1 must end one bar earlier
    assert abs(factors._ret(s, 5, skip=1) - (1.1 ** 5 - 1)) < 1e-9
    assert np.isnan(factors._ret(s, 100))


def test_price_factors_respect_asof():
    """Factors computed as-of an early date must not see later prices."""
    uni, px, _ = _fixture(n=12, days=400)
    close = price_mod.to_wide(px, "close")
    cut = close.index[300]

    full = factors.price_factors(close, asof=cut)
    truncated = factors.price_factors(close.loc[close.index <= cut])
    pd.testing.assert_frame_equal(
        full.sort_index(), truncated.sort_index(), check_exact=False, rtol=1e-9
    )
    # and the reported last close is the one at the cut, not the newest bar
    for t in full.index[:5]:
        assert abs(full.loc[t, "last_close"] - close.loc[cut, t]) < 1e-9


def test_missing_todays_bar_triggers_stooq_fallback():
    """A liquid ticker with clean history but no bar for *today* specifically
    must still trigger the Stooq fallback.

    Regression test for a real bug: "missing" used to mean "has zero rows
    anywhere in the ~420-day lookback", which a name with 400+ good days and
    a merely-not-yet-published latest close will never satisfy — so the
    fallback silently never fired for exactly the case that matters most
    (today's bar, which is the one fill_pending actually needs).
    """
    end = date(2026, 9, 8)
    all_dates = pd.date_range(end - pd.Timedelta(days=5), end, freq="D")

    def fake_yf(tickers, start, end_):
        rows = []
        for t in tickers:
            for d in all_dates:
                if t == "AAA" and d == pd.Timestamp(end):
                    continue  # AAA's *today* bar "isn't published yet"
                rows.append({"date": d, "ticker": t, "open": 10.0, "high": 10.0,
                             "low": 10.0, "close": 10.0, "volume": 1000})
        return pd.DataFrame(rows)

    def fake_stooq(tickers, start, end_):
        return pd.DataFrame([
            {"date": pd.Timestamp(end), "ticker": t, "open": 11.0, "high": 11.0,
             "low": 11.0, "close": 11.0, "volume": 500}
            for t in tickers
        ])

    orig_yf, orig_stooq = price_mod._download_yfinance, price_mod._download_stooq
    price_mod._download_yfinance, price_mod._download_stooq = fake_yf, fake_stooq
    try:
        with tempfile.TemporaryDirectory() as td:
            df = price_mod.get_prices(
                ["AAA", "BBB"], Path(td) / "prices.csv.gz",
                lookback_days=5, provider="yfinance", allow_network=True, asof=end,
            )
    finally:
        price_mod._download_yfinance, price_mod._download_stooq = orig_yf, orig_stooq

    today = df[df["date"] == pd.Timestamp(end)]
    assert set(today["ticker"]) == {"AAA", "BBB"}, \
        "AAA should have been backfilled from Stooq for today's date"
    assert float(today.loc[today["ticker"] == "AAA", "close"].iloc[0]) == 11.0


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------
def test_zscore_and_winsorize():
    s = pd.Series([1, 2, 3, 4, 5, 1000.0])
    w = scoring.winsorize(s, 0.02)
    assert w.max() < 1000.0, "winsorize must pull in the outlier"

    z = scoring.zscore(pd.Series([10.0, 20.0, 30.0]))
    assert abs(z.mean()) < TOL and abs(z.std(ddof=0) - 1.0) < TOL
    # constant input must not produce NaN/inf
    zc = scoring.zscore(pd.Series([5.0, 5.0, 5.0]))
    assert zc.notna().all() and (zc == 0).all()


def test_direction_signs_are_applied():
    """Cheaper P/E and higher ROE must both push the score up."""
    cfg = _cfg()
    uni, px, fund = _fixture(n=40)
    metrics = factors.build_metrics(px, fund, uni)
    scored = scoring.score(metrics, cfg)
    pool = scored[scored["eligible"]].dropna(subset=["z_pe_ratio", "pe_ratio"])
    assert len(pool) > 10
    # z_pe_ratio is sign-flipped, so it must correlate NEGATIVELY with raw P/E
    corr = pool["z_pe_ratio"].corr(pool["pe_ratio"])
    assert corr < -0.8, f"P/E direction not inverted (corr={corr:.3f})"
    pool_roe = scored[scored["eligible"]].dropna(subset=["z_roe", "roe"])
    assert pool_roe["z_roe"].corr(pool_roe["roe"]) > 0.8


def test_filters_exclude_and_explain():
    cfg = _cfg()
    uni, px, fund = _fixture(n=30)
    metrics = factors.build_metrics(px, fund, uni)
    metrics.loc[metrics.index[0], "last_close"] = 1.0          # penny stock
    metrics.loc[metrics.index[1], "market_cap"] = 1.0e8        # too small
    metrics.loc[metrics.index[2], "history_days"] = 10         # too short

    out = scoring.apply_filters(metrics, cfg)
    for i, expected in enumerate(["price", "market cap", "history"]):
        row = out.iloc[i]
        assert not row["eligible"], f"row {i} should be filtered out"
        assert expected in row["exclude_reason"], \
            f"row {i}: expected reason about {expected!r}, got {row['exclude_reason']!r}"
    assert (out["eligible"] & (out["exclude_reason"] != "")).sum() == 0


def test_missing_mandatory_entry_safety_data_fails_closed():
    cfg = _cfg()
    uni, px, fund = _fixture(n=30)
    metrics = factors.build_metrics(px, fund, uni)
    metrics.loc[metrics.index[0], "dollar_volume"] = np.nan
    # Keep the other core filters satisfied so the intended failure reason
    # is deterministic even when a synthetic sample happens to be illiquid.
    metrics.loc[metrics.index[1], "dollar_volume"] = float(cfg.filters["min_dollar_volume"]) * 2
    metrics.loc[metrics.index[1], "market_cap"] = np.nan

    out = scoring.apply_filters(metrics, cfg)
    assert not bool(out.iloc[0]["eligible"])
    assert "liquidity data unavailable" in out.iloc[0]["exclude_reason"]
    assert not bool(out.iloc[1]["eligible"])
    assert "market cap unavailable" in out.iloc[1]["exclude_reason"]

    # If the provider omits the entire column, the configured market-cap
    # filter remains active rather than disappearing silently.
    no_cap = scoring.apply_filters(metrics.drop(columns=["market_cap"]), cfg)
    assert not no_cap["eligible"].any()
    assert not no_cap["eligible"].any()
    assert no_cap["exclude_reason"].str.contains("market cap unavailable").any()


def test_allocation_multiplier_and_entry_notional_follow_rank_strength():
    cfg = _cfg()
    weak = allocation.allocation_multiplier(0.0, cfg.strategy)
    strong = allocation.allocation_multiplier(1.0, cfg.strategy)
    assert strong > weak
    assert abs(weak - cfg.strategy["allocation_min_multiplier"]) < TOL
    assert abs(strong - cfg.strategy["allocation_max_multiplier"]) < TOL

    def queued_notional(weight):
        state = portfolio.PortfolioState.new(10_000.0)
        ladder = portfolio.Ladder(cfg, state)
        order = ladder.schedule_entry(
            [{"ticker": "AAA", "sector": "Tech", "composite": 1.0,
              "allocation_weight": weight, "last_close": 100.0}],
            signal_date=date(2025, 1, 2),
        )
        assert order is not None
        return order["notional"]

    assert queued_notional(strong) > queued_notional(weak)


def test_new_entries_obey_single_name_and_sector_exposure_caps():
    cfg = _cfg()
    cfg.strategy["max_concurrent_positions"] = 3
    cfg.strategy["max_position_pct_equity"] = 0.08
    cfg.strategy["max_sector_pct_equity"] = 0.25

    def make_state():
        state = portfolio.PortfolioState.new(10_000.0)
        state.cash = 8_000.0
        state.positions = [
            {"trade_id": 1, "ticker": "AAA", "sector": "Tech",
             "shares": 10.0, "entry_price": 100.0, "cost_basis": 1_000.0,
             "last_value": 1_000.0, "allocation_weight": 0.6, "entry_bar": 0},
            {"trade_id": 2, "ticker": "BBB", "sector": "Tech",
             "shares": 10.0, "entry_price": 100.0, "cost_basis": 1_000.0,
             "last_value": 1_000.0, "allocation_weight": 0.6, "entry_bar": 0},
        ]
        state.next_trade_id = 3
        return state

    top_pick = {"ticker": "CCC", "sector": "Health Care", "composite": 2.0,
                "allocation_weight": 1.8, "last_close": 100.0}
    other_sector = portfolio.Ladder(cfg, make_state()).schedule_entry([top_pick])
    assert other_sector is not None
    assert other_sector["notional"] <= 800.0 + 0.01

    same_sector = portfolio.Ladder(cfg, make_state()).schedule_entry(
        [{**top_pick, "sector": "Tech"}]
    )
    assert same_sector is not None
    assert same_sector["notional"] <= 500.0 + 0.01, (
        "the $2,000 held in Tech leaves only $500 under a 25% sector cap"
    )


def test_rebalance_targets_obey_single_name_and_sector_caps():
    cfg = _cfg()
    cfg.strategy["max_concurrent_positions"] = 4
    cfg.strategy["max_position_pct_equity"] = 0.20
    cfg.strategy["max_sector_pct_equity"] = 0.25
    state = portfolio.PortfolioState.new(10_000.0)
    state.cash = 4_000.0
    state.bar_count = 20
    state.positions = [
        {"trade_id": 1, "ticker": "AAA", "sector": "Tech", "shares": 15.0,
         "entry_price": 100.0, "cost_basis": 1_500.0, "last_value": 1_500.0,
         "allocation_weight": 1.0, "entry_bar": 0},
        {"trade_id": 2, "ticker": "BBB", "sector": "Tech", "shares": 15.0,
         "entry_price": 100.0, "cost_basis": 1_500.0, "last_value": 1_500.0,
         "allocation_weight": 1.0, "entry_bar": 0},
        {"trade_id": 3, "ticker": "CCC", "sector": "Health Care", "shares": 15.0,
         "entry_price": 100.0, "cost_basis": 1_500.0, "last_value": 1_500.0,
         "allocation_weight": 1.0, "entry_bar": 0},
        {"trade_id": 4, "ticker": "DDD", "sector": "Energy", "shares": 15.0,
         "entry_price": 100.0, "cost_basis": 1_500.0, "last_value": 1_500.0,
         "allocation_weight": 1.0, "entry_bar": 0},
    ]
    scored = pd.DataFrame(
        {"eligible": [True] * 4, "composite": [4.0, 3.0, 2.0, 1.0],
         "rank": [1, 2, 3, 4], "exclude_reason": [""] * 4},
        index=["AAA", "BBB", "CCC", "DDD"],
    )
    ladder = portfolio.Ladder(cfg, state)
    targets = ladder._position_target_values(scored, pending_sell_ids=set())
    tech_target = targets[1] + targets[2]
    assert tech_target <= 2_500.0 + 0.01
    assert all(value <= 2_000.0 + 0.01 for value in targets.values())


def _full_book(cfg, n=4, value=2_500.0):
    state = portfolio.PortfolioState.new(10_000.0)
    state.cash = 10_000.0 - n * value
    state.bar_count = 20
    state.positions = [
        {"trade_id": i + 1, "ticker": t, "sector": "Tech", "shares": value / 100.0,
         "entry_price": 100.0, "cost_basis": value, "last_value": value,
         "allocation_weight": 1.0, "entry_bar": 0}
        for i, t in enumerate(["AAA", "BBB", "CCC", "DDD"][:n])]
    return state


def test_regime_trims_an_overinvested_book_to_target_pro_rata():
    """The 2026-11-20 case: target 59%, book 100% invested, nothing sold."""
    cfg = _cfg()
    cfg._d["regime"]["trim_above_target"] = True
    cfg._d["regime"]["trim_band"] = 0.10
    state = _full_book(cfg)
    ladder = portfolio.Ladder(cfg, state)
    ladder.set_exposure(0.59)
    orders = ladder.schedule_exposure_trim()
    assert len(orders) == 4
    assert all(o["side"] == "REBALANCE" and o["action"] == "reduce" for o in orders)
    assert abs(sum(o["target_value"] for o in orders) - 5_900.0) < 1.0
    # Pro rata: every holding cut by the same fraction.
    assert len({o["target_value"] for o in orders}) == 1

    # Executed at the next open, the book lands on the target.
    bar = pd.DataFrame({"open": [100.0] * 4, "close": [100.0] * 4},
                       index=["AAA", "BBB", "CCC", "DDD"])
    ladder.fill_pending(bar, date(2026, 11, 23))
    ladder.mark_to_market(bar)
    assert abs(state.positions_value() / state.equity() - 0.59) < 0.01


def test_regime_trim_has_a_band_and_can_be_switched_off():
    cfg = _cfg()
    cfg._d["regime"]["trim_above_target"] = True
    cfg._d["regime"]["trim_band"] = 0.10
    ladder = portfolio.Ladder(cfg, _full_book(cfg))
    ladder.set_exposure(0.92)            # 100% invested, within 10 points
    assert ladder.schedule_exposure_trim() == []
    cfg._d["regime"]["trim_above_target"] = False
    ladder = portfolio.Ladder(cfg, _full_book(cfg))
    ladder.set_exposure(0.30)
    assert ladder.schedule_exposure_trim() == []


def test_resizes_cannot_buy_back_what_the_regime_trimmed():
    """Increases now respect the exposure ceiling, like new entries."""
    cfg = _cfg()
    state = _full_book(cfg, value=1_500.0)    # 60% invested, 40% cash
    ladder = portfolio.Ladder(cfg, state)
    ladder.set_exposure(0.60)
    scored = pd.DataFrame(
        {"eligible": [True] * 4, "composite": [4.0, 3.0, 2.0, 1.0],
         "rank": [1, 2, 3, 4], "exclude_reason": [""] * 4},
        index=["AAA", "BBB", "CCC", "DDD"])
    orders = ladder.schedule_rebalances(scored)
    added = sum(o["notional"] for o in orders if o["action"] == "increase")
    removed = sum(o["current_value"] - o["target_value"]
                  for o in orders if o["action"] == "reduce")
    assert added <= removed + 1.0, (
        f"resizes added {added:.0f} of exposure above the 60% ceiling")


def test_leverage_cap_is_set_per_sector():
    """One flat 4x cap removed nearly every utility and REIT."""
    cfg = _cfg()
    # One name that passes every other filter, copied six times with only
    # sector and leverage changed: the filter records the FIRST failing
    # reason, so a thin frame would fail on price data before leverage was
    # ever looked at and every assertion below would pass by accident.
    template = {
        "last_close": 100.0, "history_days": 500, "volatility": 0.25,
        "dollar_volume": 5e8, "market_cap": 5e10, "pe_ratio": 15.0,
        "pb_ratio": 2.0, "ps_ratio": 2.0, "ev_ebitda": 10.0, "fcf_yield": 0.05,
        "roe": 0.15, "gross_margin": 0.4, "net_margin": 0.1,
        "revenue_growth": 0.05, "earnings_growth": 0.05,
        "earnings_surprise_pct": 0.02, "mom_12m_1m": 0.1,
    }
    names = ["UT1", "UT2", "RE1", "IND1", "FIN1", "IND2"]
    m = pd.DataFrame([template] * len(names), index=names)
    m["sector"] = ["Utilities", "Utilities", "Real Estate", "Industrials",
                   "Financials", "Industrials"]
    m["net_debt_ebitda"] = [6.0, 7.5, 7.5, 6.0, 25.0, 3.0]
    out = scoring.apply_filters(m, cfg)
    assert out.loc["IND2", "eligible"], (
        f"template must pass every filter: {out.loc['IND2', 'exclude_reason']!r}")
    reason = out["exclude_reason"].fillna("").astype(str)
    lev = reason.str.contains("leverage")
    assert not lev["UT1"], "a utility at 6x is ordinary"
    assert lev["UT2"], "a utility at 7.5x is not"
    assert not lev["RE1"], "a REIT at 7.5x is within its sector's cap"
    assert lev["IND1"], "the global 4x cap still applies elsewhere"
    assert not lev["FIN1"], "financials have no leverage test"
    assert not lev["IND2"]


def test_vol_adjusted_momentum_prefers_the_steadier_trend():
    """Same 12-1 return, very different paths: the steady one ranks higher."""
    days = pd.bdate_range("2023-01-02", periods=400)
    rng = np.random.default_rng(4)
    drift = np.full(len(days), 0.0008)
    steady = 100 * np.exp(np.cumsum(drift + rng.normal(0, 0.004, len(days))))
    noisy = 100 * np.exp(np.cumsum(drift + rng.normal(0, 0.03, len(days))))
    close = pd.DataFrame({"STEADY": steady, "NOISY": noisy}, index=days)
    m = factors.price_factors(close)
    assert np.isfinite(m.loc["STEADY", "mom_12m_1m_va"])
    assert m.loc["STEADY", "mom_12m_1m_va"] > m.loc["NOISY", "mom_12m_1m_va"]
    assert m.loc["STEADY", "volatility"] < m.loc["NOISY", "volatility"]


def _reference_factors(close: pd.DataFrame, volume: pd.DataFrame, ticker: str) -> dict:
    """The original per-Series pandas computation, kept as an oracle."""
    col_full = close[ticker].dropna()
    col = col_full.tail(factors.WINDOW_ROWS)
    last = float(col.iloc[-1])
    rets = col.pct_change().dropna()
    aligned = (close[ticker] * volume[ticker]).dropna()
    return {
        "above_ma50": last / float(col.tail(50).mean()) - 1.0,
        "above_ma200": last / float(col.tail(200).mean()) - 1.0,
        "volatility": float(rets.tail(60).std() * np.sqrt(252)),
        "dist_52w_high": last / float(col.tail(252).max()) - 1.0,
        "mom_12m_1m": float(col.iloc[-22] / col.iloc[-253] - 1.0),
        "dollar_volume": float(aligned.tail(20).mean()),
        "rsi14": factors.rsi(col_full, 14),
        "macd_hist": factors.macd_hist(col_full),
    }


def test_fast_price_factors_are_bit_identical_to_the_series_version():
    """The numpy/vectorised path must not move a single value.

    Same promise as the earlier replay speed-up: faster, never different.
    Covers late listings, delistings, gaps inside a history (which must take
    the per-series RSI/MACD path) and volume with missing rows and columns.
    """
    rng = np.random.default_rng(12)
    idx = pd.bdate_range("2019-01-01", periods=700)
    n = 40
    close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.015, (len(idx), n)), axis=0)),
                         index=idx, columns=[f"T{i}" for i in range(n)])
    close.iloc[:200, :8] = np.nan                       # listed late
    close.iloc[-30:, 8:12] = np.nan                     # delisted
    for j in range(12, 20):                             # interior gaps
        close.iloc[rng.integers(300, 650, size=4), j] = np.nan
    volume = pd.DataFrame(rng.uniform(1e5, 1e7, (len(idx), n)), index=idx, columns=close.columns)
    volume.iloc[rng.integers(0, 700, 60), rng.integers(0, n, 60)] = np.nan
    fast = factors.price_factors(close, volume)
    for ticker in close.columns:
        ref = _reference_factors(close, volume, ticker)
        for key, want in ref.items():
            got = fast.loc[ticker, key]
            assert (np.isnan(want) and np.isnan(got)) or got == want, (
                f"{ticker} {key}: {got!r} != {want!r}")


def test_size_band_has_a_point_in_time_upper_bound():
    cfg = _cfg()
    cfg._d["filters"]["min_market_cap"] = 3e8
    cfg._d["filters"]["max_market_cap"] = 1e10
    template = {
        "last_close": 100.0, "history_days": 500, "volatility": 0.25,
        "dollar_volume": 5e8, "pe_ratio": 15.0, "pb_ratio": 2.0,
        "ps_ratio": 2.0, "ev_ebitda": 10.0, "fcf_yield": 0.05, "roe": 0.15,
        "gross_margin": 0.4, "net_margin": 0.1, "revenue_growth": 0.05,
        "earnings_growth": 0.05, "earnings_surprise_pct": 0.02,
        "net_debt_ebitda": 1.0, "sector": "Industrials",
    }
    m = pd.DataFrame([template] * 3, index=["TINY", "MID", "HUGE"])
    m["market_cap"] = [1e8, 2e9, 5e10]
    out = scoring.apply_filters(m, cfg)
    assert out.loc["MID", "eligible"]
    assert out.loc["TINY", "exclude_reason"] == "market cap too small"
    assert out.loc["HUGE", "exclude_reason"] == "market cap too large"


def test_single_stock_cap_bounds_the_strongest_conviction():
    """The per-name ceiling is what sets the minimum number of holdings.

    A maximum-conviction pick (weight 1.8 against an empty book, so 1.8x the
    base target) must still be clipped to max_position_pct_equity. At 25%
    that is what guarantees at least four holdings.
    """
    cfg = _cfg()
    cap = float(cfg.strategy["max_position_pct_equity"])
    assert abs(cap - 0.25) < TOL, "config changed; update this expectation"
    state = portfolio.PortfolioState.new(10_000.0)
    order = portfolio.Ladder(cfg, state).schedule_entry(
        [{"ticker": "AAA", "sector": "Tech", "composite": 2.0,
          "allocation_weight": 1.8, "last_close": 100.0}]
    )
    assert order is not None
    assert abs(order["notional"] - 10_000.0 * cap) < 0.02
    assert round(1.0 / cap) == 4, "a 25% ceiling implies a 4-position minimum"


def test_drawdown_breaker_cancels_pending_buys_without_liquidating_positions():
    cfg = _cfg()
    cfg.strategy["max_concurrent_positions"] = 3
    cfg.strategy["max_portfolio_drawdown_pct"] = 0.20
    cfg.strategy["drawdown_resume_below_pct"] = 0.12
    state = portfolio.PortfolioState.new(10_000.0)
    state.cash = 2_000.0
    state.peak_equity = 10_000.0
    state.positions = [{
        "trade_id": 1, "ticker": "AAA", "sector": "Tech", "shares": 80.0,
        "entry_date": "2025-01-01", "entry_price": 100.0, "cost_basis": 8_000.0,
        "last_value": 8_000.0, "last_price": 100.0, "entry_bar": 0,
        "allocation_weight": 1.0, "bars_held": 0,
    }]
    state.pending_orders = [{
        "side": "BUY", "ticker": "BBB", "sector": "Health Care",
        "notional": 1_000.0, "retries": 0,
    }]
    ladder = portfolio.Ladder(cfg, state)
    bar = pd.DataFrame(
        {"open": [75.0, 50.0], "close": [75.0, 50.0]},
        index=["AAA", "BBB"],
    )
    result = ladder.run_day(
        bar, date(2025, 1, 2),
        shortlist=[{"ticker": "CCC", "sector": "Energy", "composite": 1.0}],
    )
    assert state.drawdown_paused
    assert abs(state.current_drawdown_pct - 0.20) < TOL
    assert [p["ticker"] for p in state.positions] == ["AAA"]
    assert not any(o.get("side") == "BUY" for o in state.pending_orders)
    assert any(e.get("event") == "order_cancelled" for e in result["events"])
    assert any(e.get("event") == "drawdown_protection_activated" for e in result["events"])


def test_drawdown_breaker_resumes_only_after_recovery_below_hysteresis_level():
    cfg = _cfg()
    cfg.strategy["max_concurrent_positions"] = 3
    cfg.strategy["max_position_pct_equity"] = 0.15
    cfg.strategy["max_portfolio_drawdown_pct"] = 0.20
    cfg.strategy["drawdown_resume_below_pct"] = 0.12
    state = portfolio.PortfolioState.new(10_000.0)
    state.cash = 2_000.0
    state.peak_equity = 10_000.0
    state.current_drawdown_pct = 0.15
    state.drawdown_paused = True
    state.drawdown_pause_date = "2025-01-01"
    state.positions = [{
        "trade_id": 1, "ticker": "AAA", "sector": "Tech", "shares": 70.0,
        "entry_date": "2025-01-01", "entry_price": 100.0, "cost_basis": 6_500.0,
        "last_value": 6_500.0, "last_price": 92.8571, "entry_bar": 0,
        "allocation_weight": 1.0, "bars_held": 0,
    }]
    ladder = portfolio.Ladder(cfg, state)
    bar = pd.DataFrame(
        {"open": [6900.0 / 70.0, 100.0], "close": [6900.0 / 70.0, 100.0]},
        index=["AAA", "BBB"],
    )
    result = ladder.run_day(
        bar, date(2025, 1, 2),
        shortlist=[{"ticker": "BBB", "sector": "Health Care",
                    "composite": 2.0, "allocation_weight": 1.8}],
    )
    assert not state.drawdown_paused
    assert state.current_drawdown_pct <= 0.12
    assert any(o.get("side") == "BUY" and o.get("ticker") == "BBB"
               for o in state.pending_orders)
    assert any(e.get("event") == "drawdown_protection_resumed" for e in result["events"])


def test_composite_renormalises_over_missing_blocks():
    """A name missing a whole block must not be silently penalised to zero."""
    cfg = _cfg()
    uni, px, fund = _fixture(n=40)
    fund.loc[fund.index[:5], ["revenue_growth", "earnings_growth"]] = np.nan
    metrics = factors.build_metrics(px, fund, uni)
    scored = scoring.score(metrics, cfg)
    pool = scored[scored["eligible"]]
    assert pool["composite"].notna().sum() > 20
    assert np.isfinite(pool["composite"]).all()
    # blocks_used must reflect the missing growth block for the doctored names
    doctored = [t for t in fund["ticker"].iloc[:5] if t in pool.index]
    if doctored:
        assert pool.loc[doctored, "blocks_used"].max() <= len(cfg["metric_blocks"]) - 1


def test_scoring_produces_auditable_ranked_candidates_without_horizon_labels():
    """Scoring is tested independently of any fixed forward-return horizon."""
    cfg = _cfg()
    uni, px, fund = _fixture(n=90, days=430)
    cut = price_mod.to_wide(px, "close").index[-1]

    metrics = factors.build_metrics(px, fund, uni, asof=cut)
    scored = scoring.score(metrics, cfg)
    pool = scored[scored["eligible"] & scored["composite"].notna()]

    assert len(pool) >= 20
    assert pool["composite"].notna().all()
    assert pool["rank"].notna().all()
    assert pool["rank"].min() == 1
    assert pool.sort_values("rank")["composite"].is_monotonic_decreasing
    assert any(c.startswith("block_") for c in pool.columns)


def test_pick_candidate_respects_portfolio_constraints():
    cfg = _cfg()
    uni, px, fund = _fixture(n=50)
    metrics = factors.build_metrics(px, fund, uni)
    scored = scoring.score(metrics, cfg)

    full = scoring.pick_candidate(scored, set(), {}, cfg)
    assert full, "should produce a shortlist"
    top = full[0]["ticker"]

    # holding the winner must remove it
    without = scoring.pick_candidate(scored, {top}, {}, cfg)
    assert all(c["ticker"] != top for c in without)

    # a saturated sector must be skipped
    top_sector = full[0]["sector"]
    cap = int(cfg.strategy["max_positions_per_sector"])
    capped = scoring.pick_candidate(scored, set(), {top_sector: cap}, cfg)
    assert all(c["sector"] != top_sector for c in capped)


# ---------------------------------------------------------------------------
# portfolio engine
# ---------------------------------------------------------------------------
def test_orders_fill_at_next_open_not_signal_close():
    """The core no-lookahead guarantee."""
    cfg = _cfg()
    state = portfolio.PortfolioState.new(10_000.0)
    ladder = portfolio.Ladder(cfg, state)

    day1 = pd.DataFrame({"open": [100.0], "close": [110.0]}, index=["AAA"])
    ladder.run_day(day1, date(2025, 1, 2),
                   shortlist=[{"ticker": "AAA", "sector": "Tech",
                               "composite": 1.0, "last_close": 110.0}])
    assert len(state.positions) == 0, "entry must not execute on the signal day"
    assert len(state.pending_orders) == 1

    day2 = pd.DataFrame({"open": [120.0], "close": [130.0]}, index=["AAA"])
    ladder.run_day(day2, date(2025, 1, 3))
    assert len(state.positions) == 1
    pos = state.positions[0]
    slip = 1 + cfg.strategy["slippage_bps"] / 10_000
    assert abs(pos["entry_price"] - 120.0 * slip) < 1e-6, (
        f"must fill at day-2 open (120), got {pos['entry_price']}"
    )
    assert pos["entry_price"] != 110.0, "must never fill at the signal close"


def test_rebalancing_moves_capital_toward_higher_ranked_positions():
    cfg = _cfg()
    state = portfolio.PortfolioState.new(10_000.0)
    ladder = portfolio.Ladder(cfg, state)
    bar = pd.DataFrame({"open": [100.0, 100.0], "close": [100.0, 100.0]},
                       index=["AAA", "BBB"])
    ladder.run_day(
        bar.loc[["AAA"]], date(2025, 1, 2),
        shortlist=[{"ticker": "AAA", "sector": "Tech", "composite": 0.5,
                    "allocation_weight": 1.0, "last_close": 100.0}],
    )
    ladder.run_day(bar.loc[["AAA"]], date(2025, 1, 3))
    initial_shares = state.positions[0]["shares"]

    ranks = pd.DataFrame(
        {"eligible": [True, True], "composite": [1.0, 0.5], "rank": [1, 2]},
        index=["AAA", "BBB"],
    )
    for i in range(5):
        ladder.run_day(bar, (pd.Timestamp("2025-01-04") + pd.Timedelta(days=i)).date(),
                       scored=ranks)
    queued = [o for o in state.pending_orders if o.get("side") == "REBALANCE"]
    assert queued, "a materially underweight, top-ranked position should be increased"
    assert any(o.get("action") == "increase" for o in queued)

    ladder.run_day(bar, date(2025, 1, 9), scored=ranks)
    assert state.positions[0]["shares"] > initial_shares
    assert state.cash >= -0.01
    assert state.positions[0]["cumulative_cost_basis"] >= state.positions[0]["cost_basis"]


def test_partial_rebalance_is_included_in_the_final_trade_outcome():
    cfg = _cfg()
    state = portfolio.PortfolioState.new(10_000.0)
    ladder = portfolio.Ladder(cfg, state)
    bar = pd.DataFrame({"open": [100.0], "close": [100.0]}, index=["AAA"])
    ladder.run_day(
        bar, date(2025, 1, 2),
        shortlist=[{"ticker": "AAA", "sector": "Tech", "composite": 0.5,
                    "allocation_weight": 1.0, "last_close": 100.0}],
    )
    ladder.run_day(bar, date(2025, 1, 3))
    pos = state.positions[0]
    total_bought = pos["total_shares_bought"]
    ladder._execute_rebalance(
        {"side": "REBALANCE", "trade_id": pos["trade_id"],
         "target_value": pos["last_value"] * 0.5, "allocation_weight": 0.8},
        100.0, date(2025, 1, 4),
    )
    expected_proceeds = pos["cumulative_exit_proceeds"]
    state.pending_orders.append(
        {"side": "SELL", "ticker": "AAA", "trade_id": pos["trade_id"],
         "reason": "test close", "notional": 0.0}
    )
    ladder.fill_pending(bar, date(2025, 1, 5))
    trade = ladder.trades[0]
    assert abs(trade["proceeds"] - expected_proceeds) > 0.01
    assert abs(trade["pnl"] - (trade["proceeds"] - trade["cost_basis"])) < 0.01
    assert abs(trade["shares"] - total_bought) < 1e-5


def test_cash_and_equity_accounting_is_exact():
    cfg = _cfg()
    state = portfolio.PortfolioState.new(10_000.0)
    ladder = portfolio.Ladder(cfg, state)

    bar = pd.DataFrame({"open": [50.0], "close": [50.0]}, index=["AAA"])
    ladder.run_day(bar, date(2025, 1, 2),
                   shortlist=[{"ticker": "AAA", "sector": "Tech",
                               "composite": 1.0, "last_close": 50.0}])
    ladder.run_day(bar, date(2025, 1, 3))

    pos = state.positions[0]
    assert abs(state.cash + pos["cost_basis"] - 10_000.0) < 0.01, \
        "cash spent must equal the position's cost basis"
    # Equity dips by exactly the slippage paid, which scales with the size
    # of the position — not by a fixed amount.
    expected_slip = pos["cost_basis"] * float(cfg.strategy["slippage_bps"]) / 10_000.0
    assert abs(state.equity() - (10_000.0 - expected_slip)) < 0.02, \
        "buying at the marking price should cost exactly the slippage"
    assert state.cash >= -TOL, "cash must never go negative"


def test_position_is_not_sold_just_because_time_passes():
    cfg = _cfg()
    state = portfolio.PortfolioState.new(10_000.0)
    ladder = portfolio.Ladder(cfg, state)
    bar = pd.DataFrame({"open": [100.0], "close": [100.0]}, index=["AAA"])
    ladder.run_day(bar, date(2025, 1, 2),
                   shortlist=[{"ticker": "AAA", "sector": "Tech",
                               "composite": 1.0, "last_close": 100.0}])
    ladder.run_day(bar, date(2025, 1, 3))
    assert len(state.positions) == 1

    strong = pd.DataFrame(
        {"eligible": [True], "composite": [1.0], "rank": [1]},
        index=["AAA"],
    )
    start = pd.Timestamp("2025-01-04")
    for i in range(90):
        ladder.run_day(bar, (start + pd.Timedelta(days=i)).date(), scored=strong)
        assert len(state.positions) == 1, "a strong signal should keep the position open"
        assert not any(o["side"] == "SELL" for o in state.pending_orders)


def test_missing_core_risk_data_does_not_force_existing_position_to_exit():
    cfg = _cfg()
    state = portfolio.PortfolioState.new(10_000.0)
    ladder = portfolio.Ladder(cfg, state)
    bar = pd.DataFrame({"open": [100.0], "close": [100.0]}, index=["AAA"])
    ladder.run_day(
        bar, date(2025, 1, 2),
        shortlist=[{"ticker": "AAA", "sector": "Tech", "composite": 0.5,
                    "allocation_weight": 1.0, "last_close": 100.0}],
    )
    ladder.run_day(bar, date(2025, 1, 3))
    missing_risk_data = pd.DataFrame(
        {"eligible": [False], "composite": [np.nan], "rank": [np.nan],
         "exclude_reason": ["market cap unavailable"]},
        index=["AAA"],
    )
    for i in range(3):
        ladder.run_day(
            bar, (pd.Timestamp("2025-01-04") + pd.Timedelta(days=i)).date(),
            scored=missing_risk_data,
        )
        assert state.positions, "missing screening data alone must not close a holding"
        assert not any(o["side"] == "SELL" for o in state.pending_orders)
    assert state.positions[0].get("weak_signal_runs", 0) == 0


def test_every_data_gap_reason_pauses_review_rather_than_forcing_an_exit():
    """No data-availability gap may masquerade as a weakened signal.

    Regression test for a real exit: COF was sold on 2026-10-23 with reason
    "signal weakened for 3 consecutive reviews: fundamentals incomplete" —
    the ladder had no fundamentals that week, not a deteriorating stock.
    The exemption list in review_positions was hand-written and covered only
    two of the five data-gap reasons scoring can emit, so this walks the
    whole list from scoring rather than spot-checking one string.
    """
    for reason in scoring.DATA_GAP_REASONS:
        cfg = _cfg()
        state = portfolio.PortfolioState.new(10_000.0)
        ladder = portfolio.Ladder(cfg, state)
        bar = pd.DataFrame({"open": [100.0], "close": [100.0]}, index=["AAA"])
        ladder.run_day(
            bar, date(2025, 1, 2),
            shortlist=[{"ticker": "AAA", "sector": "Tech", "composite": 0.5,
                        "allocation_weight": 1.0, "last_close": 100.0}],
        )
        ladder.run_day(bar, date(2025, 1, 3))
        assert state.positions, f"setup failed for {reason!r}"

        gap = pd.DataFrame(
            {"eligible": [False], "composite": [np.nan], "rank": [np.nan],
             "exclude_reason": [reason]},
            index=["AAA"],
        )
        # Well past exit_confirmation_observations: a gap must never age into
        # an exit, however long the provider stays silent.
        for i in range(8):
            ladder.run_day(
                bar, (pd.Timestamp("2025-01-06") + pd.Timedelta(days=i)).date(),
                scored=gap,
            )
            assert state.positions, f"{reason!r} closed a holding"
            assert not any(o["side"] == "SELL" for o in state.pending_orders), \
                f"{reason!r} queued a sell"
        assert state.positions[0].get("weak_signal_runs", 0) == 0, \
            f"{reason!r} counted as a weak-signal review"


def test_genuine_deterioration_still_exits_while_data_gaps_do_not():
    """The fix must not turn the exit rule off for real deterioration."""
    cfg = _cfg()
    state = portfolio.PortfolioState.new(10_000.0)
    ladder = portfolio.Ladder(cfg, state)
    bar = pd.DataFrame({"open": [100.0], "close": [100.0]}, index=["AAA"])
    ladder.run_day(bar, date(2025, 1, 2),
                   shortlist=[{"ticker": "AAA", "sector": "Tech", "composite": 0.5,
                               "allocation_weight": 1.0, "last_close": 100.0}])
    ladder.run_day(bar, date(2025, 1, 3))

    # "illiquid" means we DID see the volume and it was too low — a real
    # change in the name, so the usual confirmation-and-exit path applies.
    bad = pd.DataFrame(
        {"eligible": [False], "composite": [np.nan], "rank": [np.nan],
         "exclude_reason": ["illiquid"]},
        index=["AAA"],
    )
    sold = False
    for i in range(6):
        ladder.run_day(bar, (pd.Timestamp("2025-01-06") + pd.Timedelta(days=i)).date(),
                       scored=bad)
        if not state.positions:
            sold = True
            break
    assert sold, "a genuine eligibility failure must still close the position"


def test_position_exits_after_signal_is_weak_for_consecutive_reviews():
    cfg = _cfg()
    state = portfolio.PortfolioState.new(10_000.0)
    ladder = portfolio.Ladder(cfg, state)
    bar = pd.DataFrame({"open": [100.0], "close": [100.0]}, index=["AAA"])
    ladder.run_day(bar, date(2025, 1, 2),
                   shortlist=[{"ticker": "AAA", "sector": "Tech",
                               "composite": 1.0, "last_close": 100.0}])
    ladder.run_day(bar, date(2025, 1, 3))
    entry_cost = state.positions[0]["cost_basis"]
    shares = state.positions[0]["shares"]

    weak_scores = pd.DataFrame(
        {
            "eligible": [True, True, True, True],
            "composite": [0.1, 0.9, 0.7, 0.5],
            "rank": [4, 1, 2, 3],
        },
        index=["AAA", "BBB", "CCC", "DDD"],
    )
    start = pd.Timestamp("2025-01-04")
    for i in range(2):
        ladder.run_day(bar, (start + pd.Timedelta(days=i)).date(), scored=weak_scores)
        assert not any(o["side"] == "SELL" for o in state.pending_orders)

    ladder.run_day(bar, (start + pd.Timedelta(days=2)).date(), scored=weak_scores)
    sells = [o for o in state.pending_orders if o["side"] == "SELL"]
    assert len(sells) == 1, "three consecutive weak reviews should queue a sale"
    assert "signal weakened" in sells[0]["reason"]

    ladder.run_day(bar, (start + pd.Timedelta(days=3)).date(), scored=weak_scores)
    assert not state.positions, "queued sale should fill at the next open"
    assert len(ladder.trades) == 1
    tr = ladder.trades[0]
    slip = cfg.strategy["slippage_bps"] / 10_000
    expected_proceeds = shares * 100.0 * (1 - slip)
    assert abs(tr["proceeds"] - expected_proceeds) < 0.01
    assert abs(tr["pnl"] - (expected_proceeds - entry_cost)) < 0.01
    assert tr["return_pct"] < 0, "flat price round trip must lose slippage"


def test_ladder_never_exceeds_slots_and_never_double_buys():
    cfg = _cfg()
    n_slots = int(cfg.strategy["max_concurrent_positions"])
    uni, px, fund = _fixture(n=45, days=400)
    close = price_mod.to_wide(px, "close")
    open_w = price_mod.to_wide(px, "open")

    state = portfolio.PortfolioState.new(10_000.0)
    ladder = portfolio.Ladder(cfg, state)
    metrics = factors.build_metrics(px, fund, uni)
    scored = scoring.score(metrics, cfg)

    for d in close.index[-120:]:
        bar = pd.DataFrame({"open": open_w.loc[d], "close": close.loc[d]}).dropna(subset=["close"])
        shortlist = scoring.pick_candidate(scored, state.held_tickers,
                                           state.sector_counts, cfg)
        ladder.run_day(bar, d.date(), shortlist=shortlist)

        assert len(state.positions) <= n_slots, "slot limit breached"
        tickers = [p["ticker"] for p in state.positions]
        assert len(tickers) == len(set(tickers)), "duplicate ticker held"
        assert state.cash >= -0.01, f"negative cash: {state.cash}"
        buys = [o for o in state.pending_orders if o["side"] == "BUY"]
        assert len(buys) <= 1, "more than one entry queued in a day"


def test_state_survives_a_save_load_roundtrip():
    cfg = _cfg()
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "portfolio.json"
        state = portfolio.PortfolioState.new(10_000.0)
        ladder = portfolio.Ladder(cfg, state)
        bar = pd.DataFrame({"open": [80.0], "close": [80.0]}, index=["AAA"])
        ladder.run_day(bar, date(2025, 1, 2),
                       shortlist=[{"ticker": "AAA", "sector": "Tech",
                                   "composite": 1.0, "last_close": 80.0}])
        ladder.run_day(bar, date(2025, 1, 3))
        state.save(p)

        reloaded = portfolio.PortfolioState.load(p, 10_000.0)
        assert abs(reloaded.cash - state.cash) < TOL
        assert len(reloaded.positions) == len(state.positions)
        assert reloaded.bar_count == state.bar_count
        assert abs(reloaded.equity() - state.equity()) < TOL


def test_missing_price_data_defers_then_cancels():
    cfg = _cfg()
    state = portfolio.PortfolioState.new(10_000.0)
    ladder = portfolio.Ladder(cfg, state)
    bar_ok = pd.DataFrame({"open": [10.0], "close": [10.0]}, index=["AAA"])
    ladder.run_day(bar_ok, date(2025, 1, 2),
                   shortlist=[{"ticker": "AAA", "sector": "Tech",
                               "composite": 1.0, "last_close": 10.0}])
    empty = pd.DataFrame({"open": [], "close": []}, dtype=float)
    for _ in range(3):
        ladder.run_day(empty, date(2025, 1, 3))
        assert state.cash == 10_000.0, "no data must mean no fill"
    ladder.run_day(empty, date(2025, 1, 8))
    assert not state.pending_orders, "order should be cancelled after 3 retries"
    assert state.cash == 10_000.0



def test_universe_history_uses_latest_snapshot_on_or_before_asof():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "screener" / "data").mkdir(parents=True)
        (root / "state").mkdir()
        shutil.copy(ROOT / "config.yml", root / "config.yml")
        cfg = Config.load(root / "config.yml")
        cfg.root = root
        pd.DataFrame([{
            "ticker": "LIVE", "name": "Current member",
            "sector": "Technology", "industry": "Software",
        }]).to_csv(root / "screener" / "data" / "sp500.csv", index=False)

        history_path = root / "state" / "universe_history.csv"
        universe.append_snapshot(pd.DataFrame([{
            "ticker": "AAA", "name": "Former member",
            "sector": "Industrials", "industry": "Machinery",
        }]), history_path, "2025-01-01")
        universe.append_snapshot(pd.DataFrame([{
            "ticker": "BBB", "name": "New member",
            "sector": "Technology", "industry": "Software",
        }]), history_path, "2025-02-01")

        jan = universe.load_universe(cfg, allow_network=False, asof=date(2025, 1, 15))
        feb = universe.load_universe(cfg, allow_network=False, asof=date(2025, 2, 15))
        before_archive = universe.load_universe(cfg, allow_network=False, asof=date(2024, 12, 31))
        assert jan["ticker"].tolist() == ["AAA"]
        assert feb["ticker"].tolist() == ["BBB"]
        assert before_archive["ticker"].tolist() == ["LIVE"]


def test_historical_backtest_replays_production_pipeline_and_writes_benchmark_report():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "screener" / "data").mkdir(parents=True)
        (root / "state").mkdir()
        shutil.copy(ROOT / "config.yml", root / "config.yml")

        uni = synthetic.make_universe(26, seed=23)
        px = synthetic.make_prices(uni, days=360, seed=24)
        first_date = pd.Timestamp(px["date"].min())
        first_day_prices = px[px["date"] <= first_date].copy()
        first_day_prices.attrs["alphas"] = px.attrs.get("alphas", {})
        fund = synthetic.make_fundamentals(
            uni, first_day_prices, asof=first_date.date().isoformat(), seed=25
        )
        uni.to_csv(root / "screener" / "data" / "sp500.csv", index=False)
        universe.append_snapshot(uni, root / "state" / "universe_history.csv", first_date.date())
        fund_mod.append_snapshot(fund, root / "state" / "fundamentals.csv")

        market_days = sorted(pd.to_datetime(
            px.loc[px["ticker"] == "SPY", "date"].unique()
        ))
        start = market_days[305].date()
        end = market_days[318].date()
        output = root / "backtest-output"
        report = backtest_mod.run_backtest(
            root / "config.yml", px, start, end, output,
            warmup_sessions=252, verbose=False,
        )

        curve = pd.read_csv(output / "equity_curve.csv")
        assert report["actual_period"]["start"] == start.isoformat()
        assert report["actual_period"]["end"] == end.isoformat()
        assert report["actual_period"]["trading_sessions"] == 14
        assert report["initial_capital"] == 10_000.0
        assert len(curve) == 14
        assert abs(float(curve["benchmark_equity"].iloc[0]) - 10_000.0) < 0.01
        assert report["benchmark"]["symbol"] == "SPY"
        assert report["benchmark"]["total_return"] is not None
        assert "excess_total_return" in report["relative_to_benchmark"]
        assert (output / "summary.json").exists()
        assert (output / "trades.csv").exists()
        assert report["universe_membership"]["point_in_time_membership_used_for_entire_period"] is True
        assert not any("survivorship bias remains" in x for x in report["limitations"])


def test_historical_backtest_refuses_fundamentals_lookahead():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "screener" / "data").mkdir(parents=True)
        (root / "state").mkdir()
        shutil.copy(ROOT / "config.yml", root / "config.yml")
        uni, px, fund = _fixture(n=8, days=320)
        uni.to_csv(root / "screener" / "data" / "sp500.csv", index=False)
        fund["asof"] = "2024-06-01"
        fund_mod.append_snapshot(fund, root / "state" / "fundamentals.csv")
        start = pd.Timestamp(px["date"].min()).date()
        end = pd.Timestamp(px["date"].max()).date()
        try:
            backtest_mod.run_backtest(
                root / "config.yml", px, start, end, root / "output",
                warmup_sessions=252, verbose=False,
            )
        except ValueError as exc:
            assert "introduce look-ahead bias" in str(exc)
        else:
            raise AssertionError("backtest must not use later fundamental values in earlier dates")


# ---------------------------------------------------------------------------
# learning guardrails
# ---------------------------------------------------------------------------
def test_proposed_weights_respect_bounds_and_sum_to_one():
    cfg = _cfg()
    L = cfg.learning
    current = {"value": 0.16, "quality": 0.14, "growth": 0.09, "momentum": 0.28,
               "earnings": 0.11, "risk": 0.06, "technical": 0.08, "macro": 0.08}

    for ic in [
        {"value": 0.9, "quality": 0.0, "growth": 0.0, "momentum": 0.0,
         "earnings": 0.0, "risk": 0.0, "technical": 0.0},   # extreme
        {"value": -0.5, "quality": -0.5, "growth": -0.5, "momentum": -0.5,
         "earnings": -0.5, "risk": -0.5, "technical": -0.5},  # all bad
        {"value": 0.0, "quality": 0.0, "growth": 0.0, "momentum": 0.0,
         "earnings": 0.0, "risk": 0.0, "technical": 0.0},   # no signal
        {"value": 0.02, "quality": 0.03, "growth": 0.01, "momentum": 0.05,
         "earnings": 0.02, "risk": 0.01, "technical": 0.02},  # realistic
    ]:
        w = learn.propose_weights(current, ic, cfg)
        assert abs(sum(w.values()) - 1.0) < 1e-3, f"weights must sum to 1: {w}"
        for k, v in w.items():
            assert L["weight_min"] - 1e-6 <= v <= L["weight_max"] + 1e-6, \
                f"{k}={v} outside [{L['weight_min']}, {L['weight_max']}]"
            step = abs(v - current[k])
            assert step <= L["max_step_per_month"] + 0.05, \
                f"{k} moved {step:.3f}, more than the monthly cap allows"


def test_lifecycle_learning_waits_for_enough_linked_completed_trades():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        shutil.copy(ROOT / "config.yml", root / "config.yml")
        (root / "state").mkdir()
        cfg = Config.load(root / "config.yml")
        cfg.root = root

        rec = learn.run_learning(cfg, pd.DataFrame(), pd.DataFrame())
        assert rec["decision"] == "skipped"
        assert "eligible linked closed trades" in rec["reason"]
        assert json.loads(rec["weights_before"]) == json.loads(rec["weights_after"])
        assert rec["mode"] == "lifecycle"
        assert (root / "state" / "weights_history.csv").exists()


def test_lifecycle_learner_accepts_only_a_validation_improving_proposal():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        shutil.copy(ROOT / "config.yml", root / "config.yml")
        (root / "state").mkdir()
        cfg = Config.load(root / "config.yml")
        cfg.root = root
        cfg.learning["enabled"] = True
        cfg.learning["min_trades_for_update"] = 40
        cfg.learning["min_training_trades"] = 20
        cfg.learning["min_validation_trades"] = 10
        cfg.learning["min_factor_observations"] = 8
        cfg.learning["validation_fraction"] = 0.30
        cfg.learning["min_validation_ic_improvement"] = 0.0

        rng = np.random.default_rng(17)
        n = 100
        blocks = {block: rng.normal(size=n) for block in learn.BLOCKS}
        returns = blocks["momentum"] + rng.normal(scale=0.05, size=n)
        start = pd.Timestamp("2025-01-01")
        rows = []
        for i in range(n):
            signal_date = start + pd.Timedelta(days=i)
            row = {
                "trade_id": i + 1,
                "ticker": f"T{i:03d}",
                "signal_date": signal_date.strftime("%Y-%m-%d"),
                "exit_date": (signal_date + pd.Timedelta(days=3)).strftime("%Y-%m-%d"),
                "return_pct": float(returns[i]),
                "learning_eligible": True,
            }
            row.update({f"signal_block_{b}": float(blocks[b][i]) for b in learn.BLOCKS})
            rows.append(row)
        pd.DataFrame(rows).to_csv(cfg.path("signal_outcomes_csv"), index=False)

        before = cfg.weights.copy()
        rec = learn.run_learning(cfg, pd.DataFrame(), pd.DataFrame())
        assert rec["decision"] == "accepted", rec["reason"]
        after = Config.load(root / "config.yml").weights
        assert abs(sum(after.values()) - 1.0) < 1e-3
        assert after["momentum"] > before["momentum"]
        assert rec["validation_proposed_ic"] > rec["validation_baseline_ic"]
        assert rec["validation_improvement"] > 0
        assert max(abs(after[b] - before[b]) for b in learn.BLOCKS) <= (
            cfg.learning["max_step_per_month"] + 0.001
        )
        assert len(pd.read_csv(cfg.path("weights_history"))) == 1


def test_lifecycle_learner_never_tunes_same_sample_twice():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        shutil.copy(ROOT / "config.yml", root / "config.yml")
        (root / "state").mkdir()
        cfg = Config.load(root / "config.yml")
        cfg.root = root
        pd.DataFrame([{
            "sample_key": "0|none|none|none",
            "decision": "skipped",
            "reason": "insufficient data",
        }]).to_csv(cfg.path("weights_history"), index=False)

        rec = learn.run_learning(cfg, pd.DataFrame(), pd.DataFrame())
        assert rec["decision"] == "skipped"
        assert "no new eligible closed trades" in rec["reason"]


def test_spearman_matches_known_cases():
    a = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10.0])
    assert abs(learn.spearman(a, a) - 1.0) < 1e-9
    assert abs(learn.spearman(a, a[::-1].reset_index(drop=True)) + 1.0) < 1e-9
    assert np.isnan(learn.spearman(pd.Series([1.0, 2]), pd.Series([1.0, 2])))
    assert np.isnan(learn.spearman(a, pd.Series([5.0] * 10)))


# ---------------------------------------------------------------------------
# fundamentals point-in-time behaviour
# ---------------------------------------------------------------------------
def test_latest_asof_never_reads_the_future():
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "fundamentals.csv"
        uni, px, _ = _fixture(n=6, days=300)
        for asof, pe in [("2024-01-05", 10.0), ("2024-06-05", 20.0),
                         ("2024-12-05", 30.0)]:
            snap = synthetic.make_fundamentals(uni, px, asof=asof)
            snap["pe_ratio"] = pe
            fund_mod.append_snapshot(snap, path)

        mid = fund_mod.latest_asof(path, on_or_before=date(2024, 7, 1))
        assert (mid["pe_ratio"] == 20.0).all(), \
            "must use the June snapshot, not December's"
        early = fund_mod.latest_asof(path, on_or_before=date(2024, 1, 1))
        assert early.empty, "nothing was published yet at that date"
        latest = fund_mod.latest_asof(path)
        assert (latest["pe_ratio"] == 30.0).all()
        assert len(latest) == len(uni), "one row per ticker"


# ---------------------------------------------------------------------------
# lifecycle signal/outcome linkage
# ---------------------------------------------------------------------------
def test_lifecycle_outcomes_link_the_entry_snapshot_and_reconcile_idempotently():
    decisions = pd.DataFrame([{
        "data_date": "2025-01-02",
        "ticker": "AAA",
        "signal_id": "2025-01-02:AAA",
        "last_close": 100.0,
        "eligible": True,
        "rank": 1,
        "rank_percentile": 1.0,
        "composite": 0.8,
        "blocks_used": 7,
        "factor_agreement_positive_share": 0.71,
        "fundamental_coverage": 1.0,
        "block_momentum": 1.25,
        "is_chosen_candidate": True,
        "shortlisted": True,
        "portfolio_action": "BUY",
    }])
    trades = pd.DataFrame([{
        "trade_id": 7,
        "ticker": "AAA",
        "name": "Alpha",
        "sector": "Technology",
        "signal_id": "2025-01-02:AAA",
        "signal_date": "2025-01-02",
        "entry_date": "2025-01-03",
        "entry_price": 101.0,
        "exit_date": "2025-02-14",
        "exit_price": 111.0,
        "shares": 10.0,
        "cost_basis": 1010.0,
        "proceeds": 1110.0,
        "pnl": 100.0,
        "return_pct": 100.0 / 1010.0,
        "bars_held": 30,
        "exit_reason": "signal weakened",
        "av_verdict": "confirmed",
    }])

    outcomes = lifecycle.build_signal_outcomes(decisions, trades)
    assert len(outcomes) == 1
    row = outcomes.iloc[0]
    assert row["feature_link_status"] == "linked"
    assert bool(row["learning_eligible"])
    assert row["closed_outcome"] == "win"
    assert row["signal_composite"] == 0.8
    assert row["signal_block_momentum"] == 1.25
    assert row["exit_date"] == "2025-02-14"

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        decision_path = root / "decision_history.csv"
        trades_path = root / "trades.csv"
        output_path = root / "signal_outcomes.csv"
        decisions.to_csv(decision_path, index=False)
        trades.to_csv(trades_path, index=False)
        first = lifecycle.reconcile_signal_outcomes(decision_path, trades_path, output_path)
        second = lifecycle.reconcile_signal_outcomes(decision_path, trades_path, output_path)
        saved = pd.read_csv(output_path)
        assert first["linked_trades"] == second["linked_trades"] == 1
        assert first["learning_eligible_trades"] == 1
        assert len(saved) == 1, "reconciliation must not append duplicate outcomes"


def test_legacy_closed_trades_are_kept_but_not_eligible_for_learning():
    trades = pd.DataFrame([{
        "trade_id": 1,
        "ticker": "OLD",
        "entry_date": "2024-01-02",
        "exit_date": "2024-02-02",
        "pnl": 25.0,
        "return_pct": 0.05,
    }])
    outcomes = lifecycle.build_signal_outcomes(pd.DataFrame(), trades)
    assert len(outcomes) == 1, "legacy trade should remain auditable"
    assert outcomes.iloc[0]["feature_link_status"] == "missing_signal_id"
    assert outcomes.iloc[0]["closed_outcome"] == "win"
    assert not bool(outcomes.iloc[0]["learning_eligible"])


def test_append_trades_upgrades_old_schema_and_deduplicates_trade_ids():
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "trades.csv"
        pd.DataFrame([{"trade_id": 1, "ticker": "OLD", "pnl": 5.0}]).to_csv(
            path, index=False
        )
        portfolio.append_trades([{
            "trade_id": 2, "ticker": "AAA", "pnl": 10.0,
            "signal_date": "2025-01-02", "signal_id": "2025-01-02:AAA",
        }], path)
        # Simulate a retried run writing the same close with the final record.
        portfolio.append_trades([{
            "trade_id": 2, "ticker": "AAA", "pnl": 12.0,
            "signal_date": "2025-01-02", "signal_id": "2025-01-02:AAA",
        }], path)
        saved = pd.read_csv(path)
        assert len(saved) == 2
        assert "signal_id" in saved.columns and "signal_date" in saved.columns
        assert pd.isna(saved.loc[saved["trade_id"] == 1, "signal_id"]).all()
        assert saved.loc[saved["trade_id"] == 2, "pnl"].iloc[0] == 12.0


# ---------------------------------------------------------------------------
# lifecycle evaluation
# ---------------------------------------------------------------------------
def _evaluation_fixture(n=50):
    rows = []
    start = pd.Timestamp("2025-01-01", tz="UTC")
    for i in range(n):
        signal_date = start + pd.Timedelta(days=i)
        ret = (i - (n / 2)) / 500
        rows.append({
            "trade_id": i + 1,
            "ticker": f"T{i:03d}",
            "signal_id": f"{signal_date:%Y-%m-%d}:T{i:03d}",
            "signal_date": signal_date.strftime("%Y-%m-%d"),
            "exit_date": (signal_date + pd.Timedelta(days=5)).strftime("%Y-%m-%d"),
            "pnl": round(ret * 500, 2),
            "return_pct": ret,
            "bars_held": 5 + i % 4,
            "exit_reason": "signal weakened",
            "feature_link_status": "linked",
            "learning_eligible": True,
            "signal_block_momentum": float(i),
            "signal_block_value": float(n - i),
            "signal_block_quality": float(i % 7),
            "signal_block_growth": float(i % 5),
            "signal_block_earnings": float(i % 4),
            "signal_block_risk": float(i % 3),
            "signal_block_technical": float(i % 9),
        })
    return pd.DataFrame(rows)


def test_lifecycle_evaluation_reports_insufficient_sample_without_tuning():
    report = evaluation.evaluate_lifecycle_outcomes(_evaluation_fixture(6), {
        "min_trades_for_evaluation": 40,
        "min_training_trades": 20,
        "min_validation_trades": 10,
    })
    assert report["status"] == "collecting_data"
    assert report["counts"]["evaluable_trades"] == 6
    assert report["temporal_validation"]["status"] == "insufficient_sample"
    assert report["learning_enabled"] is False
    assert len(report["factor_associations"]) == 7


def test_lifecycle_evaluation_uses_strict_temporal_validation_split():
    report = evaluation.evaluate_lifecycle_outcomes(_evaluation_fixture(50), {
        "min_trades_for_evaluation": 40,
        "min_training_trades": 20,
        "min_validation_trades": 10,
        "validation_fraction": 0.30,
        "min_factor_observations": 8,
    })
    assert report["status"] == "temporal_split_ready_for_review"
    split = report["temporal_validation"]
    assert split["training"]["n"] >= 20
    assert split["validation"]["n"] >= 10
    cutoff = pd.Timestamp(split["cutoff_signal_date"], tz="UTC")
    rows = _evaluation_fixture(50)
    exit_dates = pd.to_datetime(rows["exit_date"], utc=True)
    signal_dates = pd.to_datetime(rows["signal_date"], utc=True)
    assert (exit_dates[signal_dates < cutoff] < cutoff).sum() == split["training"]["n"]
    momentum = next(r for r in report["factor_associations"] if r["block"] == "momentum")
    assert momentum["spearman_return"] is not None
    assert momentum["spearman_return"] > 0.9
    assert momentum["validation_spearman_return"] is not None
    assert report["learning_enabled"] is False


def test_lifecycle_evaluation_arms_automatic_gate_only_when_enabled_and_ready():
    report = evaluation.evaluate_lifecycle_outcomes(_evaluation_fixture(50), {
        "enabled": True,
        "min_trades_for_evaluation": 40,
        "min_training_trades": 20,
        "min_validation_trades": 10,
        "validation_fraction": 0.30,
        "min_factor_observations": 8,
    })
    assert report["status"] == "ready_for_automatic_gate"
    assert report["learning_enabled"] is True


def test_lifecycle_evaluation_writes_valid_json_for_empty_sample():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        outcomes_path = root / "signal_outcomes.csv"
        report_path = root / "lifecycle_evaluation.json"
        pd.DataFrame().to_csv(outcomes_path, index=False)
        report = evaluation.refresh_lifecycle_evaluation(
            outcomes_path, report_path, {"min_trades_for_evaluation": 40}
        )
        saved = json.loads(report_path.read_text(encoding="utf-8"))
        assert saved["status"] == "collecting_data"
        assert saved["counts"]["closed_trades"] == 0
        assert saved["factor_associations"] == report["factor_associations"]
        assert saved["learning_enabled"] is False


# ---------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------
def _run_all() -> int:
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    passed, failed = 0, []
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
            passed += 1
        except AssertionError as e:
            # A bare `assert` carries no message, so name the failing line —
            # otherwise a CI log says only that something failed, somewhere.
            import traceback
            frame = traceback.extract_tb(e.__traceback__)[-1]
            print(f"  FAIL  {name}\n        {e or '(no message)'}"
                  f"\n        at line {frame.lineno}: {frame.line}")
            failed.append(name)
        except Exception as e:  # noqa: BLE001
            import traceback
            print(f"  ERROR {name}\n        {type(e).__name__}: {e}")
            traceback.print_exc()
            failed.append(name)
    print(f"\n{passed}/{len(tests)} passed")
    if failed:
        print("failed: " + ", ".join(failed))
    return 1 if failed else 0


def test_sector_neutral_scoring_removes_structural_sector_bias():
    """Value must rank a name against its peers, not against the index.

    Built so the answer is unambiguous: every Energy name is given a lower
    P/E than every Tech name (the structural pattern seen in real data), but
    the two sectors are otherwise identical and each contains the same spread
    of relative cheapness. Market-wide, every Energy name outranks every Tech
    name on the value block purely because of the industry it is in. Scored
    within sector, the two sectors must come out even, and the ranking must
    instead reflect cheapness relative to peers.
    """
    rows, sectors = [], []
    for i in range(10):
        # Energy P/E 6..15, Tech P/E 26..35 — disjoint ranges, same spread.
        rows.append({"ticker": f"E{i}", "pe_ratio": 6.0 + i, "sector": "Energy"})
        rows.append({"ticker": f"T{i}", "pe_ratio": 26.0 + i, "sector": "Tech"})
    frame = pd.DataFrame(rows).set_index("ticker")
    pe = frame["pe_ratio"]
    sectors = frame["sector"]

    market = scoring.zscore(pe) * -1          # direction: lower P/E is better
    neutral = scoring.zscore_within_sector(pe, sectors, min_names=5) * -1

    energy = [t for t in frame.index if t.startswith("E")]
    tech = [t for t in frame.index if t.startswith("T")]

    # Market-wide: the sectors are cleanly separated — the bias we're removing.
    assert market.loc[energy].min() > market.loc[tech].max(), \
        "fixture is wrong: market-wide scoring should separate the sectors"

    # Sector-neutral: neither sector is advantaged as a group.
    assert abs(neutral.loc[energy].mean()) < 1e-9
    assert abs(neutral.loc[tech].mean()) < 1e-9
    # ...and the cheapest name in each sector scores identically well.
    assert abs(neutral.loc["E0"] - neutral.loc["T0"]) < 1e-9
    # Within a sector, cheaper still beats dearer.
    assert neutral.loc["E0"] > neutral.loc["E9"]


def test_thin_sectors_fall_back_to_market_wide_scoring():
    """A 2-name sector must not get extreme z-scores from its own spread."""
    frame = pd.DataFrame(
        [{"ticker": f"B{i}", "v": 10.0 + i, "sector": "Big"} for i in range(10)]
        + [{"ticker": "S0", "v": 10.2, "sector": "Small"},
           {"ticker": "S1", "v": 10.3, "sector": "Small"}]
    ).set_index("ticker")

    z = scoring.zscore_within_sector(frame["v"], frame["sector"], min_names=5)

    # Scored inside their own 2-name group, S0 and S1 would be forced to
    # exactly -1 and +1 — a full 2 sd apart on a 0.1 difference in the raw
    # metric. The fallback must leave them as close as their values are.
    in_group = scoring.zscore(frame.loc[["S0", "S1"], "v"])
    assert abs(in_group.loc["S1"] - in_group.loc["S0"]) > 1.9, \
        "fixture is wrong: in-group scoring should blow these apart"
    assert abs(z.loc["S1"] - z.loc["S0"]) < 0.2, \
        "thin sector was scored against itself instead of the market"

    # The fallback is the ordinary market-wide z-score, nothing bespoke.
    market = scoring.zscore(frame["v"])
    assert abs(z.loc["S0"] - market.loc["S0"]) < 1e-9


def _macro_frame():
    """CPI printed monthly, 10y yield printed daily."""
    rows = []
    for month in (8, 9, 10):
        rows.append({"date": f"2026-{month:02d}-01", "series_id": "CPIAUCSL",
                     "value": 300.0 + month})
    for day in range(1, 21):
        rows.append({"date": f"2026-10-{day:02d}", "series_id": "DGS10",
                     "value": 4.0 + day / 100.0})
    return macro_mod.normalise(pd.DataFrame(rows))


def test_macro_never_returns_an_unpublished_observation():
    """The whole point of the module: no reading before its release date.

    October CPI is stamped 2026-10-01 but is not released until mid-November.
    Asking for macro state on 2026-10-20 must therefore still return the
    AUGUST print — using October's would be a six-week look-ahead, which is
    enough on its own to make a backtest meaningless.
    """
    frame = _macro_frame()

    seen = macro_mod.as_of(frame, date(2026, 10, 20))
    assert "cpi" in seen, "some CPI print should be visible by late October"
    assert seen["cpi"] != 310.0, (
        "October's print is stamped 2026-10-01 but is not released until "
        "mid-November — returning it here is a six-week look-ahead"
    )
    # September's print (stamped 09-01, released ~10-16) is the newest one
    # that had actually come out by 2026-10-20.
    assert seen["cpi"] == 309.0

    # Once enough time has passed the newer print becomes visible, so the lag
    # is delaying the data rather than hiding it permanently.
    later = macro_mod.as_of(frame, date(2026, 12, 1))
    assert later["cpi"] == 310.0


def test_macro_daily_series_is_available_with_only_a_short_lag():
    frame = _macro_frame()
    seen = macro_mod.as_of(frame, date(2026, 10, 20))
    # 2026-10-20 minus the 2-day lag -> the 18th is the newest visible print.
    assert abs(seen["treasury_10y"] - 4.18) < 1e-9


def test_macro_history_applies_the_same_lag_as_as_of():
    frame = _macro_frame()
    asof = date(2026, 10, 20)
    hist = macro_mod.history(frame, "treasury_10y", asof=asof)
    assert not hist.empty
    assert hist.index.max() <= pd.Timestamp(asof)
    assert abs(float(hist.iloc[-1]) - macro_mod.as_of(frame, asof)["treasury_10y"]) < 1e-9

    cpi_hist = macro_mod.history(frame, "cpi", asof=asof)
    assert float(cpi_hist.iloc[-1]) == 309.0, "history must not outrun as_of"
    assert 310.0 not in set(cpi_hist.values), "unpublished print leaked in"


def test_macro_degrades_to_cache_without_a_key(tmp_path=None):
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        cache = Path(td) / "macro.csv"
        _macro_frame().to_csv(cache, index=False)
        # No key and no network: must still return the cached frame, not raise.
        got = macro_mod.get_macro(cache, date(2026, 1, 1), date(2026, 10, 20),
                                  api_key="", allow_network=False)
        assert not got.empty
        assert set(got["series_id"]) == {"CPIAUCSL", "DGS10"}


def test_macro_missing_cache_and_no_network_is_empty_not_an_error():
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        got = macro_mod.get_macro(Path(td) / "nope.csv", date(2026, 1, 1),
                                  date(2026, 10, 20), api_key="",
                                  allow_network=False)
        assert got.empty
        assert macro_mod.as_of(got, date(2026, 10, 20)) == {}


def _regime_macro(vix, hy_last, curve, n=600):
    """Macro frame with a realistic spread distribution, not a constant."""
    rng = np.random.default_rng(7)
    dates = pd.date_range("2025-01-01", periods=n, freq="D")
    rows = []
    for i, dt in enumerate(dates):
        rows.append({"date": dt, "series_id": "VIXCLS", "value": vix})
        rows.append({"date": dt, "series_id": "T10Y2Y", "value": curve})
        spread = float(rng.uniform(3.0, 7.0)) if i < n - 1 else hy_last
        rows.append({"date": dt, "series_id": "BAMLH0A0HYM2", "value": spread})
    return macro_mod.normalise(pd.DataFrame(rows))


def test_regime_cuts_exposure_in_a_bad_tape_but_never_below_the_floor():
    cfg = _cfg()
    floor = float(cfg["regime"]["min_exposure"])
    asof = date(2026, 10, 1)
    falling = pd.Series(np.linspace(120.0, 85.0, 260))

    worst = regime_mod.assess(cfg, falling, _regime_macro(40.0, 8.0, -0.6), asof)
    assert worst.exposure >= floor - 1e-9, "exposure fell through the floor"
    assert worst.exposure < 0.5, "a falling, panicked tape should cut exposure"

    rising = pd.Series(np.linspace(85.0, 120.0, 260))
    best = regime_mod.assess(cfg, rising, _regime_macro(13.0, 3.1, 1.3), asof)
    assert best.exposure > 0.9, "a calm uptrend should allow near-full exposure"
    assert best.exposure > worst.exposure


def test_regime_defaults_to_full_exposure_when_data_is_missing():
    """A broken feed must not be able to quietly move the book to cash."""
    cfg = _cfg()
    empty = macro_mod.normalise(pd.DataFrame(columns=["date", "series_id", "value"]))
    got = regime_mod.assess(cfg, None, empty, date(2026, 10, 1))
    assert got.exposure == float(cfg["regime"]["max_exposure"])
    assert any("full exposure" in n for n in got.notes)


def test_exposure_limits_new_buying_without_selling_anything():
    """Lowering exposure stops entries; it must never liquidate holdings."""
    cfg = _cfg()
    state = portfolio.PortfolioState.new(10_000.0)
    ladder = portfolio.Ladder(cfg, state)
    bar = pd.DataFrame({"open": [100.0], "close": [100.0]}, index=["AAA"])
    ladder.run_day(bar, date(2025, 1, 2),
                   shortlist=[{"ticker": "AAA", "sector": "Tech", "composite": 1.0,
                               "allocation_weight": 1.4, "last_close": 100.0}])
    ladder.run_day(bar, date(2025, 1, 3))
    assert state.positions
    held = state.positions[0]["shares"]

    # Clamp exposure below what is already invested.
    ladder.set_exposure(0.05)
    assert ladder._exposure_room(state.equity()) == 0.0
    blocked = ladder.schedule_entry(
        [{"ticker": "BBB", "sector": "Other", "composite": 2.0,
          "allocation_weight": 1.8, "last_close": 50.0}]
    )
    assert blocked is None, "no new entry is allowed above the exposure ceiling"
    assert state.positions[0]["shares"] == held, "exposure must not force a sale"
    assert not any(o["side"] == "SELL" for o in state.pending_orders)


def test_exposure_scales_how_much_capital_is_deployed():
    cfg = _cfg()
    deployed = {}
    for exposure in (1.0, 0.5, 0.3):
        state = portfolio.PortfolioState.new(10_000.0)
        ladder = portfolio.Ladder(cfg, state)
        ladder.set_exposure(exposure)
        total = 0.0
        for i in range(10):
            order = ladder.schedule_entry(
                [{"ticker": f"T{i}", "sector": f"S{i}", "composite": 2.0,
                  "allocation_weight": 1.4, "last_close": 100.0}]
            )
            if order is None:
                break
            # schedule_entry queues the order itself — appending again here
            # would double-count it against reserved cash.
            total += float(order["notional"])
        deployed[exposure] = total
    assert deployed[1.0] > deployed[0.5] > deployed[0.3]
    # Never more than the ceiling allows, at any setting.
    for exposure, total in deployed.items():
        assert total <= 10_000.0 * exposure + 1.0


def _oil_world(final_drift: float, seed: int = 42):
    """Prices with a KNOWN oil beta per name, so betas can be checked."""
    rng = np.random.default_rng(seed)
    n = 900
    dates = pd.bdate_range("2023-01-02", periods=n)

    oil = [60.0]
    for i in range(1, n):
        drift = final_drift if i > n - 65 else 0.0
        oil.append(oil[-1] * np.exp(drift + rng.normal(0, 0.015)))
    oil = np.array(oil)
    oil_ret = np.diff(np.log(oil), prepend=0.0)

    true_betas = {"OIL1": 1.4, "OIL2": 1.1, "TECH1": -0.6, "NEUT1": 0.0}
    cols = {}
    for name, beta in true_betas.items():
        r = beta * oil_ret + rng.normal(0, 0.012, n)
        cols[name] = 100.0 * np.exp(np.cumsum(r))
    close = pd.DataFrame(cols, index=dates)

    frame = macro_mod.normalise(pd.DataFrame(
        [{"date": d, "series_id": "DCOILWTICO", "value": v}
         for d, v in zip(dates, oil)]
    ))
    return close, frame, dates[-1].date(), true_betas


def test_macro_betas_recover_a_known_sensitivity():
    cfg = _cfg()
    close, frame, asof, true_betas = _oil_world(final_drift=0.004)
    out = macro_fac.macro_tilt(close, frame, asof, cfg)
    assert not out.empty and "beta_oil_wti" in out.columns

    for ticker, truth in true_betas.items():
        got = float(out.loc[ticker, "beta_oil_wti"])
        assert abs(got - truth) < 0.35, f"{ticker}: beta {got:.2f} vs true {truth}"


def test_macro_tilt_follows_the_direction_of_the_driver():
    """The same stock must be favoured or penalised with the oil trend.

    This is the property that makes sector tilts emerge without a separate
    sector mechanism: when crude rises, oil-sensitive names rank above
    oil-averse ones, and when it falls the ordering inverts.
    """
    cfg = _cfg()

    rising, frame_up, asof_up, _ = _oil_world(final_drift=0.004)
    up = macro_fac.macro_tilt(rising, frame_up, asof_up, cfg)
    assert up.loc["OIL1", "macro_tilt"] > up.loc["NEUT1", "macro_tilt"]
    assert up.loc["NEUT1", "macro_tilt"] > up.loc["TECH1", "macro_tilt"]

    falling, frame_dn, asof_dn, _ = _oil_world(final_drift=-0.004)
    down = macro_fac.macro_tilt(falling, frame_dn, asof_dn, cfg)
    assert down.loc["OIL1", "macro_tilt"] < down.loc["NEUT1", "macro_tilt"], \
        "a falling driver must penalise the names most exposed to it"
    assert down.loc["TECH1", "macro_tilt"] > down.loc["NEUT1", "macro_tilt"]


def test_macro_tilt_is_absent_not_fatal_when_macro_data_is_missing():
    cfg = _cfg()
    close, _, asof, _ = _oil_world(final_drift=0.004)
    empty = macro_mod.normalise(pd.DataFrame(columns=["date", "series_id", "value"]))
    assert macro_fac.macro_tilt(close, empty, asof, cfg).empty


def test_macro_block_renormalises_out_of_the_composite_when_absent():
    """A name with no macro_tilt must still be scored on the other blocks."""
    cfg = _cfg()
    uni, px, fund = _fixture(n=40, days=420)
    metrics = factors.build_metrics(px, fund, uni)
    scored = scoring.score(metrics, cfg)
    eligible = scored[scored["eligible"]]
    assert not eligible.empty
    assert eligible["composite"].notna().all(), \
        "composite went NaN when the macro block had no data"
    assert "block_macro" in scored.columns
    assert scored["block_macro"].isna().all(), "fixture has no macro data"


def test_macro_driver_trend_is_capped():
    """One violent quarter in a driver cannot dominate the composite."""
    # A strong, persistent run with real (small) variation — sigma must be
    # non-zero or the guard against a degenerate series fires instead.
    rng = np.random.default_rng(3)
    extreme = pd.DataFrame({"oil_wti": 0.5 + rng.normal(0, 0.01, 60)})
    trends = macro_fac.driver_trends(extreme, lookback_weeks=13)
    assert trends, "a constant-direction driver should still produce a trend"
    assert abs(trends["oil_wti"]) <= macro_fac.TREND_CLIP + 1e-9


def test_backtest_overrides_apply_to_the_copy_not_the_live_config():
    """A variant sweep must never mutate the repository's config.yml."""
    import sys as _sys
    _sys.path.insert(0, str(ROOT / "scripts"))
    import backtest as bt
    import yaml as _yaml
    import tempfile

    before = (ROOT / "config.yml").read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as td:
        bt._copy_replay_inputs(
            ROOT / "config.yml", Path(td),
            overrides=["strategy.max_position_pct_equity=0.15",
                       "regime.enabled=false"],
            no_fundamentals=True,
        )
        raw = _yaml.safe_load((Path(td) / "config.yml").read_text(encoding="utf-8"))

    assert (ROOT / "config.yml").read_text(encoding="utf-8") == before, \
        "the live config was modified by a backtest run"
    assert raw["strategy"]["max_position_pct_equity"] == 0.15
    assert raw["regime"]["enabled"] is False


def test_no_fundamentals_mode_zero_weights_fundamental_blocks():
    import sys as _sys
    _sys.path.insert(0, str(ROOT / "scripts"))
    import backtest as bt

    raw = {
        "factor_weights": {"value": 0.16, "quality": 0.14, "growth": 0.09,
                           "momentum": 0.28, "earnings": 0.11, "risk": 0.06,
                           "technical": 0.08, "macro": 0.08},
        "filters": {"require_market_cap": True, "min_market_cap": 2_000_000_000,
                    "max_missing_fundamentals": 3, "max_net_debt_ebitda": 4.0},
        "sector_neutral_blocks": ["value", "quality", "growth", "risk"],
    }
    bt._disable_fundamental_blocks(raw)

    weights = raw["factor_weights"]
    for block in bt.FUNDAMENTAL_BLOCKS:
        assert block not in weights, f"{block} still carries weight"
    assert abs(sum(weights.values()) - 1.0) <= _weights_sum_tol(weights), \
        "weights must renormalise to 1"
    assert set(weights) == {"momentum", "risk", "technical", "macro"}
    # Filters that need fundamental fields must not silently exclude the
    # whole universe once those fields are unavailable.
    assert raw["filters"]["require_market_cap"] is False
    assert raw["filters"]["max_missing_fundamentals"] >= 99
    # Neutralising a block that no longer exists would be meaningless.
    assert raw["sector_neutral_blocks"] == ["risk"]


def test_override_rejects_an_unknown_config_path():
    """A typo in a sweep must fail loudly, not silently change nothing."""
    import sys as _sys
    _sys.path.insert(0, str(ROOT / "scripts"))
    import backtest as bt

    raw = {"strategy": {"max_position_pct_equity": 0.25}}
    try:
        bt._apply_overrides(raw, ["strategy.no_such_key=1"])
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown --set path should raise")

    bt._apply_overrides(raw, ["strategy.max_position_pct_equity=0.5"])
    assert raw["strategy"]["max_position_pct_equity"] == 0.5


def _synthetic_price_history(tickers, start="2014-06-02", end="2016-03-01", seed=5):
    dates = pd.bdate_range(start, end)
    rng = np.random.default_rng(seed)
    frames = []
    for t in tickers:
        px = 100.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.013, len(dates))))
        frames.append(pd.DataFrame({"date": dates, "ticker": t, "open": px,
                                    "high": px * 1.01, "low": px * 0.99,
                                    "close": px, "volume": 3_000_000}))
    return pd.concat(frames, ignore_index=True)


def test_no_fundamentals_mode_replays_a_date_before_the_first_snapshot():
    """An early-start replay must clear EVERY look-ahead guard, not most.

    Regression test for a real failure: three separate checks compare the
    start against the first fundamental snapshot, written at different times
    in different wording. Two were updated for --no-fundamentals and the
    third was missed, so the sweep failed on every leg. Running the real
    thing end to end is the only check that can't miss a fourth copy.
    """
    import sys as _sys
    import tempfile
    _sys.path.insert(0, str(ROOT / "scripts"))
    import backtest as bt

    cfg = _cfg()
    uni = pd.read_csv(cfg.path("universe_csv"))
    tickers = sorted(set(uni["ticker"].astype(str).str.upper()))[:40] + ["SPY"]
    prices = _synthetic_price_history(tickers)

    with tempfile.TemporaryDirectory() as td:
        summary = bt.run_backtest(
            ROOT / "config.yml", prices, date(2016, 1, 4), date(2016, 2, 15),
            Path(td) / "out", warmup_sessions=320, no_fundamentals=True,
        )

    assert summary["actual_period"]["trading_sessions"] > 10
    assert summary["configuration"]["fundamentals_used"] is False
    # The surviving blocks must be exactly the ones that need no fundamentals.
    assert set(summary["configuration"]["factor_weights"]) == {
        "momentum", "risk", "technical", "macro"
    }
    # And the report must say so, so the number can never be quoted later as
    # a result for the live strategy.
    assert any("NOT the live strategy" in lim for lim in summary["limitations"])


def test_replay_panel_carries_per_metric_scores_with_a_stable_header():
    """End to end: replay -> ledger -> panel -> report, below block level.

    Two things must hold. The panel must carry each metric's z-score and the
    diagnostic raw metrics, so a block's IC can be traced to the metrics
    inside it. And the ledger must keep one header for the whole replay even
    though the set of z-scores a session produces varies — this file is
    appended to, and an append does not check column names.
    """
    import sys as _sys
    import tempfile
    _sys.path.insert(0, str(ROOT / "scripts"))
    import backtest as bt
    import factor_ic

    cfg = _cfg()
    uni = pd.read_csv(cfg.path("universe_csv"))
    tickers = sorted(set(uni["ticker"].astype(str).str.upper()))[:40] + ["SPY"]
    prices = _synthetic_price_history(tickers)

    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "out"
        summary = bt.run_backtest(
            ROOT / "config.yml", prices, date(2016, 1, 4), date(2016, 4, 29),
            out, warmup_sessions=320, no_fundamentals=True,
        )
        panel = pd.read_csv(out / "factor_panel.csv.gz")

        # Fixed column set, from the config, present for every row — every
        # block's metrics, including the zero-weighted fundamental ones,
        # which --no-fundamentals reweights but does not remove.
        for block_metrics in cfg["metric_blocks"].values():
            for name in block_metrics:
                assert f"z_{name}" in panel.columns, f"missing z_{name}"
        for name in cfg["diagnostic_metrics"]:
            assert f"m_{name}" in panel.columns, f"missing m_{name}"

        # Values landed under the right names: a momentum z-score must track
        # the momentum block it feeds, and must not look like, say, RSI.
        live = panel.dropna(subset=["z_mom_3m", "block_momentum"])
        assert len(live) > 100
        assert live["z_mom_3m"].corr(live["block_momentum"]) > 0.3
        # Diagnostic raw returns are returns, not z-scores.
        assert panel["m_mom_1m"].abs().max() < 5

        # The report runs on it, metric table and year grid included.
        assert summary["factor_panel"]["rows"] == len(panel)
        df = factor_ic.load_panel(out / "factor_panel.csv.gz", 21)
        assert not factor_ic.ic_series(df, "z_mom_12m_1m").empty
        factor_ic.print_year_matrix(df, 21)


def _ledger_scored(tickers, z_macro: bool) -> pd.DataFrame:
    """A minimal scored table, with or without the macro z-score."""
    rng = np.random.default_rng(3)
    n = len(tickers)
    df = pd.DataFrame({
        "name": tickers, "sector": "Tech", "last_close": 100.0,
        "eligible": True, "exclude_reason": "",
        "rank": np.arange(1, n + 1, dtype=float),
        "composite": np.linspace(1, -1, n), "blocks_used": 3.0,
        "missing_fundamentals": 0,
        "z_mom_3m": rng.normal(size=n), "z_rsi14": rng.normal(size=n),
        "mom_1m": rng.normal(0, 0.05, n),
    }, index=pd.Index(tickers, name="ticker"))
    if z_macro:
        df["z_macro_tilt"] = rng.normal(size=n)
    return df


def test_ledger_append_keeps_values_under_their_own_columns():
    """A session missing a z-score must not shift values into its neighbours.

    Exercised through the real ledger writer across two sessions: the first
    has no macro z-score (as in the first months of a replay, before macro
    history is long enough), the second has one.
    """
    cfg = _cfg()
    # Top level, as config.yml has it — NOT cfg.data, which is only the
    # `data:` section. Reading the flag from there is exactly the bug that
    # would have left a real replay without any per-metric columns.
    cfg._d["ledger_metric_columns"] = True
    state = portfolio.PortfolioState.new(10_000.0)
    tickers = ["AAA", "BBB", "CCC"]
    with tempfile.TemporaryDirectory() as td:
        cfg.root = Path(td)
        (Path(td) / cfg["paths"]["decision_history_csv"]).parent.mkdir(
            parents=True, exist_ok=True)
        first = _ledger_scored(tickers, z_macro=False)
        second = _ledger_scored(tickers, z_macro=True)
        pipeline._append_decision_history(
            cfg, first, state, pd.Timestamp("2020-01-02"), None, [], {})
        pipeline._append_decision_history(
            cfg, second, state, pd.Timestamp("2020-01-03"), None, [], {})
        back = pd.read_csv(cfg.path("decision_history_csv"))

    day1 = back[back["data_date"] == "2020-01-02"].set_index("ticker")
    day2 = back[back["data_date"] == "2020-01-03"].set_index("ticker")
    # Same columns both days, macro empty on day one and filled on day two.
    assert day1["z_macro_tilt"].isna().all()
    assert np.allclose(day2.loc[tickers, "z_macro_tilt"],
                       second.loc[tickers, "z_macro_tilt"])
    # And every other value is where it belongs on both days.
    for frame, src in ((day1, first), (day2, second)):
        assert np.allclose(frame.loc[tickers, "z_mom_3m"], src.loc[tickers, "z_mom_3m"])
        assert np.allclose(frame.loc[tickers, "z_rsi14"], src.loc[tickers, "z_rsi14"])
        assert np.allclose(frame.loc[tickers, "m_mom_1m"], src.loc[tickers, "mom_1m"])


def test_replay_reads_macro_from_the_workspace_copy():
    """The macro file must reach the replay, or half the sweep is a no-op.

    A replay runs with no network by design, so the regime layer and the
    macro block read state/macro.csv and nothing else. If that file is not
    copied into the isolated workspace both go inert, and the regime-off and
    macro-off legs silently become identical to the baseline — a comparison
    that looks fine and means nothing.
    """
    import sys as _sys
    import tempfile
    _sys.path.insert(0, str(ROOT / "scripts"))
    import backtest as bt

    cfg = _cfg()
    macro_rel = Path(cfg["paths"]["macro_csv"])
    source = ROOT / macro_rel
    created = False
    if not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        _macro_frame().to_csv(source, index=False)
        created = True
    try:
        with tempfile.TemporaryDirectory() as td:
            bt._copy_replay_inputs(ROOT / "config.yml", Path(td))
            assert (Path(td) / macro_rel).exists(), \
                "macro.csv was not copied into the replay workspace"
    finally:
        if created:
            source.unlink()


def test_members_as_of_excludes_companies_before_they_joined_the_index():
    """The exact failure the first backtest showed.

    That run bought Palantir in 2024 — it joined the index in September 2024
    — and Vistra before its May 2024 inclusion. Those are not ordinary
    survivors: both were ADDED because they had already risen, so holding
    them from the start manufactures the return rather than discovering it.
    """
    frame = pd.DataFrame({
        "ticker": ["PLTR", "VST", "MSFT", "ODD"],
        "name": ["Palantir", "Vistra", "Microsoft", "Odd"],
        "sector": ["IT", "Utilities", "IT", "IT"],
        "industry": ["", "", "", ""],
        "date_added": [date(2024, 9, 23), date(2024, 5, 8), date(1994, 6, 1), None],
    })

    early = set(universe.members_as_of(frame, date(2024, 1, 2))["ticker"])
    assert "PLTR" not in early and "VST" not in early
    assert "MSFT" in early
    # An unknown inclusion date means "already a member" — the conservative
    # reading for a name that appears on the list at all.
    assert "ODD" in early

    mid = set(universe.members_as_of(frame, date(2024, 6, 1))["ticker"])
    assert "VST" in mid and "PLTR" not in mid

    late = set(universe.members_as_of(frame, date(2025, 1, 2))["ticker"])
    assert {"PLTR", "VST", "MSFT", "ODD"} <= late


def test_missing_inclusion_dates_are_reported_not_silently_ignored():
    """A no-op filter must be visible, because it restores the whole bias.

    members_as_of cannot filter a frame with no date_added column, and
    returning it untouched is the only safe behaviour. The danger is that
    this looks identical to a working filter, so the backtest has to say so.
    """
    import sys as _sys
    _sys.path.insert(0, str(ROOT / "scripts"))
    import backtest as bt

    without = pd.DataFrame({"ticker": ["AAA"], "name": ["A"], "sector": ["IT"],
                            "industry": [""]})
    # No filtering is possible...
    assert len(universe.members_as_of(without, date(2024, 1, 2))) == 1
    # ...so the report must flag it loudly.
    diag = bt._membership_diagnostics(without, date(2024, 1, 2), date(2026, 1, 1))
    assert diag["inclusion_dates_available"] is False
    assert "NONE" in diag["effect"]

    with_dates = pd.DataFrame({
        "ticker": ["AAA", "BBB"], "name": ["A", "B"], "sector": ["IT", "IT"],
        "industry": ["", ""],
        "date_added": [date(1990, 1, 1), date(2025, 6, 1)],
    })
    diag2 = bt._membership_diagnostics(with_dates, date(2024, 1, 2), date(2026, 1, 1))
    assert diag2["inclusion_dates_available"] is True
    assert diag2["joined_index_during_period"] == 1
    assert diag2["excluded_at_start"] == 1


def test_historical_load_universe_applies_the_inclusion_filter():
    """End to end: a pre-archive replay date must not see later joiners."""
    import tempfile
    import shutil as _shutil

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _shutil.copy2(ROOT / "config.yml", root / "config.yml")
        cfg = Config.load(root / "config.yml")
        cfg.root = root

        csv_path = cfg.path("universe_csv")
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({
            "ticker": ["PLTR", "MSFT"], "name": ["Palantir", "Microsoft"],
            "sector": ["IT", "IT"], "industry": ["", ""],
            "date_added": ["2024-09-23", "1994-06-01"],
        }).to_csv(csv_path, index=False)

        # No archived membership exists for 2024, so this takes the fallback
        # path — which is precisely where the bias used to live.
        got = universe.load_universe(cfg, allow_network=False, asof=date(2024, 1, 2))
        assert set(got["ticker"]) == {"MSFT"}, \
            "the fallback path let a future constituent through"


def test_outcome_ledger_is_identical_whether_rebuilt_once_or_every_session():
    """Deferring the rebuild must not change what the learner will read.

    A replay used to re-read and rebuild the whole decision ledger every
    simulated session — hundreds of thousands of rows by the end, which is
    both quadratic and where the mixed-dtype warnings came from. Deriving it
    only on the final session is safe ONLY because the rebuild is a pure
    function of decision_history and trades. This asserts that property
    rather than trusting it.
    """
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        decisions = root / "decision_history.csv"
        trades = root / "trades.csv"

        rows = []
        for day in range(1, 6):
            for ticker in ("AAA", "BBB", "CCC"):
                rows.append({
                    "data_date": f"2026-01-0{day}", "ticker": ticker,
                    "signal_id": f"2026-01-0{day}:{ticker}",
                    "composite": 1.0 + day, "rank": 1, "rank_percentile": 0.9,
                    "eligible": True, "portfolio_action": "NO_ACTION",
                })
        pd.DataFrame(rows).to_csv(decisions, index=False)
        pd.DataFrame([{
            "trade_id": 1, "ticker": "AAA", "name": "A", "sector": "Tech",
            "signal_id": "2026-01-02:AAA", "signal_date": "2026-01-02",
            "entry_date": "2026-01-03", "entry_price": 10.0,
            "exit_date": "2026-01-05", "exit_price": 12.0, "shares": 1.0,
            "cost_basis": 10.0, "proceeds": 12.0, "pnl": 2.0,
            "return_pct": 0.2, "bars_held": 2, "exit_reason": "signal",
            "av_verdict": "confirmed",
        }]).to_csv(trades, index=False)

        once = root / "once.csv"
        lifecycle.reconcile_signal_outcomes(decisions, trades, once)

        repeated = root / "repeated.csv"
        for _ in range(5):
            lifecycle.reconcile_signal_outcomes(decisions, trades, repeated)

        a = pd.read_csv(once)
        b = pd.read_csv(repeated)
        pd.testing.assert_frame_equal(a, b)
        assert len(a) == 1, "one closed trade should produce one outcome row"
        assert a.iloc[0]["feature_link_status"] in ("linked", "linked_reconstructed")


def test_one_short_driver_does_not_disable_the_whole_macro_block():
    """A late-starting series must cost its own column, not every column.

    The design matrix needs all drivers present in a week, so dropna() on
    the changes frame intersects their histories. FRED returned high-yield
    spreads only from 2023-10-31 while the others went back years, which cut
    the fit window from 159 weeks to 30 — below min_observations — and
    disabled the macro block entirely. Three sweeps ran with it inert.

    The credit driver has since moved to the Moody's Baa series, which FRED
    publishes in full, so this particular short series is no longer in use.
    The guard still matters: any driver can start late or be withdrawn.
    """
    weeks = pd.date_range("2022-01-07", periods=120, freq="W-FRI")
    rng = np.random.default_rng(4)
    changes = pd.DataFrame({
        "oil_wti": rng.normal(0, 0.03, len(weeks)),
        "treasury_10y": rng.normal(0, 0.08, len(weeks)),
        # Present only for the last 20 weeks, as a late-starting series is.
        "high_yield_spread": [np.nan] * (len(weeks) - 20) + list(
            rng.normal(0, 0.1, 20)),
    }, index=weeks)

    days = pd.bdate_range("2021-12-01", weeks[-1])
    close = pd.DataFrame({
        f"T{i:02d}": 100.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.013, len(days))))
        for i in range(30)
    }, index=days)

    betas = macro_fac.estimate_betas(close, changes, window_weeks=104,
                                     min_obs=60)
    assert not betas.empty, "a single short driver disabled the whole fit"
    assert "beta_oil_wti" in betas.columns
    assert "beta_treasury_10y" in betas.columns
    assert "beta_high_yield_spread" not in betas.columns, \
        "the short driver should be dropped, not fitted on 20 weeks"
    assert len(betas) == 30


def test_drawdown_breaker_cannot_latch_forever():
    """The breaker must be able to release; otherwise it is a one-way valve.

    Found in the 2024-2026 replay: the breaker latched on 2025-02-28 and
    never released, so the last 420 of 711 sessions opened no positions at
    all. The cause is circular — the breaker blocks the buying the book
    needs to recover, positions keep exiting on signal weakness and are not
    replaced, equity drifts to cash, and the drawdown can never fall back
    within resume_below of a peak the book can no longer reach.
    """
    cfg = _cfg()
    cfg.strategy["drawdown_pause_max_sessions"] = 10
    state = portfolio.PortfolioState.new(10_000.0)
    ladder = portfolio.Ladder(cfg, state)

    # Deep drawdown with no recovery, exactly the shape that deadlocked.
    state.peak_equity = 10_000.0
    events = ladder._update_drawdown(7_000.0, date(2025, 1, 2))
    assert any(e["event"] == "drawdown_protection_activated" for e in events)
    assert state.drawdown_paused

    released = None
    for i in range(1, 30):
        state.bar_count += 1
        got = ladder._update_drawdown(7_000.0, date(2025, 2, 1))
        if any(e["event"] == "drawdown_protection_resumed" for e in got):
            released = i
            break
    assert released is not None, "the breaker never released — still a deadlock"
    assert not state.drawdown_paused
    assert released >= 10, "released before the cooling-off period elapsed"

    # The breaker's reference is reset on a timed release, or it would
    # re-trip immediately against the same unreachable peak.
    state.bar_count += 1
    again = ladder._update_drawdown(7_000.0, date(2025, 2, 2))
    assert not any(e["event"] == "drawdown_protection_activated" for e in again)
    assert not state.drawdown_paused

    # Reported drawdown still measures the true all-time peak.
    assert abs(state.peak_equity - 10_000.0) < TOL
    assert abs(state.current_drawdown_pct - 0.30) < 1e-6


def test_breaker_still_fires_on_a_fresh_drawdown_after_release():
    """A timed release must not disarm the breaker permanently."""
    cfg = _cfg()
    cfg.strategy["drawdown_pause_max_sessions"] = 5
    state = portfolio.PortfolioState.new(10_000.0)
    ladder = portfolio.Ladder(cfg, state)
    state.peak_equity = 10_000.0

    ladder._update_drawdown(7_500.0, date(2025, 1, 2))
    assert state.drawdown_paused
    for _ in range(6):
        state.bar_count += 1
        ladder._update_drawdown(7_500.0, date(2025, 1, 10))
    assert not state.drawdown_paused, "should have released on the timer"

    # A new 25% fall from the post-release reference must trip it again.
    state.bar_count += 1
    events = ladder._update_drawdown(5_500.0, date(2025, 3, 1))
    assert any(e["event"] == "drawdown_protection_activated" for e in events)
    assert state.drawdown_paused


def test_macro_betas_work_when_drivers_start_before_prices():
    """The 2020 replay's case: drivers from 2017, prices only from 2018-08.

    Price history shorter than the 104-week window put the all-NaN first
    row of weekly returns inside the window, and the gap-free filter
    dropped every ticker. With 70+ weeks of overlap (above the 60-week
    minimum) the betas must be estimated.
    """
    rng = np.random.default_rng(31)
    weeks = pd.date_range("2017-08-11", "2020-01-03", freq="W-FRI")
    changes = pd.DataFrame({
        "oil_wti": rng.normal(0, 0.03, len(weeks)),
        "treasury_10y": rng.normal(0, 0.08, len(weeks)),
    }, index=weeks).iloc[1:]
    days = pd.bdate_range("2018-08-27", "2020-01-03")     # starts a year later
    close = pd.DataFrame(
        {f"T{i:02d}": 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, len(days))))
         for i in range(20)}, index=days)
    overlap = len(close.resample("W-FRI").last()) - 1
    assert 60 <= overlap < 104, overlap      # the exact regime that failed

    betas = macro_fac.estimate_betas(close, changes, window_weeks=104, min_obs=60)
    assert not betas.empty, betas.attrs.get("unavailable_reason")
    assert len(betas) == 20


def test_absent_macro_block_reports_which_gate_closed():
    """"Unavailable" alone is useless; every bail-out must name its cause."""
    empty = macro_mod.normalise(pd.DataFrame(columns=["date", "series_id", "value"]))
    got = macro_fac.macro_tilt(pd.DataFrame(), empty, date(2026, 1, 1), {})
    assert got.empty
    assert got.attrs.get("unavailable_reason"), "no reason reported"

    # Every ticker missing at least one week is the quiet one: the
    # cross-section clears the observation bar and still yields no betas.
    weeks = pd.date_range("2024-01-05", periods=90, freq="W-FRI")
    rng = np.random.default_rng(8)
    changes = pd.DataFrame(
        {"oil_wti": rng.normal(0, 0.03, len(weeks)),
         "treasury_10y": rng.normal(0, 0.08, len(weeks))}, index=weeks)
    days = pd.bdate_range("2023-12-01", weeks[-1])
    close = pd.DataFrame(
        {f"T{i:02d}": 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, len(days))))
         for i in range(12)}, index=days)
    # Blank a WHOLE week per column, a different one each time. A single
    # missing day costs nothing: the weekly resample takes the last
    # non-missing print, so only a fully absent week becomes a gap — which
    # is worth knowing in itself, and is asserted as a control below.
    iso_weeks = close.index.isocalendar().week.to_numpy()
    distinct = sorted(set(iso_weeks))[5:5 + len(close.columns)]
    holed = close.copy()
    for col, week in zip(holed.columns, distinct):
        holed.loc[iso_weeks == week, col] = np.nan

    betas = macro_fac.estimate_betas(holed, changes, window_weeks=104, min_obs=60)
    assert betas.empty, "every ticker has a gap, so there is nothing to fit"
    reason = betas.attrs.get("unavailable_reason", "")
    assert "gap-free" in reason, f"unexpected reason: {reason!r}"

    # Control: holes in a few names must cost only those names.
    few = close.copy()
    for col, week in zip(list(few.columns)[:3], distinct):
        few.loc[iso_weeks == week, col] = np.nan
    partial = macro_fac.estimate_betas(few, changes, window_weeks=104, min_obs=60)
    assert len(partial) == len(close.columns) - 3, (
        "a gap in one name must not cost the others their betas"
    )


def test_ledger_widens_for_a_new_column_instead_of_dropping_it():
    """The live ledger predates the macro block; block_macro must be kept.

    Aligning to the old header dropped it every day. A new column now widens
    the file once: old rows read back empty, new rows carry the value, and
    nothing shifts.
    """
    cfg = _cfg()
    state = portfolio.PortfolioState.new(10_000.0)
    tickers = ["AAA", "BBB"]
    with tempfile.TemporaryDirectory() as td:
        cfg.root = Path(td)
        path = cfg.path("decision_history_csv")
        path.parent.mkdir(parents=True, exist_ok=True)
        first = _ledger_scored(tickers, z_macro=False)
        pipeline._append_decision_history(
            cfg, first, state, pd.Timestamp("2020-01-02"), None, [], {})
        # Simulate a file written before the macro block existed.
        old = pd.read_csv(path).drop(columns=["block_macro"])
        old.to_csv(path, index=False)
        second = _ledger_scored(tickers, z_macro=False)
        second["block_macro"] = [0.7, -0.3]
        pipeline._append_decision_history(
            cfg, second, state, pd.Timestamp("2020-01-03"), None, [], {})
        back = pd.read_csv(path)
    assert "block_macro" in back.columns
    day1 = back[back["data_date"] == "2020-01-02"]
    day2 = back[back["data_date"] == "2020-01-03"].set_index("ticker")
    assert day1["block_macro"].isna().all()
    assert list(day2.loc[tickers, "block_macro"]) == [0.7, -0.3]
    assert list(day2.loc[tickers, "composite"]) == list(second.loc[tickers, "composite"])


def test_ledger_still_dedupes_a_rerun_session_with_the_date_cache():
    """Skipping the key read must never let a re-run write duplicates."""
    cfg = _cfg()
    state = portfolio.PortfolioState.new(10_000.0)
    tickers = ["AAA", "BBB", "CCC"]
    with tempfile.TemporaryDirectory() as td:
        cfg.root = Path(td)
        path = cfg.path("decision_history_csv")
        path.parent.mkdir(parents=True, exist_ok=True)
        scored = _ledger_scored(tickers, z_macro=True)
        day1, day2 = pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-03")
        pipeline._append_decision_history(cfg, scored, state, day1, None, [], {})
        pipeline._append_decision_history(cfg, scored, state, day2, None, [], {})
        pipeline._append_decision_history(cfg, scored, state, day2, None, [], {})  # re-run
        assert len(pd.read_csv(path)) == 6
        # An outside write (another process, a git pull) changes the size;
        # the cache must notice rather than trust its stale date set.
        extra = pd.read_csv(path).iloc[:3].assign(data_date="2020-01-06")
        extra.to_csv(path, mode="a", header=False, index=False)
        pipeline._append_decision_history(cfg, scored, state, pd.Timestamp("2020-01-06"),
                                          None, [], {})
        back = pd.read_csv(path)
    assert len(back) == 9
    assert not back.duplicated(subset=["data_date", "ticker"]).any()


def test_partly_published_bar_is_not_taken_as_a_session():
    """2026-12-17: Yahoo had the day's bar for only some names."""
    cfg = _cfg()
    days = pd.bdate_range("2026-12-10", "2026-12-17")
    names = [f"T{i}" for i in range(20)] + ["SPY"]
    close = pd.DataFrame(100.0, index=days, columns=names)
    close.iloc[-1, 3:] = np.nan                    # only 3 of 21 names have 12-17
    c, o, v = pipeline._trim_incomplete_tail(cfg, close, close.copy(), close.copy())
    assert c.index.max() == pd.Timestamp("2026-12-16")
    assert o.index.max() == pd.Timestamp("2026-12-16")
    # Complete except the benchmark: still not a session.
    close2 = pd.DataFrame(100.0, index=days, columns=names)
    close2.loc[days[-1], "SPY"] = np.nan
    c2, _, _ = pipeline._trim_incomplete_tail(cfg, close2, close2, close2)
    assert c2.index.max() == pd.Timestamp("2026-12-16")
    # A few names missing (halts, delistings): still a session.
    close3 = pd.DataFrame(100.0, index=days, columns=names)
    close3.iloc[-1, :2] = np.nan
    c3, _, _ = pipeline._trim_incomplete_tail(cfg, close3, close3, close3)
    assert c3.index.max() == pd.Timestamp("2026-12-17")


def _credit_macro(baa: list[float] | None, hy: list[float] | None):
    """Macro frame carrying either or both credit spreads."""
    rows = []
    for series_id, values in (("BAA10Y", baa), ("BAMLH0A0HYM2", hy)):
        if not values:
            continue
        dates = pd.date_range("2024-01-01", periods=len(values), freq="D")
        rows += [{"date": d, "series_id": series_id, "value": v}
                 for d, v in zip(dates, values)]
    return macro_mod.normalise(pd.DataFrame(
        rows or [], columns=["date", "series_id", "value"]
    ))


def test_credit_regime_prefers_the_series_published_in_full():
    """FRED serves only a rolling 3 years of the high-yield spread.

    An ICE licensing restriction, effective April 2026: requesting 2017
    returns 2023 onward with no error, so a long replay loses credit for
    most of its window without anything looking broken. The Moody's Baa
    series is public domain and complete, so it is what gets read — and the
    two must not be allowed to disagree silently.
    """
    rng = np.random.default_rng(5)
    # Baa says stress (latest print above its own range); HY says calm.
    baa = list(rng.uniform(1.5, 3.0, 599)) + [3.4]
    hy = list(rng.uniform(3.0, 7.0, 119)) + [2.4]
    asof = date(2026, 1, 1)
    cfg = _cfg()

    both = regime_mod.assess(cfg, None, _credit_macro(baa, hy), asof)
    assert both.components["credit"] < 0.25, (
        "credit was scored from the high-yield series, which only covers "
        f"a rolling window: got {both.components['credit']}"
    )

    # With Baa gone the high-yield series is the fallback, not dead weight.
    hy_only = regime_mod.assess(cfg, None, _credit_macro(None, hy), asof)
    assert hy_only.components["credit"] > 0.75
    assert not any("credit" in note for note in hy_only.notes)

    # Neither available: credit drops out, and the blend renormalises
    # rather than treating absent credit as stress.
    neither = regime_mod.assess(cfg, None, _credit_macro(None, None), asof)
    assert not np.isfinite(neither.components["credit"])
    assert any("credit" in note for note in neither.notes)


def test_macro_drivers_use_a_credit_series_with_complete_history():
    """The beta regression needs every driver present across the window."""
    assert "baa_spread" in macro_fac.DRIVERS
    assert "high_yield_spread" not in macro_fac.DRIVERS, (
        "a driver restricted to a rolling 3-year window changes definition "
        "mid-replay and takes the whole design matrix down before that"
    )
    assert "baa_spread" in macro_mod.BY_LABEL
    assert macro_mod.BY_LABEL["baa_spread"].series_id == "BAA10Y"


def _ic_panel_fixture(sessions: int = 320, tickers: int = 160):
    """A synthetic world whose answer is known in advance.

    Every name carries a permanent drift plus daily noise, so the drift is
    the one thing a signal could legitimately detect. `daily[j]` is the
    return INTO `open[j]`, which fixes what each probe below should score.
    """
    rng = np.random.default_rng(11)
    names = [f"T{i:03d}" for i in range(tickers)]
    dates = pd.bdate_range("2020-01-02", periods=sessions)
    drift = rng.normal(0, 0.0012, tickers)
    noise = rng.normal(0, 0.016, (sessions, tickers))
    daily = drift[None, :] + noise
    opens = 100.0 * np.exp(np.cumsum(daily, axis=0))

    prices = pd.DataFrame({
        "date": np.repeat(dates, tickers),
        "ticker": np.tile(names, sessions),
        "open": opens.ravel(), "close": opens.ravel(),
        "high": opens.ravel(), "low": opens.ravel(), "volume": 1e6,
    })
    rows = pd.DataFrame({
        "data_date": np.repeat(dates.strftime("%Y-%m-%d"), tickers),
        "ticker": np.tile(names, sessions),
        "sector": "Test", "eligible": True, "exclude_reason": "",
        "rank_percentile": rng.random(sessions * tickers),
        "composite": np.tile(drift, sessions),
        "blocks_used": 3, "last_close": opens.ravel(),
        # the permanent drift: must be detected
        "block_real": np.tile(drift, sessions),
        # fresh noise: must score zero
        "block_noise": rng.normal(0, 1, sessions * tickers),
        # the overnight shock between the signal close and the entry open.
        # The strategy cannot capture it, so a correctly aligned window
        # excludes it and this must score zero. Drift is deliberately NOT
        # included — it would make the probe a proxy for the real signal.
        "block_gap": np.vstack([noise[1:, :], np.zeros((1, tickers))]).ravel(),
    })
    return prices, rows


class _PanelCfg:
    def __init__(self, path):
        self._path = path

    def path(self, key):
        assert key == "decision_history_csv", key
        return self._path

    def __getitem__(self, key):
        assert key == "metric_blocks", key
        return {"real": [], "noise": [], "gap": []}


def test_factor_panel_measures_only_returns_the_strategy_could_capture():
    """The IC panel must detect a real signal and nothing else.

    Three probes with known answers. If the forward window were off by one
    session, `block_gap` would pick up the entry gap and score positive —
    the power check below confirms that detector actually fires, so its
    zero here is meaningful rather than vacuous.
    """
    sys.path.insert(0, str(ROOT / "scripts"))
    import factor_ic

    prices, rows = _ic_panel_fixture()
    horizon = 21
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        hist = work / "decision_history.csv"
        rows.to_csv(hist, index=False)
        count = backtest_mod._export_factor_panel(_PanelCfg(hist), prices, work)
        assert count == len(rows)

        panel_path = work / "factor_panel.csv.gz"
        raw = pd.read_csv(panel_path)

        # Alignment, verified against an independently computed value.
        wide = prices.pivot_table(index="date", columns="ticker", values="open")
        t0 = 40
        signal_date = wide.index[t0].strftime("%Y-%m-%d")
        expected = wide.iloc[t0 + 1 + horizon]["T000"] / wide.iloc[t0 + 1]["T000"] - 1
        got = raw.loc[(raw["data_date"] == signal_date) & (raw["ticker"] == "T000"),
                      f"fwd_ret_{horizon}"]
        assert abs(float(got.iloc[0]) - expected) < 1e-9, "forward window misaligned"

        df = factor_ic.load_panel(panel_path, horizon)
        scores = {}
        for col in ("block_real", "block_noise", "block_gap"):
            ics = factor_ic.ic_series(df, col)
            t_stat, _ = factor_ic.newey_west_tstat(ics, lag=horizon)
            scores[col] = (float(ics.mean()), float(t_stat), ics)

        real_ic, real_t, real_ics = scores["block_real"]
        assert real_ic > 0.2, f"known signal not detected: IC={real_ic}"
        assert real_t > 2, f"known signal not significant: t={real_t}"
        for col in ("block_noise", "block_gap"):
            ic, t_stat, _ = scores[col]
            assert abs(ic) < 0.02, f"{col} should carry no signal, got IC={ic}"
            assert abs(t_stat) < 2.5, f"{col} should not be significant, t={t_stat}"

        # Newey-West must shrink the naive statistic on overlapping windows.
        naive = real_ic / (real_ics.std(ddof=1) / np.sqrt(len(real_ics)))
        assert naive > real_t * 1.5, (
            f"overlap correction did not bite: naive {naive}, NW {real_t}"
        )

        # Power check: start the window one session early and the canary
        # must fire. A probe that cannot fail would prove nothing above.
        bad_exit = wide.shift(-horizon)
        bad = (bad_exit.where(bad_exit > 0) / wide.where(wide > 0) - 1.0).stack().dropna()
        bad.index.names = ["date", "ticker"]
        check = raw.copy()
        check["date"] = pd.to_datetime(check["data_date"])
        check = check.set_index(["date", "ticker"])
        check["fwd_bad"] = bad
        check = check.reset_index().dropna(subset=["fwd_bad"])
        check["excess"] = check["fwd_bad"] - check.groupby(
            "data_date")["fwd_bad"].transform("mean")
        bad_ic = float(factor_ic.ic_series(check, "block_gap").mean())
        assert bad_ic > 0.05, f"canary cannot detect an off-by-one: IC={bad_ic}"


def test_factor_panel_decile_profile_is_monotone_for_a_monotone_signal():
    sys.path.insert(0, str(ROOT / "scripts"))
    import factor_ic

    prices, rows = _ic_panel_fixture()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        hist = work / "decision_history.csv"
        rows.to_csv(hist, index=False)
        backtest_mod._export_factor_panel(_PanelCfg(hist), prices, work)
        df = factor_ic.load_panel(work / "factor_panel.csv.gz", 21)
        profile = factor_ic.decile_profile(df, "composite")

    assert len(profile) == 10
    means = profile["mean"]
    # learn.spearman, not pandas' method="spearman", which imports scipy —
    # a dependency this project does not declare and the runner will not have.
    rho = learn.spearman(pd.Series(means.to_numpy()),
                         pd.Series(range(len(means)), dtype=float),
                         minimum_n=3)
    assert rho > 0.9, f"monotone signal gave a non-monotone profile: rho={rho}"
    assert means.iloc[-1] > means.iloc[0]
    # A genuine signal must NOT look like the volatility tilt: the middle
    # deciles sit between the tails rather than below both of them.
    assert means.iloc[0] < means.iloc[2:8].mean() < means.iloc[-1]
    assert (profile["dispersion"] > 0).all()


# ---------------------------------------------------------------------------
# EDGAR point-in-time fundamentals
# ---------------------------------------------------------------------------
def _edgar_company(week_based=False, years=5, **kw):
    """A filer with distinct values every quarter, so any misalignment shows."""
    first = date(2018, 9, 29) if week_based else date(2018, 12, 31)
    quarters = efx.fiscal_quarters(first, years, week_based=week_based)
    keys = [(fy, q) for fy, q, *_ in quarters]
    rev = {k: 1000.0 + 97 * i + 13 * (i % 3) for i, k in enumerate(keys)}
    ni = {k: 100.0 + 11 * i - 40 * (i % 4 == 2) for i, k in enumerate(keys)}
    ocf = {k: 150.0 + 7 * i + 25 * (i % 2) for i, k in enumerate(keys)}
    shares = {k: 1_000_000.0 - 1_000 * i for i, k in enumerate(keys)}
    equity = {k: 5_000.0 + 50 * i for i, k in enumerate(keys)}
    payload = efx.build_payload(
        quarters,
        {"revenue": rev, "net_income": ni, "ocf": ocf, "shares_diluted": shares},
        instants={"equity": equity}, **kw,
    )
    return quarters, {"revenue": rev, "net_income": ni, "ocf": ocf}, payload


def _true_ttm(series, quarters, idx):
    keys = [(fy, q) for fy, q, *_ in quarters]
    return sum(series[k] for k in keys[idx - 3: idx + 1])


def _check_ttm_every_quarter(week_based, **kw):
    quarters, truth, payload = _edgar_company(week_based=week_based, **kw)
    facts = edgar_mod.parse_companyfacts(payload)
    checked = 0
    for idx, (fy, q, _fs, _qs, qe) in enumerate(quarters):
        if fy == 0:
            continue       # no prior year filed yet: nothing to subtract
        lag = 60 if q == 4 else 35
        cutoff = pd.Timestamp(qe + timedelta(days=lag + 1))
        state = edgar_mod.state_at(facts, cutoff)
        assert state is not None
        assert state["period_end"] == pd.Timestamp(qe), (fy, q)
        for field, key in (("revenue", "revenue_ttm"), ("net_income", "net_income_ttm"),
                           ("ocf", "ocf_ttm")):
            want = _true_ttm(truth[field], quarters, idx)
            assert abs(state[key] - want) < 1e-6, (
                f"{key} fy{fy} q{q} ({'52/53-wk' if week_based else 'calendar'}): "
                f"got {state[key]}, want {want}")
        # Discrete quarter too, including Q4, which is never filed alone.
        assert abs(state["revenue_q"] - truth["revenue"][(fy, q)]) < 1e-6, (fy, q)
        # And the same quarter a year earlier, which drives both growth
        # ratios. Without this check a broken "one year back" window went
        # unnoticed: the trailing sums still came out right through the
        # four-quarter fallback, while growth silently became NaN.
        for field, key in (("revenue", "revenue_q_prior"),
                           ("net_income", "net_income_q_prior")):
            want = truth[field][(fy - 1, q)]
            assert abs(state[key] - want) < 1e-6, (
                f"{key} fy{fy} q{q} ({'52/53-wk' if week_based else 'calendar'}): "
                f"got {state[key]}, want {want}")
        checked += 1
    assert checked >= 12


def test_edgar_ttm_matches_the_true_four_quarter_sum_every_quarter():
    """Revenue has quarterly facts; operating cash flow is YTD-only, as in
    real 10-Qs, so it can only be rebuilt as FY + YTD - prior-year YTD."""
    _check_ttm_every_quarter(week_based=False)


def test_edgar_ttm_survives_52_53_week_fiscal_years():
    """Period ends drift across calendar days and a 53rd week appears."""
    _check_ttm_every_quarter(week_based=True)


def test_edgar_ttm_survives_a_revenue_tag_switch():
    """Filers moved to the contract-revenue tag in 2018 — mid-series."""
    _check_ttm_every_quarter(week_based=False, tag_switch_year=2)


def test_edgar_values_are_invisible_until_the_day_after_filing():
    quarters, _, payload = _edgar_company()
    facts = edgar_mod.parse_companyfacts(payload)
    _fy, _q, _fs, _qs, qe = quarters[9]
    _pfy, _pq, _pfs, _pqs, prev_qe = quarters[8]
    filed = pd.Timestamp(qe + timedelta(days=35))
    on_filing_day = edgar_mod.state_at(facts, filed)
    assert on_filing_day["period_end"] == pd.Timestamp(prev_qe), (
        "a filing was visible on its own filing day — acceptance can come "
        "after the close, so it must wait for the next day")
    next_day = edgar_mod.state_at(facts, filed + pd.Timedelta(days=1))
    assert next_day["period_end"] == pd.Timestamp(qe)


def test_edgar_restatement_replaces_the_original_only_from_its_own_filing():
    """The market saw the original number until the revision was filed."""
    quarters, truth, _ = _edgar_company()
    fy, q, _fs, _qs, qe = quarters[9]
    revised_on = qe + timedelta(days=50)          # after the 10-Q, before the next
    _, _, payload = _edgar_company(restate={("revenue", fy, q): (12_345.0, revised_on)})
    facts = edgar_mod.parse_companyfacts(payload)

    before = edgar_mod.state_at(facts, pd.Timestamp(revised_on))
    after = edgar_mod.state_at(facts, pd.Timestamp(revised_on) + pd.Timedelta(days=1))
    assert before["revenue_q"] == truth["revenue"][(fy, q)], "revision leaked backwards"
    assert after["revenue_q"] == 12_345.0, "revision never took effect"


def test_edgar_parse_keeps_only_periodic_reports_in_known_units():
    payload = {"facts": {"us-gaap": {"Revenues": {"units": {
        "USD": [
            {"start": "2020-01-01", "end": "2020-03-31", "val": 10, "filed": "2020-05-01", "form": "10-Q"},
            {"start": "2020-01-01", "end": "2020-03-31", "val": 99, "filed": "2020-04-20", "form": "8-K"},
        ],
        "EUR": [
            {"start": "2020-01-01", "end": "2020-03-31", "val": 7, "filed": "2020-05-01", "form": "10-Q"},
        ],
    }}, "SomethingUnmapped": {"units": {"USD": [
        {"start": "2020-01-01", "end": "2020-03-31", "val": 1, "filed": "2020-05-01", "form": "10-Q"}]}}}}}
    facts = edgar_mod.parse_companyfacts(payload)
    assert facts["value"].tolist() == [10.0]
    assert facts["field"].tolist() == ["revenue"]


def test_edgar_split_factor_counts_only_splits_after_the_share_filing():
    """NVDA: 4:1 in 2021, 10:1 in 2024. A 2020 filing needs both, a 2022
    filing only the second, anything after mid-2024 neither."""
    splits = pd.Series([4.0, 10.0], index=pd.to_datetime(["2021-07-20", "2024-06-10"]))
    assert edgar_mod.split_factor(splits, pd.Timestamp("2020-11-18")) == 40.0
    assert edgar_mod.split_factor(splits, pd.Timestamp("2022-05-27")) == 10.0
    assert edgar_mod.split_factor(splits, pd.Timestamp("2024-08-28")) == 1.0
    assert edgar_mod.split_factor(splits, None) == 1.0
    assert edgar_mod.split_factor(pd.Series(dtype=float), pd.Timestamp("2020-01-01")) == 1.0


def test_edgar_ratios_never_turn_a_loss_into_a_cheap_multiple():
    """A negative P/E or P/B would rank as the cheapest stock in the index."""
    frame = pd.DataFrame({
        "market_cap": [1000.0, 1000.0, 1000.0],
        "net_income_ttm": [50.0, -20.0, 50.0],
        "equity": [400.0, 400.0, -100.0],
        "revenue_ttm": [800.0, 800.0, 800.0],
        "gross_profit_ttm": [300.0, 300.0, 300.0],
        "operating_income_ttm": [80.0, -30.0, 80.0],
        "dna_ttm": [20.0, 10.0, 20.0],
        "ocf_ttm": [90.0, 10.0, 90.0],
        "capex_ttm": [30.0, 5.0, 30.0],
        "debt": [200.0, 200.0, 200.0],
        "cash": [50.0, 50.0, 50.0],
        "revenue_q": [210.0, 210.0, 210.0],
        "revenue_q_prior": [200.0, 200.0, 200.0],
        "net_income_q": [15.0, -5.0, 15.0],
        "net_income_q_prior": [10.0, 10.0, -10.0],
    })
    r = edgar_mod.ratios(frame)
    assert abs(r.loc[0, "pe_ratio"] - 20.0) < 1e-9
    assert abs(r.loc[0, "ev_ebitda"] - 1150.0 / 100.0) < 1e-9
    assert abs(r.loc[0, "fcf_yield"] - 0.06) < 1e-9
    assert abs(r.loc[0, "revenue_growth"] - 0.05) < 1e-9
    assert np.isnan(r.loc[1, "pe_ratio"]), "loss-maker given a P/E"
    assert np.isnan(r.loc[1, "ev_ebitda"]), "negative EBITDA given a multiple"
    assert np.isnan(r.loc[2, "pb_ratio"]), "negative equity given a P/B"
    assert np.isnan(r.loc[2, "roe"])
    # Growth off a negative base is measured against its magnitude.
    assert abs(r.loc[2, "earnings_growth"] - 2.5) < 1e-9


def _edgar_states(filings):
    """Minimal statement states: [(filed, period_end, shares)]."""
    rows = []
    for filed, period_end, shares in filings:
        rows.append({
            "period_end": pd.Timestamp(period_end), "filed": pd.Timestamp(filed),
            "available_from": pd.Timestamp(filed) + pd.Timedelta(days=1),
            "revenue_ttm": 400e6, "gross_profit_ttm": 200e6,
            "operating_income_ttm": 80e6, "net_income_ttm": 50e6,
            "dna_ttm": 20e6, "ocf_ttm": 70e6, "capex_ttm": 10e6,
            "revenue_q": 105e6, "revenue_q_prior": 100e6,
            "net_income_q": 13e6, "net_income_q_prior": 12e6,
            "equity": 250e6, "debt": 100e6, "cash": 40e6,
            "shares": shares, "shares_filed": pd.Timestamp(filed),
        })
    return pd.DataFrame(rows)


def test_edgar_market_cap_is_continuous_through_a_split():
    """The builder's central hazard, end to end.

    Before a 10:1 split the company files 1m shares and trades at $500;
    afterwards it files 10m and trades at $50. The cache holds prices already
    adjusted to today's basis — $50 throughout. Built naively, market cap
    would read $50m before the split and $500m after; correctly, $500m both
    sides, because only splits after a count was filed still need applying.
    """
    from scripts import build_edgar_fundamentals as bef

    split_day = pd.Timestamp("2022-06-01")
    states = _edgar_states([
        ("2021-11-01", "2021-09-30", 1_000_000.0),
        ("2022-02-15", "2021-12-31", 1_000_000.0),
        ("2022-05-02", "2022-03-31", 1_000_000.0),
        ("2022-08-01", "2022-06-30", 10_000_000.0),   # filed after the split
        ("2022-11-01", "2022-09-30", 10_000_000.0),
    ])
    days = pd.bdate_range("2021-10-01", "2022-12-31")
    adjusted_close = pd.Series(50.0, index=days)
    splits = pd.Series([10.0], index=[split_day])
    weeks = pd.date_range("2021-11-07", "2022-12-25", freq="W-SUN")

    rows = bef.weekly_rows("TEST", states, adjusted_close, splits, weeks)
    mcap = rows["market_cap"].dropna()
    assert len(mcap) == len(weeks)
    assert np.allclose(mcap, 500e6), (
        f"market cap not continuous through the split: "
        f"{sorted(set(mcap.round(-6)))}")
    # P/E follows: $500m / $50m earnings.
    assert np.allclose(rows["pe_ratio"].dropna(), 10.0)


def test_edgar_weekly_rows_use_a_filing_only_after_it_was_made():
    from scripts import build_edgar_fundamentals as bef

    states = _edgar_states([("2022-02-15", "2021-12-31", 1e6),
                            ("2022-05-04", "2022-03-31", 1e6)])
    states.loc[1, "net_income_ttm"] = 100e6           # the new filing doubles NI
    close = pd.Series(100.0, index=pd.bdate_range("2022-01-01", "2022-06-30"))
    weeks = pd.date_range("2022-02-20", "2022-06-26", freq="W-SUN")
    rows = bef.weekly_rows("TEST", states, close, pd.Series(dtype=float), weeks)
    rows["asof"] = pd.to_datetime(rows["asof"])
    before = rows[rows["asof"] < pd.Timestamp("2022-05-05")]["pe_ratio"]
    after = rows[rows["asof"] >= pd.Timestamp("2022-05-05")]["pe_ratio"]
    assert np.allclose(before, 100e6 / 50e6)
    assert np.allclose(after, 100e6 / 100e6)
    # Snapshots are Sundays, built from Friday's close.
    assert (rows["asof"].dt.dayofweek == 6).all()


def test_edgar_quality_report_refuses_a_split_error():
    """Two anchors off by ~10x is a basis error, and the file must not be
    written; one anchor off by 30% is only reported."""
    from scripts import build_edgar_fundamentals as bef

    def frame(scale_by_ticker):
        rows = []
        for ticker, week, expected in bef.ANCHORS:
            # Every ratio filled, so only the anchors are under test — a
            # thin frame trips the coverage check first, as it should.
            rows.append({c: 1.0 for c in bef.SCHEMA}
                        | {"asof": week, "ticker": ticker,
                           "market_cap": expected * 1e9 * scale_by_ticker.get(ticker, 1.0),
                           "last_earnings_date": week,
                           "earnings_surprise_pct": np.nan})
        return pd.DataFrame(rows)

    cfg = _cfg()
    assert bef.quality_report(frame({}), cfg) == []
    assert bef.quality_report(frame({"CMG": 1.3}), cfg) == []
    fatal = bef.quality_report(frame({"NVDA": 0.1, "CMG": 0.02}), cfg)
    assert any("split" in f for f in fatal), fatal


def test_replay_on_reconstructed_fundamentals_uses_them_without_lookahead():
    """End to end: a 2016 replay on an SEC-style fundamentals file.

    2016 predates every live snapshot, so the look-ahead guards must accept
    it only because the file covers the period. The fundamental blocks must
    then actually score, and the earnings block must be gone entirely — not
    merely zero-weighted, or its absent metric would count against every name
    in the incomplete-fundamentals filter.
    """
    import sys as _sys
    _sys.path.insert(0, str(ROOT / "scripts"))
    import backtest as bt

    cfg = _cfg()
    uni = pd.read_csv(cfg.path("universe_csv"))
    tickers = sorted(set(uni["ticker"].astype(str).str.upper()))[:40]
    prices = _synthetic_price_history(tickers + ["SPY"])
    rng = np.random.default_rng(21)
    weeks = pd.date_range("2015-12-20", "2016-05-01", freq="W-SUN")
    rows = []
    for t in tickers:
        base = {"pe_ratio": rng.uniform(8, 40), "pb_ratio": rng.uniform(1, 8),
                "ps_ratio": rng.uniform(1, 10), "ev_ebitda": rng.uniform(5, 25),
                "fcf_yield": rng.uniform(0.0, 0.08), "roe": rng.uniform(0.05, 0.4),
                "gross_margin": rng.uniform(0.2, 0.7), "net_margin": rng.uniform(0.03, 0.3),
                "net_debt_ebitda": rng.uniform(-1, 3), "revenue_growth": rng.normal(0.06, 0.1),
                "earnings_growth": rng.normal(0.08, 0.2), "market_cap": rng.uniform(5e9, 3e11)}
        for w in weeks:
            rows.append({"asof": w.strftime("%Y-%m-%d"), "ticker": t, **base,
                         "last_earnings_date": "2015-11-01",
                         "earnings_surprise_pct": np.nan})

    with tempfile.TemporaryDirectory() as td:
        fund = Path(td) / "fund.csv.gz"
        pd.DataFrame(rows).to_csv(fund, index=False, compression="gzip")
        out = Path(td) / "out"
        summary = bt.run_backtest(
            ROOT / "config.yml", prices, date(2016, 1, 4), date(2016, 3, 31),
            out, warmup_sessions=320, fundamentals_file=fund,
        )
        panel = pd.read_csv(out / "factor_panel.csv.gz")

    conf = summary["configuration"]
    assert conf["fundamentals_source"] == "sec-edgar"
    assert "earnings" not in conf["factor_weights"]
    assert {"value", "quality", "growth"} <= set(conf["factor_weights"])
    assert (abs(sum(conf["factor_weights"].values()) - 1.0)
            <= _weights_sum_tol(conf["factor_weights"]))
    assert any("SEC XBRL" in lim for lim in summary["limitations"])
    # The fundamental blocks scored on dates no live snapshot covers.
    assert panel["block_value"].notna().mean() > 0.5
    assert panel["block_quality"].notna().mean() > 0.5
    # And nobody was dropped for the structurally absent surprise metric.
    reasons = panel["exclude_reason"].fillna("")
    assert not reasons.str.contains("fundamentals incomplete").any()

    with pytest_raises(ValueError):
        bt.run_backtest(ROOT / "config.yml", prices, date(2016, 1, 4),
                        date(2016, 1, 29), Path(td) / "x", warmup_sessions=320,
                        no_fundamentals=True, fundamentals_file=fund)


def test_edgar_builder_runs_end_to_end_with_sec_and_prices_stubbed():
    """The script's glue — CIK mapping, fact download, weekly join, report,
    output — run whole, so a wiring mistake fails here rather than after a
    runner has spent half an hour downloading."""
    import os
    from scripts import build_edgar_fundamentals as bef

    cfg = _cfg()
    tickers = sorted(pd.read_csv(cfg.path("universe_csv"))["ticker"].astype(str))[:3]
    quarters = efx.fiscal_quarters(date(2018, 12, 31), 5)
    keys = [(fy, q) for fy, q, *_ in quarters]
    payload = efx.build_payload(
        quarters,
        {"revenue": {k: 1000.0 + 20 * i for i, k in enumerate(keys)},
         "net_income": {k: 120.0 + 3 * i for i, k in enumerate(keys)},
         "ocf": {k: 150.0 + 2 * i for i, k in enumerate(keys)},
         "shares_diluted": {k: 1e6 for k in keys}},
        instants={"equity": {k: 4000.0 for k in keys}},
    )

    class StubClient:
        def __init__(self, *_a, **_k):
            pass

        def get_json(self, url):
            if url == bef.TICKERS_URL:
                return {str(i): {"cik_str": 1000 + i, "ticker": t}
                        for i, t in enumerate(tickers)}
            return payload

    def stub_prices(names, start, end, **_k):
        idx = pd.bdate_range(start, end)
        return ({t: pd.Series(50.0, index=idx) for t in names},
                {t: pd.Series(dtype=float) for t in names})

    saved = (bef.SecClient, bef.download_close_and_splits, os.environ.get("SEC_USER_AGENT"))
    bef.SecClient, bef.download_close_and_splits = StubClient, stub_prices
    os.environ["SEC_USER_AGENT"] = "Test Runner test@example.com"
    try:
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "f.csv.gz"
            code = bef.main(["--start", "2020-01-02", "--end", "2022-06-30",
                             "--limit", "3", "--output", str(target)])
            assert code == 0
            out = pd.read_csv(target)
    finally:
        bef.SecClient, bef.download_close_and_splits = saved[0], saved[1]
        if saved[2] is None:
            os.environ.pop("SEC_USER_AGENT", None)
        else:
            os.environ["SEC_USER_AGENT"] = saved[2]

    assert list(out.columns) == bef.SCHEMA
    assert set(out["ticker"]) == set(tickers)
    assert pd.to_datetime(out["asof"]).dt.dayofweek.eq(6).all()
    # $50 x 1m shares = $50m; TTM NI around 500 -> P/E around 1e5. Mostly
    # the point is that the chain produced finite, consistent numbers.
    assert np.allclose(out["market_cap"].dropna(), 50e6)
    assert out["pe_ratio"].notna().mean() > 0.9


def test_edgar_builder_refuses_to_run_without_a_declared_identity():
    import os
    from scripts import build_edgar_fundamentals as bef
    saved = os.environ.pop("SEC_USER_AGENT", None)
    try:
        assert bef.main(["--start", "2020-01-02", "--limit", "1"]) == 2
    finally:
        if saved is not None:
            os.environ["SEC_USER_AGENT"] = saved


def test_smallcap_config_runs_the_whole_engine_end_to_end():
    """config_smallcap.yml through a full replay: its own universe file, SEC-
    style fundamentals with an F-score, IWM as benchmark, the size band, and
    the reduced block set. Catches a hard-coded path or block name anywhere
    in the engine before the first live run does."""
    import shutil
    import sys as _sys
    import yaml
    _sys.path.insert(0, str(ROOT / "scripts"))
    import backtest as bt

    rng = np.random.default_rng(42)
    tickers = [f"SC{i:02d}" for i in range(45)]
    sectors = ["Industrials", "Information Technology", "Health Care",
               "Financials", "Consumer Discretionary"]
    prices = _synthetic_price_history(tickers + ["IWM"])
    weeks = pd.date_range("2015-12-20", "2016-06-30", freq="W-SUN")
    # Three below the band, three above, the rest inside — set explicitly,
    # since a random draw rarely lands under $300M on this range.
    caps = {t: float(c) for t, c in zip(tickers, rng.uniform(4e8, 9e9, len(tickers)))}
    for t in tickers[:3]:
        caps[t] = 1.5e8
    for t in tickers[3:6]:
        caps[t] = 3e10
    rows = []
    for t in tickers:
        base = {"pe_ratio": rng.uniform(6, 40), "pb_ratio": rng.uniform(0.6, 6),
                "ps_ratio": rng.uniform(0.3, 8), "ev_ebitda": rng.uniform(4, 25),
                "fcf_yield": rng.uniform(-0.02, 0.12), "roe": rng.uniform(-0.05, 0.35),
                "gross_margin": rng.uniform(0.15, 0.7), "net_margin": rng.uniform(-0.05, 0.25),
                "net_debt_ebitda": rng.uniform(-1, 3), "revenue_growth": rng.normal(0.08, 0.15),
                "earnings_growth": rng.normal(0.1, 0.3), "market_cap": caps[t],
                "f_score": float(rng.integers(0, 10))}
        for w in weeks:
            rows.append({"asof": w.strftime("%Y-%m-%d"), "ticker": t, **base,
                         "last_earnings_date": "2015-11-01",
                         "earnings_surprise_pct": np.nan})

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        shutil.copy(ROOT / "config_smallcap.yml", root / "config_smallcap.yml")
        cfg = yaml.safe_load(open(root / "config_smallcap.yml"))
        uni = root / cfg["paths"]["universe_csv"]
        uni.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"ticker": tickers, "name": tickers,
                      "sector": [sectors[i % 5] for i in range(len(tickers))],
                      "industry": "", "date_added": ""}).to_csv(uni, index=False)
        fund = root / cfg["paths"]["fundamentals_csv"]
        pd.DataFrame(rows).to_csv(fund, index=False)

        out = root / "out"
        summary = bt.run_backtest(
            root / "config_smallcap.yml", prices, date(2016, 1, 4),
            date(2016, 4, 29), out, warmup_sessions=320,
        )
        panel = pd.read_csv(out / "factor_panel.csv.gz")

    conf = summary["configuration"]
    assert set(conf["factor_weights"]) == {"value", "quality", "momentum", "growth", "macro"}
    assert summary["benchmark"]["total_return"] is not None
    # The size band held every session: nothing outside $300M-$10B is eligible.
    eligible = panel[panel["eligible"].astype(str).str.lower() == "true"]
    assert not eligible.empty
    ok_caps = {t for t, c in caps.items() if 3e8 <= c <= 1e10}
    assert set(eligible["ticker"]) <= ok_caps
    reasons = panel["exclude_reason"].fillna("")
    assert reasons.str.contains("market cap too large").any()
    assert reasons.str.contains("market cap too small").any()
    # The new signals reached the scorer.
    assert panel["z_f_score"].notna().any()
    assert panel["z_mom_12m_1m_va"].notna().any()
    assert panel["block_quality"].notna().any()


def test_smallcap_universe_survives_a_nasdaq_outage_and_an_na_ticker():
    """2026-12-20: Nasdaq timed out, the SEC fallback listed every company,
    and the ticker NA (read by pandas as missing) broke the next step."""
    import os
    from scripts import build_smallcap_universe as bsu

    assert bsu.clean_symbol("NA") is None
    assert bsu.clean_symbol("NAT") == "NAT"

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        import shutil, yaml
        shutil.copy(ROOT / "config_smallcap.yml", root / "c.yml")
        cfg = yaml.safe_load(open(root / "c.yml"))
        # Paths resolve against the repo root unless absolute: point the
        # copy's files into the temp dir so the real state is untouched.
        target = root / "universe.csv"
        cfg["paths"]["universe_csv"] = str(target)
        cfg["paths"]["state_dir"] = str(root)
        yaml.safe_dump(cfg, open(root / "c.yml", "w"), sort_keys=False)
        target.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"ticker": ["AAA"], "name": ["A"], "sector": ["Industrials"],
                      "industry": [""], "date_added": [""]}).to_csv(target, index=False)
        meta = target.with_name("universe_source.txt")

        def boom(_session):
            raise TimeoutError("read timed out")
        calls = []

        def sec(*_a, **_k):
            calls.append(1)
            return pd.DataFrame({"ticker": [f"T{i}" for i in range(1200)],
                                 "name": "x", "sector": "Industrials",
                                 "industry": "", "market_cap": np.nan})
        saved = (bsu.from_nasdaq, bsu.from_sec, os.environ.get("SEC_USER_AGENT"))
        bsu.from_nasdaq, bsu.from_sec = boom, sec
        os.environ["SEC_USER_AGENT"] = "T t@example.com"
        try:
            today = pd.Timestamp.utcnow()
            meta.write_text(f"nasdaq {today - pd.Timedelta(days=7):%Y-%m-%d}\n")
            assert bsu.main(["--config", str(root / "c.yml")]) == 0
            assert len(pd.read_csv(target)) == 1 and not calls, "recent list must be kept"

            meta.write_text(f"nasdaq {today - pd.Timedelta(days=60):%Y-%m-%d}\n")
            assert bsu.main(["--config", str(root / "c.yml")]) == 0
            assert len(pd.read_csv(target)) == 1200, "a stale list gives way to SEC"
            assert meta.read_text().startswith("sec ")
        finally:
            bsu.from_nasdaq, bsu.from_sec = saved[0], saved[1]
            if saved[2] is None:
                os.environ.pop("SEC_USER_AGENT", None)
            else:
                os.environ["SEC_USER_AGENT"] = saved[2]


def pytest_raises(exc_type):
    """Tiny stand-in for pytest.raises; the suite also runs without pytest."""
    class _Ctx:
        def __enter__(self):
            return self

        def __exit__(self, et, ev, tb):
            if et is None:
                raise AssertionError(f"{exc_type.__name__} not raised")
            return issubclass(et, exc_type)
    return _Ctx()


def _fscore_company(improving: bool):
    """Three years of filings that get steadily better — or worse."""
    quarters = efx.fiscal_quarters(date(2019, 12, 31), 3)
    keys = [(fy, q) for fy, q, *_ in quarters]
    sgn = 1 if improving else -1
    rev = {k: 1000.0 + sgn * 40 * i for i, k in enumerate(keys)}
    gp = {k: rev[k] * (0.40 + sgn * 0.01 * i) for i, k in enumerate(keys)}
    ni = {k: 60.0 + sgn * 15 * i for i, k in enumerate(keys)}
    ocf = {k: ni[k] + (20.0 if improving else -30.0) for k in keys}
    shares = {k: 1e6 * (1 - sgn * 0.02 * i) for i, k in enumerate(keys)}
    payload = efx.build_payload(
        quarters,
        {"revenue": rev, "gross_profit": gp, "net_income": ni, "ocf": ocf,
         "shares_diluted": shares},
        tags={"gross_profit": "GrossProfit"},
        instants={
            "assets": {k: 10_000.0 for k in keys},
            "assets_current": {k: 3_000.0 + sgn * 50 * i for i, k in enumerate(keys)},
            "liabilities_current": {k: 2_000.0 for k in keys},
            "debt_total": {k: 3_000.0 - sgn * 60 * i for i, k in enumerate(keys)},
            "equity": {k: 5_000.0 for k in keys},
        },
    )
    facts = edgar_mod.parse_companyfacts(payload)
    _fy, _q, _fs, _qs, qe = quarters[-1]
    return edgar_mod.state_at(facts, pd.Timestamp(qe + timedelta(days=61)))


def test_fscore_separates_an_improving_company_from_a_deteriorating_one():
    good = _fscore_company(improving=True)["f_score"]
    bad = _fscore_company(improving=False)["f_score"]
    assert good == 9.0, f"every test should pass for a uniformly improving filer: {good}"
    assert bad <= 2.0, f"a uniformly deteriorating filer should fail nearly all: {bad}"


def test_fscore_needs_enough_tests_to_be_meaningful():
    """Without a balance sheet only four tests are computable — no score."""
    quarters = efx.fiscal_quarters(date(2019, 12, 31), 3)
    keys = [(fy, q) for fy, q, *_ in quarters]
    payload = efx.build_payload(
        quarters, {"revenue": {k: 1000.0 for k in keys},
                   "net_income": {k: 50.0 for k in keys},
                   "ocf": {k: 70.0 for k in keys},
                   "shares_diluted": {k: 1e6 for k in keys}})
    facts = edgar_mod.parse_companyfacts(payload)
    _fy, _q, _fs, _qs, qe = quarters[-1]
    state = edgar_mod.state_at(facts, pd.Timestamp(qe + timedelta(days=61)))
    assert np.isnan(state["f_score"])


def test_edgar_filing_states_become_available_the_day_after_each_filing():
    _, _, payload = _edgar_company(years=3)
    facts = edgar_mod.parse_companyfacts(payload)
    states = edgar_mod.filing_states(facts)
    assert not states.empty
    assert (states["available_from"] > states["filed"]).all()
    assert states["available_from"].is_monotonic_increasing


if __name__ == "__main__":
    print("Running screener test suite\n" + "-" * 60)
    sys.exit(_run_all())
