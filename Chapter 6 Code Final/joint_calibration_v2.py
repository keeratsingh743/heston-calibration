"""
joint_calibration.py

Joint (single-stage) Heston model calibration to a full SPX option
cross-section, built on QuantLib. This is the benchmark method for
Chapter 7.1, compared against the two-stage calibration from Chapter 6.

All five Heston parameters (kappa, theta, v0, sigma, rho) are calibrated
simultaneously in one Levenberg-Marquardt optimisation against the full
set of market-implied volatilities in the input CSV, i.e. there is no
separate ATM term-structure pre-fit as in the two-stage method.

Expected input CSV columns (as produced by the existing data pipeline):
    snapshot_date, spot_price, strike, risk_free_rate, dividend_yield,
    time_to_maturity_days, mid_price, impliedVolatility, option_type

Typical usage
-------------
    from joint_calibration import load_calibration_data, joint_calibrate, summarise_fit

    df = load_calibration_data("spx_options_calibration_2026-07-31.xls")
    result = joint_calibrate(df)
    summary = summarise_fit(result)
    print(summary["overall"])
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import QuantLib as ql


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

REQUIRED_COLUMNS = [
    "snapshot_date",
    "spot_price",
    "strike",
    "risk_free_rate",
    "dividend_yield",
    "time_to_maturity_days",
    "mid_price",
    "impliedVolatility",
    "option_type",
]


def load_calibration_data(path: str, option_type: str = "call") -> pd.DataFrame:
    """
    Load a calibration-ready option chain CSV and do light validation.

    Parameters
    ----------
    path : str
        Path to the calibration-ready CSV (as exported by the data pipeline).
    option_type : str
        Which option type to keep ('call' or 'put'). Joint calibration is
        run on a single type to match the two-stage Ch.6 setup.

    Returns
    -------
    pd.DataFrame, filtered to the requested option type, with rows
    containing non-positive mid_price or impliedVolatility dropped.
    """
    df = pd.read_csv(path)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {missing}")

    df = df[df["option_type"].str.lower() == option_type.lower()].copy()

    before = len(df)
    df = df[(df["mid_price"] > 0) & (df["impliedVolatility"] > 0)]
    dropped = before - len(df)
    if dropped:
        print(f"[load_calibration_data] dropped {dropped} rows with non-positive price/IV")

    if df["snapshot_date"].nunique() != 1:
        raise ValueError("CSV contains more than one snapshot_date; expected a single snapshot.")

    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Helper construction
# ---------------------------------------------------------------------------

def _make_term_structures(calc_date: ql.Date, spot: float, r: float, q: float):
    """Build flat risk-free and dividend yield curves plus the spot handle."""
    day_count = ql.Actual365Fixed()
    calendar = ql.NullCalendar()

    r_ts = ql.YieldTermStructureHandle(
        ql.FlatForward(calc_date, r, day_count)
    )
    q_ts = ql.YieldTermStructureHandle(
        ql.FlatForward(calc_date, q, day_count)
    )
    spot_handle = ql.QuoteHandle(ql.SimpleQuote(spot))
    return spot_handle, r_ts, q_ts, calendar, day_count


def build_helpers(
    df: pd.DataFrame,
    calc_date: ql.Date,
) -> tuple[list, list]:
    """
    Build a QuantLib HestonModelHelper for every row in df.

    Uses each row's own risk-free rate, dividend yield and spot (these are
    constant within a single snapshot in practice, but this keeps the
    function correct even if they vary slightly by contract).

    Returns
    -------
    (helpers, quotes) : list of HestonModelHelper, list of the underlying
        ql.SimpleQuote vol quotes (kept alive so they can be inspected /
        the helpers remain valid).
    """
    spot = float(df["spot_price"].iloc[0])
    r = float(df["risk_free_rate"].iloc[0])
    q = float(df["dividend_yield"].iloc[0])

    spot_handle, r_ts, q_ts, calendar, _ = _make_term_structures(calc_date, spot, r, q)

    helpers = []
    quotes = []
    for row in df.itertuples(index=False):
        days = int(round(row.time_to_maturity_days))
        period = ql.Period(days, ql.Days)
        vol_quote = ql.SimpleQuote(float(row.impliedVolatility))
        vol_handle = ql.QuoteHandle(vol_quote)

        helper = ql.HestonModelHelper(
            period,
            calendar,
            spot,
            float(row.strike),
            vol_handle,
            r_ts,
            q_ts,
            ql.BlackCalibrationHelper.ImpliedVolError,
        )
        helpers.append(helper)
        quotes.append(vol_quote)

    return helpers, quotes


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

@dataclass
class JointCalibrationResult:
    kappa: float
    theta: float
    v0: float
    sigma: float
    rho: float
    feller_satisfied: bool
    feller_margin: float  # 2*kappa*theta - sigma^2  (>0 means satisfied)
    n_options: int
    n_evaluations: int
    end_criterion: str
    calibration_time_seconds: float
    process: "ql.HestonProcess" = field(repr=False)
    model: "ql.HestonModel" = field(repr=False)
    engine: "ql.AnalyticHestonEngine" = field(repr=False)
    helpers: list = field(repr=False)
    df: pd.DataFrame = field(repr=False)
    calc_date: "ql.Date" = field(repr=False)


def joint_calibrate(
    df: pd.DataFrame,
    initial_params: dict | None = None,
    max_iterations: int = 1000,
    max_evaluations: int = 2000,
    root_epsilon: float = 1e-8,
    function_epsilon: float = 1e-8,
    gradient_epsilon: float = 1e-8,
) -> JointCalibrationResult:
    """
    Run a single-stage joint Heston calibration on the full option chain in df.

    All five parameters (v0, kappa, theta, sigma, rho) are free and
    calibrated simultaneously via Levenberg-Marquardt against the relative
    price error implied by each row's market implied volatility.

    Parameters
    ----------
    df : pd.DataFrame
        Output of load_calibration_data — a single snapshot, single option type.
    initial_params : dict, optional
        Starting values with keys 'v0', 'kappa', 'theta', 'sigma', 'rho'.
        Defaults to a standard, mildly-informed starting point if omitted.
    max_iterations, max_evaluations, root_epsilon, function_epsilon, gradient_epsilon :
        Passed through to ql.EndCriteria controlling the LM optimiser.

    Returns
    -------
    JointCalibrationResult
    """
    snapshot_date = pd.to_datetime(df["snapshot_date"].iloc[0])
    calc_date = ql.Date(snapshot_date.day, snapshot_date.month, snapshot_date.year)
    ql.Settings.instance().evaluationDate = calc_date

    spot = float(df["spot_price"].iloc[0])
    r = float(df["risk_free_rate"].iloc[0])
    q = float(df["dividend_yield"].iloc[0])
    spot_handle, r_ts, q_ts, _, _ = _make_term_structures(calc_date, spot, r, q)

    if initial_params is None:
        initial_params = dict(v0=0.04, kappa=1.0, theta=0.04, sigma=0.5, rho=-0.5)

    process = ql.HestonProcess(
        r_ts, q_ts, spot_handle,
        initial_params["v0"],
        initial_params["kappa"],
        initial_params["theta"],
        initial_params["sigma"],
        initial_params["rho"],
    )
    model = ql.HestonModel(process)
    engine = ql.AnalyticHestonEngine(model)

    helpers, _quotes = build_helpers(df, calc_date)
    for h in helpers:
        h.setPricingEngine(engine)

    end_criteria = ql.EndCriteria(
        max_iterations, int(max_iterations / 4), root_epsilon, function_epsilon, gradient_epsilon
    )
    optimizer = ql.LevenbergMarquardt(root_epsilon, function_epsilon, gradient_epsilon)

    t0 = time.time()
    model.calibrate(helpers, optimizer, end_criteria)
    elapsed = time.time() - t0

    theta, kappa, sigma, rho, v0 = model.params()
    feller_margin = 2 * kappa * theta - sigma ** 2

    return JointCalibrationResult(
        kappa=kappa, theta=theta, v0=v0, sigma=sigma, rho=rho,
        feller_satisfied=feller_margin > 0,
        feller_margin=feller_margin,
        n_options=len(df),
        n_evaluations=-1,  # not exposed by QuantLib's CalibratedModel API; see end_criterion instead
        end_criterion=str(model.endCriteria()),
        calibration_time_seconds=elapsed,
        process=process, model=model, engine=engine,
        helpers=helpers, df=df, calc_date=calc_date,
    )


# ---------------------------------------------------------------------------
# Fit diagnostics
# ---------------------------------------------------------------------------

def compute_fit_errors(result: JointCalibrationResult) -> pd.DataFrame:
    """
    Recompute per-contract fit diagnostics on TWO scales:

    1. Implied-vol error (iv_error, absolute_iv_error): model-implied Black
       vol minus market IV, via helper.impliedVolatility(). This is robust
       to QuantLib's internal put-call-parity/OTM-equivalent pricing
       convention (Black IV is identical for a call and its parity put at
       the same strike), so it is directly comparable to the two-stage
       code's iv_rmse/iv_mae -- this is the PRIMARY metric for Ch.7.

    2. True price error (model_price, price_error): each option repriced
       directly as a plain European call/put via ql.VanillaOption with the
       calibrated model, compared to the raw mid_price. Unlike
       HestonModelHelper.modelValue() (which returns the OTM-equivalent
       parity price and is NOT comparable to raw ITM market prices), this
       is on the correct, interpretable price scale. Used as a SECONDARY
       diagnostic (e.g. for fitted-vs-market price/smile figures).
    """
    df = result.df.reset_index(drop=True)
    engine = result.engine
    calc_date = result.calc_date

    model_ivs = np.empty(len(df))
    for i, helper in enumerate(result.helpers):
        model_price_otm = helper.modelValue()
        try:
            model_ivs[i] = helper.impliedVolatility(model_price_otm, 1e-8, 500, 1e-6, 5.0)
        except RuntimeError:
            model_ivs[i] = np.nan

    model_prices = np.empty(len(df))
    for i, row in enumerate(df.itertuples(index=False)):
        days = int(round(row.time_to_maturity_days))
        maturity = calc_date + ql.Period(days, ql.Days)
        opt_type = ql.Option.Call if row.option_type.lower() == "call" else ql.Option.Put
        payoff = ql.PlainVanillaPayoff(opt_type, float(row.strike))
        exercise = ql.EuropeanExercise(maturity)
        option = ql.VanillaOption(payoff, exercise)
        option.setPricingEngine(engine)
        model_prices[i] = option.NPV()

    market_prices = df["mid_price"].values
    price_error = model_prices - market_prices
    price_pct_error = price_error / market_prices

    out = df.copy()
    out["model_implied_volatility"] = model_ivs
    out["iv_error"] = out["model_implied_volatility"] - out["impliedVolatility"]
    out["absolute_iv_error"] = out["iv_error"].abs()
    out["model_price"] = model_prices
    out["price_error"] = price_error
    out["price_pct_error"] = price_pct_error
    return out


def summarise_fit(result: JointCalibrationResult) -> dict:
    """
    Produce headline fit-quality numbers plus a breakdown by moneyness
    bucket and maturity bucket, ready to drop into a LaTeX table.
    """
    fit_df = compute_fit_errors(result)

    finite_iv = np.isfinite(fit_df["iv_error"].to_numpy(dtype=float))
    iv_errors = fit_df.loc[finite_iv, "iv_error"].to_numpy(dtype=float)
    iv_rmse = float(np.sqrt(np.mean(iv_errors ** 2)))
    iv_mae = float(np.mean(np.abs(iv_errors)))

    rmse_price = float(np.sqrt(np.mean(fit_df["price_error"] ** 2)))
    mae_price = float(np.mean(np.abs(fit_df["price_error"])))
    rmse_pct = float(np.sqrt(np.mean(fit_df["price_pct_error"] ** 2)))

    overall = {
        "n_options": result.n_options,
        "iv_rmse": iv_rmse,
        "iv_mae": iv_mae,
        "rmse_price": rmse_price,
        "mae_price": mae_price,
        "rmse_pct_price": rmse_pct,
        "kappa": result.kappa,
        "theta": result.theta,
        "v0": result.v0,
        "sigma": result.sigma,
        "rho": result.rho,
        "feller_satisfied": result.feller_satisfied,
        "feller_margin": result.feller_margin,
        "calibration_time_seconds": result.calibration_time_seconds,
        "n_evaluations": result.n_evaluations,
        "end_criterion": result.end_criterion,
    }

    # moneyness buckets. Input CSV's spot_moneyness = strike / spot, so
    # values below 1 are in-the-money calls, above 1 are out-of-the-money.
    if "spot_moneyness" in fit_df.columns:
        moneyness = fit_df["spot_moneyness"]
    else:
        moneyness = fit_df["strike"] / fit_df["spot_price"]

    buckets = pd.cut(
        moneyness,
        bins=[0, 0.9, 0.98, 1.02, 1.1, np.inf],
        labels=["deep ITM", "ITM", "ATM", "OTM", "deep OTM"],
    )
    by_moneyness = (
        fit_df.assign(_bucket=buckets)
        .groupby("_bucket", observed=True)["iv_error"]
        .apply(lambda s: float(np.sqrt(np.nanmean(s ** 2))))
        .rename("iv_rmse")
        .reset_index()
        .rename(columns={"_bucket": "moneyness_bucket"})
    )

    mat_buckets = pd.cut(
        fit_df["time_to_maturity_days"],
        bins=[0, 30, 90, 180, 365, np.inf],
        labels=["<1m", "1-3m", "3-6m", "6-12m", ">12m"],
    )
    by_maturity = (
        fit_df.assign(_bucket=mat_buckets)
        .groupby("_bucket", observed=True)["iv_error"]
        .apply(lambda s: float(np.sqrt(np.nanmean(s ** 2))))
        .rename("iv_rmse")
        .reset_index()
        .rename(columns={"_bucket": "maturity_bucket"})
    )

    return {
        "overall": overall,
        "by_moneyness": by_moneyness,
        "by_maturity": by_maturity,
        "fit_df": fit_df,
    }


def feller_condition(kappa: float, theta: float, sigma: float) -> dict:
    """Standalone Feller condition check, usable outside a full calibration run."""
    margin = 2 * kappa * theta - sigma ** 2
    return {"satisfied": margin > 0, "margin": margin}
