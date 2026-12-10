"""QuantLib Heston calibration engine for the SPX calibration CSV.

Expected input: spx_options_calibration.csv produced by the user's extraction
and cleaning pipeline. The engine calibrates European calls to market implied
volatilities and can fix kappa and theta.

Install:
    pip install QuantLib pandas numpy
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd
import QuantLib as ql
from scipy.optimize import least_squares


@dataclass(frozen=True)
class HestonParameters:
    v0: float
    kappa: float
    theta: float
    sigma: float
    rho: float


@dataclass
class HestonCalibrationResult:
    parameters: HestonParameters
    iv_rmse: float
    iv_mae: float
    price_rmse: float
    objective_sse: float
    end_criteria_code: int
    runtime_seconds: float
    number_of_options: int
    diagnostics: pd.DataFrame

    def parameter_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "parameter": ["v0", "kappa", "theta", "sigma", "rho"],
                "estimate": [
                    self.parameters.v0,
                    self.parameters.kappa,
                    self.parameters.theta,
                    self.parameters.sigma,
                    self.parameters.rho,
                ],
            }
        )


@dataclass
class VarianceTermStructureResult:
    preliminary_v0: float
    kappa: float
    theta: float
    rmse: float
    sse: float
    success: bool
    message: str
    atm_data: pd.DataFrame


@dataclass
class TwoStageHestonCalibrationResult:
    stage_one: VarianceTermStructureResult
    stage_two: HestonCalibrationResult


def expected_average_variance(
    maturity: np.ndarray,
    v0: float,
    kappa: float,
    theta: float,
) -> np.ndarray:
    """Expected average Heston variance over each maturity."""
    maturity = np.asarray(maturity, dtype=float)
    if np.any(maturity <= 0.0):
        raise ValueError("All maturities must be strictly positive.")
    if kappa <= 0.0:
        raise ValueError("kappa must be strictly positive.")
    loading = -np.expm1(-kappa * maturity) / (kappa * maturity)
    return theta + (v0 - theta) * loading


def estimate_kappa_theta_from_atm(
    data: pd.DataFrame,
    *,
    minimum_maturities: int = 5,
    initial_kappa: float = 1.5,
    maximum_kappa: float = 10.0,
    maximum_variance: float = 1.0,
) -> VarianceTermStructureResult:
    """Estimate preliminary v0, kappa and theta from forward-ATM IVs."""
    required_columns = {
        "expiry", "time_to_maturity_years",
        "impliedVolatility", "option_type",
    }
    missing = required_columns.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if "log_forward_moneyness" not in data.columns and "forward_moneyness" not in data.columns:
        raise ValueError(
            "The data must contain either 'log_forward_moneyness' "
            "or 'forward_moneyness'."
        )

    frame = data.copy()
    frame["expiry"] = pd.to_datetime(frame["expiry"], errors="coerce")
    moneyness_column = (
        "log_forward_moneyness"
        if "log_forward_moneyness" in frame.columns
        else "forward_moneyness"
    )
    numeric_columns = [
        "time_to_maturity_years", "impliedVolatility", moneyness_column
    ]
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    frame = frame[frame["option_type"].astype(str).str.lower().eq("call")].copy()
    frame = frame.dropna(subset=["expiry", *numeric_columns]).copy()
    frame = frame[
        (frame["time_to_maturity_years"] > 0.0)
        & (frame["impliedVolatility"] > 0.0)
    ].copy()
    frame = frame[np.isfinite(frame[numeric_columns]).all(axis=1)].copy()

    if moneyness_column == "log_forward_moneyness":
        frame["atm_distance"] = frame[moneyness_column].abs()
    else:
        frame = frame[frame[moneyness_column] > 0.0].copy()
        frame["atm_distance"] = np.abs(np.log(frame[moneyness_column]))

    atm = (
        frame.sort_values(["expiry", "atm_distance"])
        .groupby("expiry", as_index=False)
        .first()
        .sort_values("time_to_maturity_years")
        .reset_index(drop=True)
    )
    if len(atm) < minimum_maturities:
        raise ValueError(
            f"At least {minimum_maturities} distinct maturities are required; "
            f"only {len(atm)} were available."
        )

    maturities = atm["time_to_maturity_years"].to_numpy(dtype=float)
    market_variances = atm["impliedVolatility"].to_numpy(dtype=float) ** 2
    x0 = np.array([
        np.clip(market_variances[0], 1.0e-4, maximum_variance),
        initial_kappa,
        np.clip(market_variances[-1], 1.0e-4, maximum_variance),
    ])
    lower = np.array([1.0e-6, 0.01, 1.0e-6])
    upper = np.array([maximum_variance, maximum_kappa, maximum_variance])

    def residuals(parameters: np.ndarray) -> np.ndarray:
        v0, kappa, theta = parameters
        return expected_average_variance(maturities, v0, kappa, theta) - market_variances

    optimisation = least_squares(
        residuals, x0=x0, bounds=(lower, upper), method="trf",
        xtol=1.0e-12, ftol=1.0e-12, gtol=1.0e-12, max_nfev=10_000,
    )
    preliminary_v0, kappa_hat, theta_hat = optimisation.x
    fitted = expected_average_variance(maturities, preliminary_v0, kappa_hat, theta_hat)
    residual_values = fitted - market_variances

    atm["market_atm_variance"] = market_variances
    atm["fitted_average_variance"] = fitted
    atm["variance_residual"] = residual_values
    atm["market_atm_volatility"] = np.sqrt(market_variances)
    atm["fitted_atm_volatility"] = np.sqrt(np.maximum(fitted, 0.0))

    return VarianceTermStructureResult(
        preliminary_v0=float(preliminary_v0),
        kappa=float(kappa_hat),
        theta=float(theta_hat),
        rmse=float(np.sqrt(np.mean(residual_values**2))),
        sse=float(np.sum(residual_values**2)),
        success=bool(optimisation.success),
        message=str(optimisation.message),
        atm_data=atm,
    )


def _ql_date(value: object) -> ql.Date:
    ts = pd.Timestamp(value)
    return ql.Date(int(ts.day), int(ts.month), int(ts.year))


def _single_numeric_value(data: pd.DataFrame, column: str) -> float:
    values = pd.to_numeric(data[column], errors="coerce").dropna().unique()
    if len(values) != 1:
        raise ValueError(
            f"Column '{column}' must contain one value for a single snapshot; "
            f"found {len(values)} distinct values."
        )
    return float(values[0])


def validate_calibration_data(data: pd.DataFrame) -> pd.DataFrame:
    """Validate and standardise the cleaned SPX calibration snapshot."""
    required = {
        "snapshot_date",
        "expiry",
        "option_type",
        "spot_price",
        "strike",
        "risk_free_rate",
        "dividend_yield",
        "mid_price",
        "bid",
        "ask",
        "impliedVolatility",
    }
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    out = data.copy()
    out["snapshot_date"] = pd.to_datetime(out["snapshot_date"], errors="coerce")
    out["expiry"] = pd.to_datetime(out["expiry"], errors="coerce")

    numeric = [
        "spot_price",
        "strike",
        "risk_free_rate",
        "dividend_yield",
        "mid_price",
        "bid",
        "ask",
        "impliedVolatility",
    ]
    for column in numeric:
        out[column] = pd.to_numeric(out[column], errors="coerce")

    out = out.dropna(subset=["snapshot_date", "expiry", *numeric]).copy()
    out = out[out["option_type"].str.lower().eq("call")].copy()
    out = out[
        (out["expiry"] > out["snapshot_date"])
        & (out["spot_price"] > 0.0)
        & (out["strike"] > 0.0)
        & (out["mid_price"] > 0.0)
        & (out["ask"] > out["bid"])
        & (out["impliedVolatility"] > 0.0)
    ].copy()

    finite_columns = numeric
    out = out[np.isfinite(out[finite_columns]).all(axis=1)].copy()
    out = out.sort_values(["expiry", "strike"]).reset_index(drop=True)

    if len(out) < 3:
        raise ValueError("At least three valid call options are required.")

    if out["snapshot_date"].nunique() != 1:
        raise ValueError("Calibrate one market snapshot date at a time.")

    return out


def build_flat_market_curves(
    valuation_date: ql.Date,
    risk_free_rate: float,
    dividend_yield: float,
    day_count: ql.DayCounter,
) -> tuple[ql.YieldTermStructureHandle, ql.YieldTermStructureHandle]:
    """Build flat continuously compounded risk-free and dividend curves."""
    risk_free_curve = ql.YieldTermStructureHandle(
        ql.FlatForward(
            valuation_date,
            risk_free_rate,
            day_count,
            ql.Continuous,
            ql.Annual,
        )
    )
    dividend_curve = ql.YieldTermStructureHandle(
        ql.FlatForward(
            valuation_date,
            dividend_yield,
            day_count,
            ql.Continuous,
            ql.Annual,
        )
    )
    return risk_free_curve, dividend_curve


def build_zero_yield_curve(
    valuation_date: ql.Date,
    curve_data: pd.DataFrame,
    date_column: str,
    zero_rate_column: str,
    day_count: Optional[ql.DayCounter] = None,
) -> ql.YieldTermStructureHandle:
    """Build a maturity-dependent continuously compounded zero-rate curve.

    curve_data must provide future dates and continuously compounded annual
    zero rates. The first node at the valuation date is added automatically.
    """
    day_count = day_count or ql.Actual365Fixed()
    frame = curve_data[[date_column, zero_rate_column]].copy()
    frame[date_column] = pd.to_datetime(frame[date_column], errors="coerce")
    frame[zero_rate_column] = pd.to_numeric(frame[zero_rate_column], errors="coerce")
    frame = frame.dropna().drop_duplicates(date_column).sort_values(date_column)

    dates = [valuation_date]
    rates = [float(frame.iloc[0][zero_rate_column])] if not frame.empty else []
    for row in frame.itertuples(index=False, name=None):
        date_value, rate_value = row
        date = _ql_date(date_value)
        if date > valuation_date:
            dates.append(date)
            rates.append(float(rate_value))

    if len(dates) < 2:
        raise ValueError("The zero curve needs at least one future rate node.")

    # The rate at t=0 is set equal to the first observed zero rate.
    if len(rates) == len(dates) - 1:
        rates.insert(0, rates[0])

    curve = ql.ZeroCurve(
        dates,
        rates,
        day_count,
        ql.NullCalendar(),
        ql.Linear(),
        ql.Continuous,
        ql.Annual,
    )
    curve.enableExtrapolation()
    return ql.YieldTermStructureHandle(curve)


def _normalised_inverse_spread_weights(data: pd.DataFrame) -> list[float]:
    """Create inverse bid-ask-spread weights with mean one."""
    absolute_spread = (data["ask"] - data["bid"]).to_numpy(dtype=float)
    safe_spread = np.maximum(absolute_spread, 1.0e-8)
    weights = 1.0 / safe_spread
    weights /= weights.mean()
    return weights.tolist()


def calibrate_heston(
    data: pd.DataFrame,
    *,
    fixed_kappa: Optional[float] = 1.5,
    fixed_theta: Optional[float] = 0.04,
    initial_v0: Optional[float] = None,
    initial_kappa: float = 1.5,
    initial_theta: float = 0.04,
    initial_sigma: float = 0.50,
    initial_rho: float = -0.70,
    risk_free_curve: Optional[ql.YieldTermStructureHandle] = None,
    dividend_curve: Optional[ql.YieldTermStructureHandle] = None,
    use_inverse_spread_weights: bool = False,
    max_iterations: int = 1000,
    function_epsilon: float = 1.0e-8,
    gradient_norm_epsilon: float = 1.0e-8,
    parameter_epsilon: float = 1.0e-8,
    day_count: Optional[ql.DayCounter] = None,
    calendar: Optional[ql.Calendar] = None,
) -> HestonCalibrationResult:
    """Calibrate Heston to one cleaned SPX call-option snapshot.

    Set fixed_kappa or fixed_theta to None to estimate that parameter.
    Market implied volatilities are interpreted as decimal values, e.g. 0.20.
    """
    frame = validate_calibration_data(data)
    day_count = day_count or ql.Actual365Fixed()
    calendar = calendar or ql.NullCalendar()

    valuation_date = _ql_date(frame["snapshot_date"].iloc[0])
    ql.Settings.instance().evaluationDate = valuation_date

    spot = _single_numeric_value(frame, "spot_price")

    if risk_free_curve is None or dividend_curve is None:
        r = _single_numeric_value(frame, "risk_free_rate")
        q = _single_numeric_value(frame, "dividend_yield")
        flat_r, flat_q = build_flat_market_curves(valuation_date, r, q, day_count)
        risk_free_curve = risk_free_curve or flat_r
        dividend_curve = dividend_curve or flat_q

    market_ivs = frame["impliedVolatility"].to_numpy(dtype=float)
    if initial_v0 is None:
        initial_v0 = float(np.median(market_ivs) ** 2)

    kappa0 = float(fixed_kappa if fixed_kappa is not None else initial_kappa)
    theta0 = float(fixed_theta if fixed_theta is not None else initial_theta)

    if initial_v0 <= 0.0 or kappa0 <= 0.0 or theta0 <= 0.0 or initial_sigma <= 0.0:
        raise ValueError("v0, kappa, theta and sigma initial values must be positive.")
    if not -1.0 < initial_rho < 1.0:
        raise ValueError("initial_rho must lie strictly between -1 and 1.")

    spot_handle = ql.QuoteHandle(ql.SimpleQuote(spot))
    process = ql.HestonProcess(
        risk_free_curve,
        dividend_curve,
        spot_handle,
        float(initial_v0),
        kappa0,
        theta0,
        float(initial_sigma),
        float(initial_rho),
    )
    model = ql.HestonModel(process)
    engine = ql.AnalyticHestonEngine(model)

    helpers: list[ql.HestonModelHelper] = []
    retained_rows: list[int] = []

    for index, row in frame.iterrows():
        expiry = _ql_date(row["expiry"])
        maturity_days = int(expiry - valuation_date)
        if maturity_days <= 0:
            continue

        helper = ql.HestonModelHelper(
            ql.Period(maturity_days, ql.Days),
            calendar,
            spot,
            float(row["strike"]),
            ql.QuoteHandle(ql.SimpleQuote(float(row["impliedVolatility"]))),
            risk_free_curve,
            dividend_curve,
            ql.BlackCalibrationHelper.ImpliedVolError,
        )
        helper.setPricingEngine(engine)
        helpers.append(helper)
        retained_rows.append(index)

    if len(helpers) < 3:
        raise ValueError("Too few QuantLib calibration helpers were created.")

    # HestonModel parameter order in QuantLib: theta, kappa, sigma, rho, v0.
    # True means fixed; False means estimated.
    fixed_parameters = [
        fixed_theta is not None,
        fixed_kappa is not None,
        False,
        False,
        False,
    ]

    weights: Sequence[float] = (
        _normalised_inverse_spread_weights(frame.loc[retained_rows])
        if use_inverse_spread_weights
        else []
    )

    optimiser = ql.LevenbergMarquardt(
        function_epsilon,
        gradient_norm_epsilon,
        parameter_epsilon,
    )
    end_criteria = ql.EndCriteria(
        max_iterations,
        max(100, max_iterations // 10),
        function_epsilon,
        gradient_norm_epsilon,
        parameter_epsilon,
    )

    start = perf_counter()
    model.calibrate(
        helpers,
        optimiser,
        end_criteria,
        model.constraint(),
        list(weights),
        fixed_parameters,
    )
    runtime = perf_counter() - start

    diagnostics = frame.loc[retained_rows].copy().reset_index(drop=True)
    model_prices: list[float] = []
    model_ivs: list[float] = []
    helper_errors: list[float] = []

    for helper in helpers:
        model_price = float(helper.modelValue())
        model_prices.append(model_price)
        helper_errors.append(float(helper.calibrationError()))
        try:
            model_iv = float(
                helper.impliedVolatility(
                    model_price,
                    1.0e-8,
                    500,
                    1.0e-6,
                    5.0,
                )
            )
        except RuntimeError:
            model_iv = np.nan
        model_ivs.append(model_iv)

    diagnostics["model_price"] = model_prices
    diagnostics["model_implied_volatility"] = model_ivs
    diagnostics["iv_error"] = (
        diagnostics["model_implied_volatility"]
        - diagnostics["impliedVolatility"]
    )
    diagnostics["absolute_iv_error"] = diagnostics["iv_error"].abs()
    diagnostics["price_error"] = diagnostics["model_price"] - diagnostics["mid_price"]
    diagnostics["helper_calibration_error"] = helper_errors

    finite_iv = np.isfinite(diagnostics["iv_error"].to_numpy(dtype=float))
    iv_errors = diagnostics.loc[finite_iv, "iv_error"].to_numpy(dtype=float)
    price_errors = diagnostics["price_error"].to_numpy(dtype=float)

    objective_errors = np.asarray(helper_errors, dtype=float)
    if len(weights):
        objective_sse = float(np.sum(np.asarray(weights) * objective_errors**2))
    else:
        objective_sse = float(np.sum(objective_errors**2))

    parameters = HestonParameters(
        v0=float(model.v0()),
        kappa=float(model.kappa()),
        theta=float(model.theta()),
        sigma=float(model.sigma()),
        rho=float(model.rho()),
    )

    return HestonCalibrationResult(
        parameters=parameters,
        iv_rmse=float(np.sqrt(np.mean(iv_errors**2))),
        iv_mae=float(np.mean(np.abs(iv_errors))),
        price_rmse=float(np.sqrt(np.mean(price_errors**2))),
        objective_sse=objective_sse,
        end_criteria_code=int(model.endCriteria()),
        runtime_seconds=float(runtime),
        number_of_options=len(helpers),
        diagnostics=diagnostics,
    )


def calibrate_csv(
    input_csv: str | Path = "spx_options_calibration.csv",
    parameter_output_csv: str | Path = "heston_parameters.csv",
    diagnostics_output_csv: str | Path = "heston_calibration_diagnostics.csv",
    **calibration_kwargs,
) -> HestonCalibrationResult:
    """Load the cleaned CSV, calibrate, and save parameters and diagnostics."""
    data = pd.read_csv(input_csv)
    result = calibrate_heston(data, **calibration_kwargs)
    result.parameter_frame().to_csv(parameter_output_csv, index=False)
    result.diagnostics.to_csv(diagnostics_output_csv, index=False)
    return result


def calibrate_heston_two_stage(
    data: pd.DataFrame,
    *,
    minimum_maturities: int = 5,
    stage_one_initial_kappa: float = 1.5,
    stage_one_maximum_kappa: float = 10.0,
    stage_one_maximum_variance: float = 1.0,
    initial_sigma: float = 0.50,
    initial_rho: float = -0.70,
    use_inverse_spread_weights: bool = False,
    **stage_two_kwargs,
) -> TwoStageHestonCalibrationResult:
    """Run ATM term-structure estimation, then reduced Heston calibration."""
    stage_one = estimate_kappa_theta_from_atm(
        data,
        minimum_maturities=minimum_maturities,
        initial_kappa=stage_one_initial_kappa,
        maximum_kappa=stage_one_maximum_kappa,
        maximum_variance=stage_one_maximum_variance,
    )
    if not stage_one.success:
        raise RuntimeError(f"Stage-one estimation failed: {stage_one.message}")

    stage_two = calibrate_heston(
        data,
        fixed_kappa=stage_one.kappa,
        fixed_theta=stage_one.theta,
        initial_v0=stage_one.preliminary_v0,
        initial_sigma=initial_sigma,
        initial_rho=initial_rho,
        use_inverse_spread_weights=use_inverse_spread_weights,
        **stage_two_kwargs,
    )
    return TwoStageHestonCalibrationResult(stage_one=stage_one, stage_two=stage_two)


def calibrate_two_stage_csv(
    input_csv: str | Path = "spx_options_calibration.csv",
    parameter_output_csv: str | Path = "heston_parameters.csv",
    diagnostics_output_csv: str | Path = "heston_calibration_diagnostics.csv",
    atm_output_csv: str | Path = "heston_atm_term_structure.csv",
    **kwargs,
) -> TwoStageHestonCalibrationResult:
    """Load one snapshot, run both stages, and save all outputs."""
    data = pd.read_csv(input_csv)
    result = calibrate_heston_two_stage(data, **kwargs)
    result.stage_two.parameter_frame().to_csv(parameter_output_csv, index=False)
    result.stage_two.diagnostics.to_csv(diagnostics_output_csv, index=False)
    result.stage_one.atm_data.to_csv(atm_output_csv, index=False)
    return result


if __name__ == "__main__":
    result = calibrate_two_stage_csv(
        input_csv="spx_options_calibration.csv",
        parameter_output_csv="heston_parameters.csv",
        diagnostics_output_csv="heston_calibration_diagnostics.csv",
        atm_output_csv="heston_atm_term_structure.csv",
        initial_sigma=0.50,
        initial_rho=-0.70,
        use_inverse_spread_weights=False,
    )

    print("\nStage-one ATM term-structure estimates")
    print("--------------------------------------")
    print(f"Preliminary v0: {result.stage_one.preliminary_v0:.8f}")
    print(f"Kappa:          {result.stage_one.kappa:.8f}")
    print(f"Theta:          {result.stage_one.theta:.8f}")
    print(f"Variance RMSE:  {result.stage_one.rmse:.8f}")

    print("\nStage-two reduced Heston calibration")
    print("------------------------------------")
    print(result.stage_two.parameter_frame().to_string(index=False))
    print(f"Options used:       {result.stage_two.number_of_options}")
    print(f"IV RMSE:            {result.stage_two.iv_rmse:.8f}")
    print(f"IV MAE:             {result.stage_two.iv_mae:.8f}")
    print(f"Price RMSE:         {result.stage_two.price_rmse:.8f}")
    print(f"Objective SSE:      {result.stage_two.objective_sse:.8f}")
    print(f"End-criteria code:  {result.stage_two.end_criteria_code}")
    print(f"Runtime (seconds):  {result.stage_two.runtime_seconds:.3f}")
