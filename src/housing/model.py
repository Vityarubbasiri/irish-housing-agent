"""Price models and error measures (see "Modelling decisions" in CLAUDE.md).

The "last year's median" baseline, the error measures used to score any model,
and a Ridge model on log price.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from housing.features import add_model_features, recent_window

TARGET = "price_incl_vat"
MIN_BASELINE_SALES = 30

# Fallback steps, tried in this order. The national median is the final step.
BASELINE_LEVELS: list[tuple[str, list[str]]] = [
    ("area_label + property_type", ["area_label", "property_type"]),
    ("area_label", ["area_label"]),
    ("county + property_type", ["county", "property_type"]),
    ("county", ["county"]),
]
NATIONAL_LEVEL = "national"


@dataclass
class MedianBaseline:
    """Median prices from one year, for each fallback step."""

    year: int  # the year the medians come from (the final training year)
    medians: dict[str, pd.DataFrame]  # step name -> key columns + "median" (groups with enough sales)
    national_median: float


def fit_median_baseline(train: pd.DataFrame, min_sales: int = MIN_BASELINE_SALES) -> MedianBaseline:
    """Learn median prices from the final year of the training sales.

    For each fallback step, only groups with at least min_sales sales are kept.
    Sales with a missing key (e.g. no area_label) are not counted in that step.
    """
    if train.empty:
        raise ValueError("No training sales to fit the baseline on.")

    years = train["sale_date"].dt.year
    last_year = int(years.max())
    recent = train.loc[years == last_year]

    medians = {}
    for name, keys in BASELINE_LEVELS:
        grouped = recent.groupby(keys, dropna=True)[TARGET].agg(median="median", sales="size")
        kept = grouped.loc[grouped["sales"] >= min_sales, ["median"]]
        medians[name] = kept.reset_index()

    return MedianBaseline(
        year=last_year,
        medians=medians,
        national_median=float(recent[TARGET].median()),
    )


def predict_median_baseline(baseline: MedianBaseline, rows: pd.DataFrame) -> pd.DataFrame:
    """Predict each sale's price with the first fallback step that has a median for it.

    Returns a DataFrame with the same index as rows and two columns:
    predicted_price, and baseline_level (which step was used).
    """
    predicted = pd.Series(float("nan"), index=rows.index, dtype="float64")
    level = pd.Series(NATIONAL_LEVEL, index=rows.index, dtype="str")

    for name, keys in BASELINE_LEVELS:
        # A left merge keeps the rows' order; each key appears at most once in the lookup table
        found = rows[keys].merge(baseline.medians[name], on=keys, how="left")["median"]
        found.index = rows.index
        use = predicted.isna() & found.notna()
        predicted[use] = found[use]
        level[use] = name

    predicted = predicted.fillna(baseline.national_median)
    return pd.DataFrame({"predicted_price": predicted, "baseline_level": level})


# --- Error measures -------------------------------------------------------
# All results are in percent: 7.5 means 7.5%.

# Allows for tiny rounding in float division, so exactly 10% off counts as "within 10%"
_TOLERANCE_SLACK = 1e-9


def pct_errors(actual: pd.Series, predicted: pd.Series) -> pd.Series:
    """Return each sale's % error: (predicted - actual) / actual * 100. Positive = guessed too high.

    Values are matched by position. Raises ValueError if the lengths differ,
    or if any actual price is missing, zero or negative.
    """
    if len(actual) != len(predicted):
        raise ValueError(f"actual has {len(actual)} values but predicted has {len(predicted)}.")
    actual_values = pd.Series(actual, dtype="float64").to_numpy()
    predicted_values = pd.Series(predicted, dtype="float64").to_numpy()
    if pd.isna(actual_values).any() or (actual_values <= 0).any():
        raise ValueError("Actual prices must all be present and above zero.")

    errors = (predicted_values - actual_values) * 100 / actual_values
    return pd.Series(errors, index=getattr(actual, "index", None), dtype="float64")


def median_abs_pct_error(actual: pd.Series, predicted: pd.Series) -> float:
    """Main measure: the middle value of the % errors, ignoring their sign."""
    return float(pct_errors(actual, predicted).abs().median())


def share_within(actual: pd.Series, predicted: pd.Series, tolerance: float) -> float:
    """Percent of predictions within ±tolerance % of the actual price (the edge counts as within)."""
    errors = pct_errors(actual, predicted)
    return float((errors.abs() <= tolerance + _TOLERANCE_SLACK).mean() * 100)


def median_signed_pct_error(actual: pd.Series, predicted: pd.Series) -> float:
    """Bias: the middle value of the % errors with their sign. Negative = usually guesses too low."""
    return float(pct_errors(actual, predicted).median())


def _summarise_errors(errors: pd.Series) -> dict[str, int | float]:
    """All error measures for a set of % errors."""
    abs_errors = errors.abs()
    return {
        "sales": len(errors),
        "median_abs_pct_error": float(abs_errors.median()),
        "within_10_pct": float((abs_errors <= 10 + _TOLERANCE_SLACK).mean() * 100),
        "within_20_pct": float((abs_errors <= 20 + _TOLERANCE_SLACK).mean() * 100),
        "median_signed_pct_error": float(errors.median()),
    }


def error_report(
    actual: pd.Series, predicted: pd.Series, groups: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Return the error measures overall, then for each group of each column in groups.

    groups has one row per sale (matched by position) and one column per breakdown,
    e.g. area_type, property_type, baseline_level. Missing group values form their own group.
    Columns: breakdown, group, sales, median_abs_pct_error, within_10_pct, within_20_pct,
    median_signed_pct_error.
    """
    errors = pct_errors(actual, predicted).reset_index(drop=True)
    rows = [{"breakdown": "overall", "group": "all", **_summarise_errors(errors)}]

    if groups is not None:
        if len(groups) != len(errors):
            raise ValueError(f"groups has {len(groups)} rows but there are {len(errors)} sales.")
        for column in groups.columns:
            keys = groups[column].reset_index(drop=True)
            for value, part in errors.groupby(keys, dropna=False, sort=True):
                rows.append({"breakdown": column, "group": value, **_summarise_errors(part)})

    return pd.DataFrame(rows)


# --- Ridge model on log price ---------------------------------------------
# One-hot "layers" from broad to specific. Ridge pulls small groups towards zero,
# i.e. towards the broader layer, so rare areas shrink towards their county.
CATEGORY_FEATURES = ["property_type", "county", "county_x_type", "area_label", "area_x_type"]
# With no_area_group=True, a missing area becomes its own group per county ("No area, Co. Cork")
NO_AREA_CATEGORY_FEATURES = [
    "property_type", "county", "county_x_type", "area_group", "area_group_x_type",
]
TIME_FEATURE = "years_since_start"
DUBLIN_TIME_FEATURE = "dublin_years_since_start"
WINDOW_CHOICES = (2, 3, 5)
ALPHA_CHOICES = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0)


@dataclass
class RidgeModel:
    """A fitted Ridge model plus what is needed to prepare new rows for it."""

    pipeline: Pipeline
    start: pd.Timestamp  # 1 January of the first year in the training window
    window_years: int
    alpha: float
    dublin_trend: bool = False  # True: Dublin gets its own growth rate
    no_area_group: bool = False  # True: sales with no area form a "No area, Co. X" group


def _time_features(dublin_trend: bool) -> list[str]:
    """The time columns: one national trend, plus Dublin's extra trend if switched on."""
    return [TIME_FEATURE, DUBLIN_TIME_FEATURE] if dublin_trend else [TIME_FEATURE]


def _category_features(no_area_group: bool) -> list[str]:
    """The one-hot columns: area_label layers, or area_group layers if the no-area group is on."""
    return NO_AREA_CATEGORY_FEATURES if no_area_group else CATEGORY_FEATURES


def _seen_categories(rows: pd.DataFrame, columns: list[str]) -> list[list[str]]:
    """The non-missing values of each category column, so missing values encode as all zeros."""
    return [sorted(rows[column].dropna().unique()) for column in columns]


def fit_ridge_model(
    train: pd.DataFrame,
    window_years: int = 3,
    alpha: float = 30.0,
    dublin_trend: bool = False,
    no_area_group: bool = False,
) -> RidgeModel:
    """Fit Ridge on log(price_incl_vat), using only the last window_years years of train.

    Features: one-hot layers (CATEGORY_FEATURES) and a straight-line time trend.
    With dublin_trend=True, county Dublin also gets its own extra growth rate.
    With no_area_group=True, sales with no area_label form a "No area, Co. X" group
    (NO_AREA_CATEGORY_FEATURES) instead of falling back to the county.
    Unseen categories (e.g. a town not in training) get no effect: they fall back to the broader layers.
    """
    if train.empty:
        raise ValueError("No training sales to fit the model on.")

    recent = recent_window(train, window_years)
    start = pd.Timestamp(year=int(recent["sale_date"].dt.year.min()), month=1, day=1)
    features = add_model_features(recent, start)
    categories = _category_features(no_area_group)

    encoder = ColumnTransformer(
        [
            (
                "categories",
                OneHotEncoder(
                    categories=_seen_categories(features, categories), handle_unknown="ignore"
                ),
                categories,
            ),
            ("time", "passthrough", _time_features(dublin_trend)),
        ]
    )
    pipeline = Pipeline([("encode", encoder), ("ridge", Ridge(alpha=alpha))])
    pipeline.fit(features, np.log(features[TARGET]))

    return RidgeModel(
        pipeline=pipeline,
        start=start,
        window_years=window_years,
        alpha=alpha,
        dublin_trend=dublin_trend,
        no_area_group=no_area_group,
    )


def predict_ridge_model(model: RidgeModel, rows: pd.DataFrame) -> pd.Series:
    """Predict prices in euro (exp of the predicted log price), with the same index as rows."""
    features = add_model_features(rows, model.start)
    log_prices = model.pipeline.predict(features)
    return pd.Series(np.exp(log_prices), index=rows.index, name="predicted_price")


def choose_ridge_settings(
    train: pd.DataFrame,
    check: pd.DataFrame,
    windows: tuple[int, ...] = WINDOW_CHOICES,
    alphas: tuple[float, ...] = ALPHA_CHOICES,
    dublin_trend: bool = False,
    no_area_group: bool = False,
) -> pd.DataFrame:
    """Fit every (window, alpha) on train and score it on check (the tuning year).

    dublin_trend and no_area_group are passed on to fit_ridge_model for every setting.
    Returns one row per setting with the overall error measures, best (lowest
    median_abs_pct_error) first. Only the data passed in is used.
    """
    results = []
    for window_years in windows:
        for alpha in alphas:
            model = fit_ridge_model(
                train, window_years, alpha, dublin_trend=dublin_trend, no_area_group=no_area_group
            )
            predicted = predict_ridge_model(model, check)
            overall = error_report(check[TARGET], predicted).iloc[0]
            results.append(
                {"window_years": window_years, "alpha": alpha}
                | overall.drop(["breakdown", "group"]).to_dict()
            )

    return (
        pd.DataFrame(results)
        .sort_values("median_abs_pct_error", kind="stable")
        .reset_index(drop=True)
    )
