"""Tests for housing.model (the median baseline)."""

import pandas as pd
import pytest

from housing.features import add_model_features
from housing.model import (
    MIN_BASELINE_SALES,
    choose_ridge_settings,
    error_report,
    fit_ridge_model,
    fit_median_baseline,
    median_abs_pct_error,
    median_signed_pct_error,
    pct_errors,
    predict_median_baseline,
    predict_ridge_model,
    share_within,
)

NA = float("nan")
COLUMNS = ["sale_date", "county", "area_label", "property_type", "price_incl_vat"]


def make_sales(rows: list[tuple]) -> pd.DataFrame:
    """Build a sales table from (dd/mm/yyyy, county, area_label, property_type, price) tuples."""
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["sale_date"] = pd.to_datetime(df["sale_date"], format="%d/%m/%Y")
    return df


@pytest.fixture
def train() -> pd.DataFrame:
    """Training sales; the final year is 2023. Each median below is different on purpose.

    With min_sales=3, in 2023:
      area A + Second-Hand: 100, 200, 400           -> 200
      area A:               100, 200, 400, 1000     -> 300
      area B: only 2 sales                          -> too few
      county X + Second-Hand: 100, 200, 400, 800, 900 -> 400
      county X + New: only 1 sale                   -> too few
      county X:             + 1000                  -> 600
      county Y (no area labels): 10, 20, 30, 40     -> 25
      national: all ten 2023 sales                  -> 150
    The 2022 sales are very expensive and must be ignored.
    """
    return make_sales(
        [
            ("01/06/2022", "X", "A", "Second-Hand", 5_000_000.0),
            ("02/06/2022", "X", "A", "Second-Hand", 5_000_000.0),
            ("03/06/2022", "X", "A", "Second-Hand", 5_000_000.0),
            ("01/02/2023", "X", "A", "Second-Hand", 100.0),
            ("02/02/2023", "X", "A", "Second-Hand", 200.0),
            ("03/02/2023", "X", "A", "Second-Hand", 400.0),
            ("04/02/2023", "X", "A", "New", 1000.0),
            ("05/02/2023", "X", "B", "Second-Hand", 800.0),
            ("06/02/2023", "X", "B", "Second-Hand", 900.0),
            ("07/02/2023", "Y", NA, "Second-Hand", 10.0),
            ("08/02/2023", "Y", NA, "Second-Hand", 20.0),
            ("09/02/2023", "Y", NA, "Second-Hand", 30.0),
            ("10/02/2023", "Y", NA, "Second-Hand", 40.0),
        ]
    )


@pytest.fixture
def test_rows() -> pd.DataFrame:
    """2024 sales to predict, one for each fallback situation."""
    return make_sales(
        [
            ("01/03/2024", "X", "A", "Second-Hand", 0.0),  # area + type
            ("01/03/2024", "X", "A", "New", 0.0),  # area only (too few New in A)
            ("01/03/2024", "X", "B", "Second-Hand", 0.0),  # area B too small -> county + type
            ("01/03/2024", "X", "B", "New", 0.0),  # too few New in X -> county
            ("01/03/2024", "X", NA, "Second-Hand", 0.0),  # no area label -> county + type
            ("01/03/2024", "Y", NA, "New", 0.0),  # no New in Y -> county
            ("01/03/2024", "Z", "C", "Second-Hand", 0.0),  # county never seen -> national
        ]
    )


def test_baseline_uses_only_the_final_training_year(train: pd.DataFrame) -> None:
    baseline = fit_median_baseline(train, min_sales=3)

    assert baseline.year == 2023
    assert baseline.national_median == 150.0


def test_baseline_falls_back_step_by_step(train: pd.DataFrame, test_rows: pd.DataFrame) -> None:
    baseline = fit_median_baseline(train, min_sales=3)

    result = predict_median_baseline(baseline, test_rows)

    assert result["predicted_price"].tolist() == [200.0, 300.0, 400.0, 600.0, 400.0, 25.0, 150.0]
    assert result["baseline_level"].tolist() == [
        "area_label + property_type",
        "area_label",
        "county + property_type",
        "county",
        "county + property_type",
        "county",
        "national",
    ]


def test_predict_keeps_the_rows_index(train: pd.DataFrame, test_rows: pd.DataFrame) -> None:
    baseline = fit_median_baseline(train, min_sales=3)
    shuffled = test_rows.set_index(pd.Index([70, 60, 50, 40, 30, 20, 10]))

    result = predict_median_baseline(baseline, shuffled)

    assert result.index.tolist() == [70, 60, 50, 40, 30, 20, 10]
    assert result.loc[70, "predicted_price"] == 200.0
    assert result.loc[10, "baseline_level"] == "national"


def test_default_minimum_is_30_sales() -> None:
    train = make_sales(
        [("01/05/2023", "W", "C", "Second-Hand", 100.0)] * 30
        + [("01/05/2023", "W", "D", "Second-Hand", 200.0)] * 29
    )
    test_rows = make_sales(
        [
            ("01/05/2024", "W", "C", "Second-Hand", 0.0),
            ("01/05/2024", "W", "D", "Second-Hand", 0.0),
        ]
    )

    result = predict_median_baseline(fit_median_baseline(train), test_rows)

    assert MIN_BASELINE_SALES == 30
    assert result["baseline_level"].tolist() == [
        "area_label + property_type",  # 30 sales: enough
        "county + property_type",  # 29 sales: falls back
    ]


def test_fit_raises_on_empty_training_data() -> None:
    with pytest.raises(ValueError, match="No training sales"):
        fit_median_baseline(make_sales([]))


# --- Error measures -------------------------------------------------------
# Hand example: four sales at 100, predicted 90, 105, 130, 100.
#   % errors:          -10, +5, +30, 0
#   ignoring sign:      10,  5,  30, 0  -> sorted 0, 5, 10, 30 -> median (5 + 10) / 2 = 7.5
#   within ±10%:        3 of 4 (10 counts as within)          -> 75
#   within ±20%:        3 of 4 (30 is outside)                -> 75
#   with sign, sorted: -10, 0, 5, 30 -> median (0 + 5) / 2    = 2.5
ACTUAL = pd.Series([100.0, 100.0, 100.0, 100.0])
PREDICTED = pd.Series([90.0, 105.0, 130.0, 100.0])


def test_pct_errors_by_hand() -> None:
    assert pct_errors(ACTUAL, PREDICTED).tolist() == [-10.0, 5.0, 30.0, 0.0]


def test_pct_errors_is_relative_to_the_actual_price() -> None:
    # 50k too high on a 200k home is +25%; 50k too low on a 400k home is -12.5%
    errors = pct_errors(pd.Series([200_000.0, 400_000.0]), pd.Series([250_000.0, 350_000.0]))
    assert errors.tolist() == [25.0, -12.5]


def test_median_abs_pct_error_by_hand() -> None:
    assert median_abs_pct_error(ACTUAL, PREDICTED) == 7.5


def test_share_within_by_hand() -> None:
    assert share_within(ACTUAL, PREDICTED, 10) == 75.0
    assert share_within(ACTUAL, PREDICTED, 20) == 75.0
    assert share_within(ACTUAL, PREDICTED, 5) == 50.0  # 5 and 0 are within; 10 and 30 are not


def test_share_within_counts_the_exact_edge_on_awkward_prices() -> None:
    # 199,999.99 -> 219,999.989 is exactly +10%, but float division gives 10.000000000000005
    actual, predicted = pd.Series([199_999.99]), pd.Series([219_999.989])
    assert pct_errors(actual, predicted).iloc[0] > 10  # the rounding really happens
    assert share_within(actual, predicted, 10) == 100.0


def test_median_signed_pct_error_by_hand() -> None:
    assert median_signed_pct_error(ACTUAL, PREDICTED) == 2.5


def test_median_signed_pct_error_is_negative_when_guessing_too_low() -> None:
    assert median_signed_pct_error(pd.Series([100.0, 100.0, 100.0]), pd.Series([80.0, 90.0, 110.0])) == -10.0


@pytest.mark.parametrize("bad_actual", [0.0, -5.0, NA])
def test_pct_errors_rejects_missing_zero_or_negative_actual(bad_actual: float) -> None:
    with pytest.raises(ValueError, match="above zero"):
        pct_errors(pd.Series([100.0, bad_actual]), pd.Series([100.0, 100.0]))


def test_pct_errors_rejects_different_lengths() -> None:
    with pytest.raises(ValueError, match="predicted has 1"):
        pct_errors(pd.Series([100.0, 100.0]), pd.Series([100.0]))


def test_error_report_overall_row_matches_the_hand_example() -> None:
    report = error_report(ACTUAL, PREDICTED)

    assert report.to_dict("records") == [
        {
            "breakdown": "overall",
            "group": "all",
            "sales": 4,
            "median_abs_pct_error": 7.5,
            "within_10_pct": 75.0,
            "within_20_pct": 75.0,
            "median_signed_pct_error": 2.5,
        }
    ]


def test_error_report_breaks_down_by_each_group_column() -> None:
    # Sales 1-2 are "New" (errors -10, +5); sales 3-4 are "Second-Hand" (errors +30, 0).
    groups = pd.DataFrame(
        {
            "property_type": ["New", "New", "Second-Hand", "Second-Hand"],
            "area_type": ["Town", "City", "Town", None],
        }
    )

    report = error_report(ACTUAL, PREDICTED, groups).set_index(["breakdown", "group"], drop=False)

    assert report["breakdown"].tolist() == [
        "overall", "property_type", "property_type", "area_type", "area_type", "area_type",
    ]
    new = report.loc[("property_type", "New")]
    assert new["sales"] == 2
    assert new["median_abs_pct_error"] == 7.5  # middle of 10 and 5
    assert new["within_10_pct"] == 100.0
    assert new["median_signed_pct_error"] == -2.5  # middle of -10 and +5

    second_hand = report.loc[("property_type", "Second-Hand")]
    assert second_hand["median_abs_pct_error"] == 15.0  # middle of 30 and 0
    assert second_hand["within_20_pct"] == 50.0

    town = report.loc[("area_type", "Town")]
    assert town["sales"] == 2
    assert town["median_signed_pct_error"] == 10.0  # middle of -10 and +30
    # The missing area_type forms its own group
    assert report["group"].isna().sum() == 1


def test_error_report_matches_groups_by_position_not_index() -> None:
    # Predictions with a different index (as from a filtered DataFrame) still line up by position
    actual = pd.Series([100.0, 200.0], index=[10, 20])
    predicted = pd.Series([110.0, 200.0], index=[0, 1])
    groups = pd.DataFrame({"county": ["X", "Y"]}, index=[5, 6])

    report = error_report(actual, predicted, groups).set_index("group")

    assert report.loc["X", "median_signed_pct_error"] == 10.0
    assert report.loc["Y", "median_signed_pct_error"] == 0.0


def test_error_report_rejects_groups_of_the_wrong_length() -> None:
    with pytest.raises(ValueError, match="groups has 1 rows"):
        error_report(ACTUAL, PREDICTED, pd.DataFrame({"county": ["X"]}))


# --- Ridge model ------------------------------------------------------------
GROWTH = 1.10  # made-up market: +10% a year
AREA_FACTOR = {"A": 1.2, "B": 1.0}  # area A is 20% dearer than area B


def exact_price(sale_date: pd.Timestamp, area: str, start: str = "2021-01-01") -> float:
    """Price under the made-up rule: 100,000 grown 10% a year from `start`, times the area factor."""
    years = (sale_date - pd.Timestamp(start)).days / 365.25
    return 100_000 * GROWTH**years * AREA_FACTOR[area]


def rule_sales(first_year: int = 2021, last_year: int = 2023) -> pd.DataFrame:
    """One Second-Hand sale per month in each of areas A and B (county X), priced by the rule."""
    rows = []
    for year in range(first_year, last_year + 1):
        for month in range(1, 13):
            for area in AREA_FACTOR:
                date = pd.Timestamp(year=year, month=month, day=15)
                rows.append((date.strftime("%d/%m/%Y"), "X", area, "Second-Hand", exact_price(date, area)))
    return make_sales(rows)


def to_predict(area_labels: list) -> pd.DataFrame:
    """Second-Hand sales in county X on 15 June 2024, one per area label (price unknown = 0)."""
    return make_sales([("15/06/2024", "X", area, "Second-Hand", 0.0) for area in area_labels])


def test_ridge_recovers_the_trend_and_area_effect() -> None:
    model = fit_ridge_model(rule_sales(), window_years=3, alpha=1e-6)

    predicted = predict_ridge_model(model, to_predict(["A", "B"]))

    june_2024 = pd.Timestamp("2024-06-15")
    assert predicted.iloc[0] == pytest.approx(exact_price(june_2024, "A"), rel=0.01)
    assert predicted.iloc[1] == pytest.approx(exact_price(june_2024, "B"), rel=0.01)


def test_ridge_uses_only_the_window() -> None:
    # 2015-2018 crash at -20% a year, then the +10% rule from 2021; a 3-year window never sees the crash
    crash = make_sales(
        [
            (f"15/06/{year}", "X", area, "Second-Hand", 500_000 * 0.8 ** (year - 2015))
            for year in range(2015, 2019)
            for area in AREA_FACTOR
        ]
    )
    train = pd.concat([crash, rule_sales()], ignore_index=True)

    model = fit_ridge_model(train, window_years=3, alpha=1e-6)

    assert model.start == pd.Timestamp("2021-01-01")
    predicted = predict_ridge_model(model, to_predict(["A"]))
    assert predicted.iloc[0] == pytest.approx(exact_price(pd.Timestamp("2024-06-15"), "A"), rel=0.01)


def test_missing_and_unseen_areas_get_the_county_price() -> None:
    model = fit_ridge_model(rule_sales(), window_years=3, alpha=1.0)

    a, b, missing, unseen = predict_ridge_model(model, to_predict(["A", "B", NA, "Never Seen"]))

    assert missing == pytest.approx(unseen)  # both: area layers off -> county + type
    assert b < missing < a  # the county level sits between its areas


def test_rare_area_is_pulled_towards_its_county() -> None:
    # Area R: only 2 sales, at double area B's price
    rare = make_sales(
        [
            ("15/06/2023", "X", "R", "Second-Hand", 2 * exact_price(pd.Timestamp("2023-06-15"), "B")),
            ("15/07/2023", "X", "R", "Second-Hand", 2 * exact_price(pd.Timestamp("2023-07-15"), "B")),
        ]
    )
    train = pd.concat([rule_sales(), rare], ignore_index=True)
    rows = to_predict(["R", "Never Seen"])

    weak_r, _ = predict_ridge_model(fit_ridge_model(train, 3, alpha=0.01), rows)
    strong_r, strong_county = predict_ridge_model(fit_ridge_model(train, 3, alpha=100.0), rows)

    # With almost no pull, R keeps its own price: double area B's, grown to June 2024
    assert weak_r == pytest.approx(2 * exact_price(pd.Timestamp("2024-06-15"), "B"), rel=0.01)
    # With a strong pull, R is moved part of the way towards the county level
    assert weak_r > strong_r > strong_county


def test_predictions_are_positive_prices_in_row_order() -> None:
    model = fit_ridge_model(rule_sales(), window_years=3, alpha=10.0)
    rows = to_predict(["B", "A", "B"]).set_index(pd.Index([30, 20, 10]))

    predicted = predict_ridge_model(model, rows)

    assert predicted.index.tolist() == [30, 20, 10]
    assert (predicted > 0).all()
    assert predicted.loc[20] > predicted.loc[30]  # A is dearer than B
    assert predicted.loc[30] == predicted.loc[10]


def test_fit_ridge_raises_on_empty_training_data() -> None:
    with pytest.raises(ValueError, match="No training sales"):
        fit_ridge_model(make_sales([]))


def test_choose_ridge_settings_picks_the_window_that_follows_the_turn() -> None:
    # Falling 2016-2020, then rising +10% a year from 2021. The check year 2023 keeps rising,
    # so a 2-year window (2021-2022) is clearly best; 5 years (2018-2022) mixes in the fall.
    falling = make_sales(
        [
            (f"15/{month:02d}/{year}", "X", area, "Second-Hand", 300_000 * 0.85 ** (year - 2016))
            for year in range(2016, 2021)
            for month in (3, 9)
            for area in AREA_FACTOR
        ]
    )
    rising = rule_sales(2021, 2023)
    years = rising["sale_date"].dt.year
    train = pd.concat([falling, rising.loc[years < 2023]], ignore_index=True)
    check = rising.loc[years == 2023].reset_index(drop=True)

    results = choose_ridge_settings(train, check, windows=(2, 5), alphas=(0.01, 10.0))

    assert len(results) == 4  # every combination
    assert results.loc[0, "window_years"] == 2
    assert results["median_abs_pct_error"].is_monotonic_increasing
    assert list(results.columns) == [
        "window_years", "alpha", "sales", "median_abs_pct_error",
        "within_10_pct", "within_20_pct", "median_signed_pct_error",
    ]


# --- Ridge model: Dublin trend ----------------------------------------------
def two_speed_sales() -> pd.DataFrame:
    """2021-2023 monthly sales: Dublin grows 2% a year, county X grows 10% a year (both start at 100,000)."""
    rows = []
    for year in range(2021, 2024):
        for month in range(1, 13):
            date = pd.Timestamp(year=year, month=month, day=15)
            years = (date - pd.Timestamp("2021-01-01")).days / 365.25
            day = date.strftime("%d/%m/%Y")
            rows.append((day, "Dublin", "Dublin 15", "Second-Hand", 100_000 * 1.02**years))
            rows.append((day, "X", "A", "Second-Hand", 100_000 * 1.10**years))
    return make_sales(rows)


def two_speed_expected(growth: float) -> float:
    """The made-up rule's price on 15 June 2024."""
    return 100_000 * growth ** ((pd.Timestamp("2024-06-15") - pd.Timestamp("2021-01-01")).days / 365.25)


TWO_SPEED_ROWS = make_sales(
    [
        ("15/06/2024", "Dublin", "Dublin 15", "Second-Hand", 0.0),
        ("15/06/2024", "X", "A", "Second-Hand", 0.0),
    ]
)


def test_dublin_trend_recovers_both_growth_rates() -> None:
    model = fit_ridge_model(two_speed_sales(), window_years=3, alpha=1e-6, dublin_trend=True)

    dublin, county_x = predict_ridge_model(model, TWO_SPEED_ROWS)

    assert model.dublin_trend is True
    assert dublin == pytest.approx(two_speed_expected(1.02), rel=0.01)
    assert county_x == pytest.approx(two_speed_expected(1.10), rel=0.01)


def test_one_national_trend_overshoots_dublin_and_undershoots_the_rest() -> None:
    model = fit_ridge_model(two_speed_sales(), window_years=3, alpha=1e-6)

    dublin, county_x = predict_ridge_model(model, TWO_SPEED_ROWS)

    assert model.dublin_trend is False
    assert dublin > two_speed_expected(1.02) * 1.05
    assert county_x < two_speed_expected(1.10) * 0.95


def test_without_dublin_trend_the_dublin_column_is_ignored() -> None:
    # Switch off = the earlier model: changing the Dublin time column must change nothing
    train = two_speed_sales()
    model = fit_ridge_model(train, window_years=3, alpha=10.0)
    features = add_model_features(TWO_SPEED_ROWS, model.start)
    scrambled = features.assign(dublin_years_since_start=999.0)

    assert (model.pipeline.predict(features) == model.pipeline.predict(scrambled)).all()


def test_choose_ridge_settings_passes_the_dublin_switch_on() -> None:
    sales = two_speed_sales()
    years = sales["sale_date"].dt.year
    train, check = sales.loc[years < 2023], sales.loc[years == 2023].reset_index(drop=True)

    shared = choose_ridge_settings(train, check, windows=(2,), alphas=(1e-6,))
    separate = choose_ridge_settings(train, check, windows=(2,), alphas=(1e-6,), dublin_trend=True)

    assert separate.loc[0, "median_abs_pct_error"] < 0.5  # near-perfect with two trends
    assert shared.loc[0, "median_abs_pct_error"] > separate.loc[0, "median_abs_pct_error"]


# --- Ridge model: "No area, Co. X" group --------------------------------------
TOWNS = [f"Town {n}" for n in range(10)]


def town_and_rural_sales() -> pd.DataFrame:
    """2021-2023, county X, flat prices: ten towns sell at 200,000; sales with no area at 100,000.

    With many towns, Ridge finds it "cheaper" to lift the whole county than to give each
    town its own effect, and without a no-area group that lift spills onto the rural sales.
    """
    rows = []
    for year in range(2021, 2024):
        for month in range(1, 13):
            day = f"15/{month:02d}/{year}"
            rows += [(day, "X", town, "Second-Hand", 200_000.0) for town in TOWNS]
            rows.append((day, "X", NA, "Second-Hand", 100_000.0))
    return make_sales(rows)


def test_no_area_group_prices_rural_sales_on_their_own() -> None:
    model = fit_ridge_model(town_and_rural_sales(), 3, alpha=1e-6, no_area_group=True)

    town, rural = predict_ridge_model(model, to_predict(["Town 0", NA]))

    assert model.no_area_group is True
    assert town == pytest.approx(200_000, rel=0.01)
    assert rural == pytest.approx(100_000, rel=0.01)


def test_no_area_group_fixes_the_rural_overshoot() -> None:
    rows = to_predict([NA])

    (old_rural,) = predict_ridge_model(fit_ridge_model(town_and_rural_sales(), 3, alpha=10.0), rows)
    (new_rural,) = predict_ridge_model(
        fit_ridge_model(town_and_rural_sales(), 3, alpha=10.0, no_area_group=True), rows
    )

    assert old_rural > 130_000  # the old problem: rural sales pulled up towards the towns
    assert new_rural < 115_000  # their own group keeps them near 100,000


def test_no_area_group_still_gives_an_unseen_town_a_county_price() -> None:
    model = fit_ridge_model(town_and_rural_sales(), 3, alpha=1e-6, no_area_group=True)

    town, rural, unseen = predict_ridge_model(model, to_predict(["Town 0", NA, "Never Seen"]))

    assert rural < unseen <= town  # an unseen town is not treated as a rural sale


def test_without_no_area_group_the_area_group_columns_are_ignored() -> None:
    model = fit_ridge_model(town_and_rural_sales(), 3, alpha=10.0)
    features = add_model_features(to_predict(["Town 0", NA]), model.start)
    scrambled = features.assign(area_group="Junk", area_group_x_type="Junk | Junk")

    assert (model.pipeline.predict(features) == model.pipeline.predict(scrambled)).all()


def test_choose_ridge_settings_passes_the_no_area_switch_on() -> None:
    sales = town_and_rural_sales()
    years = sales["sale_date"].dt.year
    train = sales.loc[years < 2023]
    rural_check = sales.loc[(years == 2023) & sales["area_label"].isna()].reset_index(drop=True)

    mixed = choose_ridge_settings(train, rural_check, windows=(2,), alphas=(10.0,))
    grouped = choose_ridge_settings(train, rural_check, windows=(2,), alphas=(10.0,), no_area_group=True)

    assert grouped.loc[0, "median_abs_pct_error"] < mixed.loc[0, "median_abs_pct_error"]
