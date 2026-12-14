"""Tests for housing.features."""

import pandas as pd
import pytest

from housing.features import add_model_features, model_rows, recent_window, split_by_time


def make_sales(dates: list[str], eligible: list[bool] | None = None) -> pd.DataFrame:
    """A tiny sales table with the given dd/mm/yyyy dates."""
    if eligible is None:
        eligible = [True] * len(dates)
    return pd.DataFrame(
        {
            "sale_date": pd.to_datetime(dates, format="%d/%m/%Y"),
            "price_incl_vat": [100_000.0 * (i + 1) for i in range(len(dates))],
            "is_model_eligible": eligible,
        }
    )


def test_model_rows_keeps_only_eligible_sales() -> None:
    sales = make_sales(["01/01/2023", "02/01/2023", "03/01/2023"], eligible=[True, False, True])

    rows = model_rows(sales)

    assert rows["price_incl_vat"].tolist() == [100_000.0, 300_000.0]
    assert rows.index.tolist() == [0, 1]


def test_model_rows_adds_sale_year_and_leaves_input_unchanged() -> None:
    sales = make_sales(["31/12/2022", "01/01/2023"])
    original = sales.copy()

    rows = model_rows(sales)

    assert rows["sale_year"].tolist() == [2022, 2023]
    pd.testing.assert_frame_equal(sales, original)


def test_split_by_time_uses_the_year_boundary() -> None:
    rows = make_sales(["15/06/2010", "31/12/2023", "01/01/2024", "31/12/2024"])

    train, test = split_by_time(rows, test_year=2024)

    assert train["sale_date"].dt.strftime("%d/%m/%Y").tolist() == ["15/06/2010", "31/12/2023"]
    assert test["sale_date"].dt.strftime("%d/%m/%Y").tolist() == ["01/01/2024", "31/12/2024"]


def test_split_by_time_leaves_out_later_years() -> None:
    rows = make_sales(["01/03/2023", "01/03/2024", "01/03/2025", "01/03/2026"])

    train, test = split_by_time(rows, test_year=2024)

    assert train["sale_date"].dt.year.tolist() == [2023]
    assert test["sale_date"].dt.year.tolist() == [2024]


def test_split_by_time_raises_when_no_training_sales() -> None:
    rows = make_sales(["01/03/2024"])

    with pytest.raises(ValueError, match="before 2024"):
        split_by_time(rows, test_year=2024)


def test_split_by_time_raises_when_no_test_sales() -> None:
    rows = make_sales(["01/03/2023"])

    with pytest.raises(ValueError, match="in 2024"):
        split_by_time(rows, test_year=2024)


def test_recent_window_keeps_the_last_n_years() -> None:
    train = make_sales(["01/06/2019", "31/12/2019", "01/01/2020", "01/06/2021", "31/12/2022"])

    kept = recent_window(train, years=3)

    assert kept["sale_date"].dt.year.tolist() == [2020, 2021, 2022]


def test_recent_window_rejects_zero_years() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        recent_window(make_sales(["01/01/2022"]), years=0)


def test_add_model_features() -> None:
    rows = pd.DataFrame(
        {
            "sale_date": pd.to_datetime(["01/01/2020", "02/07/2021"], format="%d/%m/%Y"),
            "county": ["Cork", "Dublin"],
            "area_label": [float("nan"), "Dublin 15"],
            "property_type": ["New", "Second-Hand"],
        }
    )
    original = rows.copy()

    out = add_model_features(rows, start=pd.Timestamp("2020-01-01"))

    assert out["years_since_start"].iloc[0] == 0.0
    assert out["years_since_start"].iloc[1] == pytest.approx(1.5, abs=0.01)  # 2 July of year 2
    assert out["dublin_years_since_start"].iloc[0] == 0.0  # Cork: no Dublin trend
    assert out["dublin_years_since_start"].iloc[1] == out["years_since_start"].iloc[1]  # Dublin
    assert out["county_x_type"].tolist() == ["Cork | New", "Dublin | Second-Hand"]
    assert pd.isna(out["area_x_type"].iloc[0])  # no area -> no area x type
    assert out["area_x_type"].iloc[1] == "Dublin 15 | Second-Hand"
    assert out["area_group"].tolist() == ["No area, Co. Cork", "Dublin 15"]
    assert out["area_group_x_type"].tolist() == ["No area, Co. Cork | New", "Dublin 15 | Second-Hand"]
    pd.testing.assert_frame_equal(rows, original)
