"""Prepare sales for modelling and split them by time (see "Modelling decisions" in CLAUDE.md)."""

import pandas as pd

# Label for sales with no area, per county: "No area, Co. Cork"
NO_AREA_PREFIX = "No area, Co. "


def model_rows(sales: pd.DataFrame) -> pd.DataFrame:
    """Return only the is_model_eligible sales, with an added sale_year column.

    The input DataFrame is not changed.
    """
    rows = sales.loc[sales["is_model_eligible"]].copy()
    rows["sale_year"] = rows["sale_date"].dt.year
    return rows.reset_index(drop=True)


def split_by_time(rows: pd.DataFrame, test_year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split sales into (train, test): train = all years before test_year, test = test_year only.

    Sales after test_year are left out. Never split randomly.
    Raises ValueError if either part would be empty.
    """
    years = rows["sale_date"].dt.year
    train = rows.loc[years < test_year].reset_index(drop=True)
    test = rows.loc[years == test_year].reset_index(drop=True)

    if train.empty:
        raise ValueError(f"No sales before {test_year} to train on.")
    if test.empty:
        raise ValueError(f"No sales in {test_year} to test on.")
    return train, test


def recent_window(train: pd.DataFrame, years: int) -> pd.DataFrame:
    """Keep only the sales from the last `years` calendar years of the training data.

    E.g. training data up to 2022 with years=3 keeps 2020, 2021 and 2022.
    """
    if years < 1:
        raise ValueError("years must be at least 1.")
    sale_years = train["sale_date"].dt.year
    first_year = int(sale_years.max()) - years + 1
    return train.loc[sale_years >= first_year].reset_index(drop=True)


def add_model_features(rows: pd.DataFrame, start: pd.Timestamp) -> pd.DataFrame:
    """Return a copy of rows with the model's extra columns:

    - years_since_start: years from `start` to the sale date (fractions for months/days)
    - dublin_years_since_start: the same for county Dublin, 0 elsewhere (for Dublin's own trend)
    - county_x_type: e.g. "Cork | New"
    - area_x_type: e.g. "Dublin 15 | New"; missing when area_label is missing
    - area_group: area_label, or "No area, Co. Cork" when area_label is missing
    - area_group_x_type: e.g. "No area, Co. Cork | New"
    """
    out = rows.copy()
    # Make the text columns text even if all values are missing (pandas would make them numbers);
    # missing values stay missing
    out = out.astype({"county": "str", "property_type": "str", "area_label": "str"})
    out["years_since_start"] = (out["sale_date"] - start).dt.days / 365.25
    out["dublin_years_since_start"] = out["years_since_start"].where(out["county"] == "Dublin", 0.0)
    out["county_x_type"] = out["county"] + " | " + out["property_type"]
    out["area_x_type"] = out["area_label"] + " | " + out["property_type"]
    out["area_group"] = out["area_label"].fillna(NO_AREA_PREFIX + out["county"])
    out["area_group_x_type"] = out["area_group"] + " | " + out["property_type"]
    return out
