"""Tests for housing.clean."""

import pandas as pd
import pytest

from housing.clean import (
    add_vat,
    clean_ppr,
    drop_exact_duplicates,
    extract_dublin_district,
    extract_place,
    is_road_like,
    tidy_place,
    to_area,
    to_routing_key,
    flag_bulk_suspect,
    flag_low_price_suspect,
    flag_model_eligible,
    flag_new_no_vat,
    flag_possible_duplicates,
    has_bulk_unit_range,
    parse_price,
    parse_sale_date,
    to_property_type,
    yes_no_to_bool,
)


def make_raw(rows: list[dict]) -> pd.DataFrame:
    """Build a tiny raw-PPR-style DataFrame (all text), filling unspecified columns."""
    defaults = {
        "sale_date": "01/01/2010",
        "address": "1 Main Street, Athlone",
        "county": "Westmeath",
        "eircode": None,
        "price": "€200,000.00",
        "not_full_market_price": "No",
        "vat_exclusive": "No",
        "description": "Second-Hand Dwelling house /Apartment",
        "size_description": None,
    }
    return pd.DataFrame([{**defaults, **row} for row in rows], dtype=str)


# --- parse_sale_date ---

def test_parse_sale_date_is_day_first() -> None:
    dates = pd.Series(["03/01/2010", "23/10/2026"])

    parsed = parse_sale_date(dates)

    assert parsed[0] == pd.Timestamp(2010, 1, 3)  # 3 January, not 1 March
    assert parsed[1] == pd.Timestamp(2026, 10, 23)


def test_parse_sale_date_rejects_bad_date() -> None:
    with pytest.raises(ValueError, match="sale dates"):
        parse_sale_date(pd.Series(["01/01/2010", "2010-01-01"]))


# --- parse_price ---

def test_parse_price_strips_euro_and_commas() -> None:
    prices = pd.Series(["€343,000.00", "€1,250,000.50", "€5,000.00"])

    assert parse_price(prices).tolist() == [343000.0, 1250000.5, 5000.0]


def test_parse_price_rejects_bad_price() -> None:
    with pytest.raises(ValueError, match="prices"):
        parse_price(pd.Series(["€343,000.00", "unknown"]))


# --- drop_exact_duplicates ---

def test_drop_exact_duplicates_keeps_first() -> None:
    raw = make_raw([
        {"address": "A"},
        {"address": "A"},  # exact copy of row 0
        {"address": "B"},
    ])

    result = drop_exact_duplicates(raw)

    assert result.index.tolist() == [0, 2]


def test_drop_exact_duplicates_keeps_rows_differing_in_one_column() -> None:
    raw = make_raw([{"county": "Dublin"}, {"county": "Meath"}])

    assert len(drop_exact_duplicates(raw)) == 2


# --- flag_possible_duplicates ---

def test_flag_possible_duplicates_flags_every_row_in_group() -> None:
    raw = make_raw([
        {"address": "A", "county": "Dublin"},
        {"address": "A", "county": "Meath"},       # same date+address+price as row 0
        {"address": "A", "price": "€1.00"},        # different price
        {"address": "B"},                          # different address
        {"address": "A", "sale_date": "02/01/2010"},  # different date
    ])

    assert flag_possible_duplicates(raw).tolist() == [True, True, False, False, False]


# --- to_property_type ---

def test_to_property_type_maps_all_known_descriptions() -> None:
    descriptions = pd.Series([
        "Second-Hand Dwelling house /Apartment",
        "New Dwelling house /Apartment",
        "Teach/Árasán Cónaithe Atháimhe",
        "Teach/Árasán Cónaithe Nua",
        "Teach/?ras?n C?naithe Nua",  # broken-encoding row in the real data
    ])

    assert to_property_type(descriptions).tolist() == [
        "Second-Hand", "New", "Second-Hand", "New", "New",
    ]


def test_to_property_type_is_str_dtype() -> None:
    result = to_property_type(pd.Series(["New Dwelling house /Apartment"], dtype=str))

    assert result.dtype == pd.Series(["x"], dtype=str).dtype


def test_to_property_type_rejects_unknown_description() -> None:
    with pytest.raises(ValueError, match="neither New nor Second-Hand"):
        to_property_type(pd.Series(["New Dwelling house /Apartment", "Castle"]))


# --- yes_no_to_bool ---

def test_yes_no_to_bool_converts_values() -> None:
    result = yes_no_to_bool(pd.Series(["Yes", "No", "No"]))

    assert result.tolist() == [True, False, False]
    assert result.dtype == bool


def test_yes_no_to_bool_rejects_other_values() -> None:
    with pytest.raises(ValueError, match="not 'Yes'/'No'"):
        yes_no_to_bool(pd.Series(["Yes", "yes"]))


# --- flag_new_no_vat / add_vat (rule 5) ---

def test_flag_new_no_vat() -> None:
    property_type = pd.Series(["New", "New", "Second-Hand", "Second-Hand"])
    vat_exclusive = pd.Series([True, False, True, False])

    assert flag_new_no_vat(property_type, vat_exclusive).tolist() == [False, True, False, False]


def test_add_vat_only_where_vat_exclusive() -> None:
    price = pd.Series([200000.0, 200000.0, 100.0])
    vat_exclusive = pd.Series([True, False, True])

    assert add_vat(price, vat_exclusive).tolist() == [227000.0, 200000.0, 113.5]


def test_add_vat_rounds_to_cents() -> None:
    result = add_vat(pd.Series([123456.78]), pd.Series([True]))

    assert result[0] == 140123.45  # 123456.78 * 1.135 = 140123.4453


# --- has_bulk_unit_range / flag_bulk_suspect (rule 6) ---

@pytest.mark.parametrize(
    "address, expected",
    [
        ("Units 1-37 Eastgate Hall, Clondalkin", True),
        ("APTS 1 - 19, ST NICHOLAS HOUSE, CHURCH ST", True),
        ("1-3 Main Street, Ennis", True),  # range covers 3 numbers
        ("12-14 Main Street, Ennis", True),
        ("78-79 Ard Abhainn, Knockraha", False),  # covers only 2 numbers
        ("5-6 Maypole Crescent, Knocklong", False),
        ("Apartment 9, 1-4 Sussex Street, Dun Laoghaire", False),  # one home in the building
        ("APT 9, ALDBOROUGH COURT, 1-4 NORTH STRAND RD", False),
        ("Apartment no. 7, 44-48 Connaught Street", False),
        ("Apartment number 97, 52-58 Station Road", False),
        ("Apt 1-5, 88 North Main Street", True),  # "Apt 1-5" is a range, not one home
        ("1 Main Street, 2-4 Back Lane", True),  # range not at the start still counts
        ("5 Braemor Drive, Churchtown", False),
    ],
)
def test_has_bulk_unit_range(address: str, expected: bool) -> None:
    assert has_bulk_unit_range(pd.Series([address])).tolist() == [expected]


@pytest.mark.parametrize(
    "address, expected",
    [
        # Bulk keywords
        ("Site for Blocks B and C, Woodbrook, Shankill", True),
        ("48 Units at Cronins Wood, Spa Road, Killarney", True),
        ("1 2 3 4 and others, Rathgoggin Place", True),
        ("24 25 26, & others  Rathgoggin Place", True),
        ("Units 1-37 Eastgate Hall, Clondalkin", True),
        # Ordinary single homes that must NOT be flagged
        ("Apartment 5, Block B, Honeypark", False),
        ("Apt 12, Taney Court, Dundrum", False),
        ("APT 3 CASTLEPARK APARTMENTS, LEIGHLIN ROAD", False),
        ("12 HOWTH LODGE APTS, CLARMONT ROAD", False),
        ("Property Described in Folio 12058F., Co Kilkenny", False),
        ("Unit 4, The Mill, Kilkenny", False),
        ("12 Blockhouse Road, Cork", False),  # "block" inside another word
        ("5 Braemor Drive, Churchtown", False),
    ],
)
def test_flag_bulk_suspect_address(address: str, expected: bool) -> None:
    result = flag_bulk_suspect(pd.Series([300000.0]), pd.Series([address]))

    assert result.tolist() == [expected]


def test_flag_bulk_suspect_price_threshold() -> None:
    price = pd.Series([5_000_000.0, 5_000_000.01, 12_000_000.0])
    addresses = pd.Series(["1 Main Street"] * 3)

    assert flag_bulk_suspect(price, addresses).tolist() == [False, True, True]


# --- flag_low_price_suspect (rule 7) ---

def test_flag_low_price_suspect_threshold() -> None:
    price = pd.Series([5001.0, 19999.99, 20000.0, 250000.0])

    assert flag_low_price_suspect(price).tolist() == [True, True, False, False]


# --- flag_model_eligible (rule 9) ---

def test_flag_model_eligible_excludes_any_flag() -> None:
    df = pd.DataFrame({
        "not_full_market_price": [False, True, False, False, False],
        "is_bulk_suspect":       [False, False, True, False, False],
        "is_low_price_suspect":  [False, False, False, True, False],
        "is_new_no_vat":         [False, False, False, False, True],
    })

    assert flag_model_eligible(df).tolist() == [True, False, False, False, False]


def test_flag_model_eligible_ignores_possible_duplicate() -> None:
    df = pd.DataFrame({
        "not_full_market_price": [False],
        "is_bulk_suspect": [False],
        "is_low_price_suspect": [False],
        "is_new_no_vat": [False],
        "is_possible_duplicate": [True],
    })

    assert flag_model_eligible(df).tolist() == [True]


# --- clean_ppr (all steps together) ---

def test_clean_ppr_end_to_end() -> None:
    raw = make_raw([
        {"address": "A", "sale_date": "03/01/2010", "price": "€343,000.00",
         "vat_exclusive": "Yes", "description": "New Dwelling house /Apartment"},
        {"address": "A", "sale_date": "03/01/2010", "price": "€343,000.00",
         "vat_exclusive": "Yes", "description": "New Dwelling house /Apartment"},  # exact dup
        {"address": "B", "not_full_market_price": "Yes"},
        {"address": "B", "county": "Meath"},  # near-dup of row 2
    ])

    df = clean_ppr(raw)

    assert len(df) == 3
    assert df.index.tolist() == [0, 1, 2]
    assert df["sale_date"].tolist() == [
        pd.Timestamp(2010, 1, 3), pd.Timestamp(2010, 1, 1), pd.Timestamp(2010, 1, 1),
    ]
    assert df["price"].tolist() == [343000.0, 200000.0, 200000.0]
    assert df["is_possible_duplicate"].tolist() == [False, True, True]
    assert df["property_type"].tolist() == ["New", "Second-Hand", "Second-Hand"]
    assert df["vat_exclusive"].tolist() == [True, False, False]
    assert df["not_full_market_price"].tolist() == [False, True, False]
    assert "description" in df.columns  # original column kept
    # Part 2: VAT and flags
    assert df["is_new_no_vat"].tolist() == [False, False, False]
    assert df["price_incl_vat"].tolist() == [389305.0, 200000.0, 200000.0]
    assert df["is_bulk_suspect"].tolist() == [False, False, False]
    assert df["is_low_price_suspect"].tolist() == [False, False, False]
    assert df["is_model_eligible"].tolist() == [True, False, True]  # row 1 is not full market price


def test_clean_ppr_price_flags_use_price_incl_vat() -> None:
    raw = make_raw([
        # €4.5m + 13.5% VAT = €5,107,500 -> bulk
        {"address": "A", "price": "€4,500,000.00", "vat_exclusive": "Yes",
         "description": "New Dwelling house /Apartment"},
        # €4.5m, no VAT added -> not bulk
        {"address": "B", "price": "€4,500,000.00"},
        # €18,000 + 13.5% VAT = €20,430 -> not low price
        {"address": "C", "price": "€18,000.00", "vat_exclusive": "Yes",
         "description": "New Dwelling house /Apartment"},
        # €18,000, no VAT added -> low price
        {"address": "D", "price": "€18,000.00"},
    ])

    df = clean_ppr(raw)

    assert df["is_bulk_suspect"].tolist() == [True, False, False, False]
    assert df["is_low_price_suspect"].tolist() == [False, False, False, True]
    assert df["is_model_eligible"].tolist() == [False, True, True, False]


def test_clean_ppr_does_not_change_input() -> None:
    raw = make_raw([{"address": "A"}, {"address": "A"}])
    before = raw.copy()

    clean_ppr(raw)

    pd.testing.assert_frame_equal(raw, before)


# --- extract_dublin_district ---

@pytest.mark.parametrize(
    ("address", "expected"),
    [
        ("9 Riverwood Grove, Castleknock, Dublin 15", "Dublin 15"),
        ("8 Wellview Avenue, Blanchardstown, DUBLIN15", "Dublin 15"),
        ("7 Carlton Mews, Shelbourne Avenue, DUBLIN  4", "Dublin 4"),
        ("12 Willington Lawn, Templeogue, Dublin 6W", "Dublin 6W"),
        ("4 Wainsfort Manor Green, Terenure, Dublin 6 W", "Dublin 6W"),
        ("16 Westfield Road, Harolds Cross, Dublin6w", "Dublin 6W"),
        ("19 Woodstown Place, Knocklyon, Dubin 16", "Dublin 16"),
        ("23 Brighton Wood, Foxrock, Dubln 18", "Dublin 18"),
        ("4 Garran Llewellyn, Rath Fearnain, Baile Atha Cliath 16", "Dublin 16"),
        ("12 Glencarrig Court, Dublin9.", "Dublin 9"),
        ("72 castlecurragh park, mulhuddard, d 15", "Dublin 15"),
        ("29 Mercers Road, Cherrywood, D18", "Dublin 18"),
        ("37 The Courtyard, Terenure D6W", "Dublin 6W"),
    ],
)
def test_extract_dublin_district_finds_real_districts(address: str, expected: str) -> None:
    result = extract_dublin_district(pd.Series([address]))

    assert result.iloc[0] == expected


@pytest.mark.parametrize(
    "address",
    [
        "UNIT 17, BLOCK D3, SANTRY CROSS",  # block letter, not at the end
        "Apart 23 Block D1",  # block letter at the end
        "37 Wexford Street, Dublin 23",  # not a real district
        "8 Cremore Dr, Glasnevin, Dublin 91",  # not a real district
        "D15 Business Park, Lucan",  # short form not at the end
        "20 Applewood Ave East, Swords, Dublin",  # no number
        "12 Dublin Road, Naas",  # 'Dublin' without a number
    ],
)
def test_extract_dublin_district_rejects_non_districts(address: str) -> None:
    result = extract_dublin_district(pd.Series([address]))

    assert pd.isna(result.iloc[0])


def test_extract_dublin_district_handles_missing_address() -> None:
    result = extract_dublin_district(pd.Series([None], dtype="str"))

    assert pd.isna(result.iloc[0])


# --- tidy_place / extract_place ---

def test_tidy_place_removes_accents_dots_apostrophes_and_spaces() -> None:
    assert tidy_place("  DÚN   LAOGHAIRE ") == "Dun Laoghaire"
    assert tidy_place("St. Margaret's") == "St Margarets"


@pytest.mark.parametrize(
    ("address", "county", "expected"),
    [
        ("376 Casteltown, Leixlip, Kildare", "Kildare", "Leixlip"),
        ("8 Griffith St, ARKLOW, CO WICKLOW", "Wicklow", "Arklow"),
        ("8 Griffith St, Arklow, Co. Wicklow", "Wicklow", "Arklow"),
        ("Knockdown, Athea, County Limerick", "Limerick", "Athea"),
        ("1 Main St, Mallow Co Cork", "Cork", "Mallow"),
        ("2 The Green, Navan Meath", "Meath", "Navan"),
        # Only one county label is dropped: the remaining 'Wexford' is the town
        ("20 Bride St Upper, Wexford, Wexford", "Wexford", "Wexford"),
        ("38 Foxdene Green, Lucan Dublin, Dublin", "Dublin", "Lucan"),
        ("Loch Gowna, County Cavan", "Cavan", "Loch Gowna"),
        ("Main Street, Kildare", "Kildare", "Main Street"),
        ("Kildare", "Kildare", "Kildare"),  # a single part is never dropped
    ],
)
def test_extract_place(address: str, county: str, expected: str) -> None:
    result = extract_place(pd.Series([address]), pd.Series([county]))

    assert result.iloc[0] == expected


# --- is_road_like ---

def test_is_road_like_matches_street_words_and_digits() -> None:
    places = pd.Series(["Dublin Rd", "Headford Road", "Main St", "20 Bride Street", "Apt A"])

    assert is_road_like(places).tolist() == [True, True, True, True, True]


def test_is_road_like_whole_words_only() -> None:
    # 'St' as the first word means Saint; 'rd', 'park', 'hill' inside words don't count
    places = pd.Series(
        ["St Margarets", "Stradbally", "Ardee", "Parkwest", "Churchtown", "Hillsborough"]
    )

    assert is_road_like(places).tolist() == [False] * 6


def test_is_road_like_missing_is_false() -> None:
    assert not is_road_like(pd.Series([None], dtype="str")).iloc[0]


# --- to_area ---

def area_of(rows: list[tuple[str, str]], min_count: int = 1) -> pd.DataFrame:
    """Run to_area on (address, county) pairs."""
    addresses = pd.Series([a for a, _ in rows], dtype="str")
    counties = pd.Series([c for _, c in rows], dtype="str")
    return to_area(addresses, counties, min_count=min_count)


def test_to_area_types_and_labels() -> None:
    result = area_of([
        ("9 Riverwood Grove, Castleknock, Dublin 15", "Dublin"),
        ("5 Esker Lawns, Lucan, Co Dublin", "Dublin"),
        ("15 Deanwood Avenue, Togher, Cork", "Cork"),
        ("40 Fair Hill, Cork", "Cork"),
        ("78 Gort Na Coiribe, Headford Rd, Galway", "Galway"),
        ("9 Ashlawn, Letterkenny, Co. Donegal", "Donegal"),
        ("Main Street, Co Cork", "Cork"),  # rural Cork street, not the city
        ("56 Dun Darrach, Dublin Road, Longford", "Longford"),
    ])

    assert result["area"].tolist()[:6] == [
        "Dublin 15", "Lucan", "Togher", "Cork City", "Galway City", "Letterkenny",
    ]
    assert result["area"].isna().tolist()[6:] == [True, True]
    assert result["area_type"].tolist() == [
        "Dublin district", "Dublin suburb", "Town", "City", "City", "Town", "Unknown", "Unknown",
    ]
    assert result["area_label"].tolist()[:6] == [
        "Dublin 15", "Lucan, Co. Dublin", "Togher, Co. Cork", "Cork City", "Galway City",
        "Letterkenny, Co. Donegal",
    ]
    assert result["area_label"].isna().tolist()[6:] == [True, True]


def test_to_area_city_name_only() -> None:
    result = area_of([
        ("18 Leitrim St, Cork, Cork", "Cork"),
        ("1 The Crescent, Limerick City", "Limerick"),
        ("73 Slievekeale Rd, Waterford, Waterford", "Waterford"),
    ])

    assert result["area"].tolist() == ["Cork City", "Limerick City", "Waterford City"]


def test_to_area_same_name_in_two_counties_gets_two_labels() -> None:
    result = area_of([
        ("26 Glenvar Park, Blackrock, Dublin", "Dublin"),
        ("3 Castle Road, Blackrock, Co Cork", "Cork"),
    ])

    assert result["area"].tolist() == ["Blackrock", "Blackrock"]
    assert result["area_type"].tolist() == ["Dublin suburb", "Town"]
    assert result["area_label"].tolist() == ["Blackrock, Co. Dublin", "Blackrock, Co. Cork"]


def test_to_area_min_count_is_per_county() -> None:
    # Two Blackrock sales in Dublin, one in Louth: with min_count=2 only Dublin's count
    result = area_of(
        [
            ("1 A Park, Blackrock, Dublin", "Dublin"),
            ("2 A Park, Blackrock, Dublin", "Dublin"),
            ("3 Main St, Blackrock, Co Louth", "Louth"),
        ],
        min_count=2,
    )

    assert result["area_type"].tolist() == ["Dublin suburb", "Dublin suburb", "Unknown"]


def test_to_area_rejects_invalid_district_and_bare_county_name() -> None:
    result = area_of([
        ("37 Wexford Street, Dublin 23", "Dublin"),  # fake district, digit -> Unknown
        ("12 Some Place, Dublin, Dublin", "Dublin"),  # 'Dublin' is not a suburb
        ("Rathbeg, Meath, Meath", "Meath"),  # no town called Meath
        ("Ballydineen, Knockalough, Clare", "Clare"),  # fine at min_count=1
    ])

    assert result["area_type"].tolist() == ["Unknown", "Unknown", "Unknown", "Town"]


# --- to_routing_key ---

def test_to_routing_key() -> None:
    eircodes = pd.Series(["d15 x2y3", "D6WAB12", "A92 F2K4", None], dtype="str")

    result = to_routing_key(eircodes)

    assert result.tolist()[:3] == ["D15", "D6W", "A92"]
    assert pd.isna(result.iloc[3])


def test_clean_ppr_adds_area_columns() -> None:
    raw = make_raw([
        {"address": "9 Riverwood Grove, Castleknock, Dublin 15", "county": "Dublin",
         "eircode": "D15 X2Y3"},
        {"address": "376 Casteltown, Leixlip, Kildare", "county": "Kildare"},
    ])

    df = clean_ppr(raw, min_area_count=1)

    assert df["area"].tolist() == ["Dublin 15", "Leixlip"]
    assert df["area_type"].tolist() == ["Dublin district", "Town"]
    assert df["area_label"].tolist() == ["Dublin 15", "Leixlip, Co. Kildare"]
    assert df["routing_key"].iloc[0] == "D15"
    assert pd.isna(df["routing_key"].iloc[1])
