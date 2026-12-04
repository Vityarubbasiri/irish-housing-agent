"""Clean the raw PPR data, following the cleaning rules in CLAUDE.md."""

import re
import unicodedata

import pandas as pd

# Columns that together identify the "same sale" for near-duplicate checks
NEAR_DUPLICATE_KEY = ["sale_date", "address", "price"]

YES_NO = {"Yes": True, "No": False}

VAT_RATE = 0.135
BULK_PRICE_THRESHOLD = 5_000_000
LOW_PRICE_THRESHOLD = 20_000

# Bulk keywords (rule 6). Singular "apartment"/"apt"/"block", plus "apartments",
# "apts" and "folio", are deliberately excluded: on the real data they mostly
# match ordinary single homes.
BULK_KEYWORDS = r"(?i)\bblocks\b|\bunits\b|(?:&|\band)\s*others\b"
NUMBER_RANGE = r"\b(?P<start>\d+)\s*-\s*(?P<end>\d+)\b"
# A single home at the start of the address, e.g. "Apt 9, ..." or "Apartment no. 7, ..."
SINGLE_HOME_PREFIX = (
    r"(?i)^\s*(?:apt|apartment|flat|unit)\b\.?\s*(?:no\.?\s*|number\s*)?\d+[a-z]?\b(?!\s*-)"
)
MIN_BULK_RANGE_SPAN = 2  # end - start >= 2 means the range covers 3+ numbers

# --- Area (rule 10) ---
VALID_DUBLIN_DISTRICTS = {str(n) for n in [*range(1, 19), 20, 22, 24]} | {"6W"}
# "Dublin 15", "Dublin15", "Dublin 6 W", typos, and Irish "Baile Atha Cliath 16"
DUBLIN_DISTRICT_LONG = re.compile(
    r"\b(?:dublin|dubin|dubln|dubliin|baile\s+atha\s+cliath)\s*\.?\s*(\d{1,2})\s*(w)?\b",
    re.IGNORECASE,
)
# Short "D15" / "d 15" — only accepted at the very end, and never as "Block D1"
DUBLIN_DISTRICT_SHORT = re.compile(r"(?<!block)[\s,]d\s?(\d{1,2})\s*(w)?\W*$", re.IGNORECASE)
CITY_COUNTIES = {"Cork", "Galway", "Limerick", "Waterford"}
# Counties with no town of the same name: e.g. "Meath" left over is not a place
COUNTIES_WITHOUT_SAME_NAME_TOWN = {
    "Dublin", "Meath", "Kerry", "Clare", "Mayo", "Laois", "Offaly", "Westmeath",
}
# Whole words that mark a street rather than a town. "St" is handled separately:
# it means Street only when it is not the first word ("Main St" vs "St Margarets").
ROAD_WORDS = (
    "road|rd|street|avenue|ave|lane|park|drive|grove|close|court|crescent|lawn|lawns|"
    "heights|view|manor|wood|woods|green|square|sq|terrace|tce|hill|way|estate|meadows|"
    "apartment|apt|block|unit|flat"
)
ROAD_LIKE = re.compile(rf"\b(?:{ROAD_WORDS})\b|(?<=\s)st\b|\d", re.IGNORECASE)
MIN_AREA_COUNT = 50


def parse_sale_date(dates: pd.Series) -> pd.Series:
    """Convert dd/mm/yyyy text (Irish, day-first) to datetime. Raises on bad dates."""
    parsed = pd.to_datetime(dates, format="%d/%m/%Y", errors="coerce")
    bad = dates[parsed.isna()]
    if not bad.empty:
        raise ValueError(f"Could not parse {len(bad)} sale dates, e.g. {bad.iloc[0]!r}")
    return parsed


def parse_price(prices: pd.Series) -> pd.Series:
    """Convert text like '€343,000.00' to float. Raises on bad prices."""
    stripped = prices.str.replace("€", "", regex=False).str.replace(",", "", regex=False)
    parsed = pd.to_numeric(stripped, errors="coerce").astype(float)
    bad = prices[parsed.isna()]
    if not bad.empty:
        raise ValueError(f"Could not parse {len(bad)} prices, e.g. {bad.iloc[0]!r}")
    return parsed


def drop_exact_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove rows identical in every column, keeping the first (rule 2)."""
    return df.drop_duplicates(keep="first")


def flag_possible_duplicates(df: pd.DataFrame) -> pd.Series:
    """Flag every row sharing date + address + price with another row (rule 3).

    Run after drop_exact_duplicates, so flagged rows differ in some other column.
    """
    return df.duplicated(subset=NEAR_DUPLICATE_KEY, keep=False)


def to_property_type(descriptions: pd.Series) -> pd.Series:
    """Map Description of Property to 'New' / 'Second-Hand', incl. Irish versions (rule 4).

    Anything containing 'Nua' is New (covers the broken-encoding row).
    Raises on descriptions that match neither.
    """
    is_new = descriptions.str.startswith("New") | descriptions.str.contains("Nua", regex=False)
    is_second_hand = descriptions.str.startswith("Second-Hand") | descriptions.str.contains(
        "Atháimhe", regex=False
    )

    property_type = pd.Series(pd.NA, index=descriptions.index, dtype="object")
    property_type[is_new.fillna(False)] = "New"
    property_type[is_second_hand.fillna(False)] = "Second-Hand"

    unknown = descriptions[property_type.isna()]
    if not unknown.empty:
        raise ValueError(
            f"{len(unknown)} descriptions are neither New nor Second-Hand, "
            f"e.g. {unknown.iloc[0]!r}"
        )
    return property_type.astype("str")


def yes_no_to_bool(values: pd.Series) -> pd.Series:
    """Convert 'Yes' / 'No' text to True / False. Raises on any other value."""
    unexpected = values[~values.isin(YES_NO.keys())]
    if not unexpected.empty:
        raise ValueError(
            f"{len(unexpected)} values are not 'Yes'/'No', e.g. {unexpected.iloc[0]!r}"
        )
    return values.map(YES_NO).astype(bool)


def flag_new_no_vat(property_type: pd.Series, vat_exclusive: pd.Series) -> pd.Series:
    """Flag New properties whose price is not VAT-exclusive (rule 5)."""
    return (property_type == "New") & ~vat_exclusive


def add_vat(price: pd.Series, vat_exclusive: pd.Series) -> pd.Series:
    """Return price including VAT: add 13.5% where vat_exclusive, else unchanged (rule 5)."""
    return price.where(~vat_exclusive, price * (1 + VAT_RATE)).round(2)


def has_bulk_unit_range(addresses: pd.Series) -> pd.Series:
    """True where the address has a number range covering 3+ numbers (e.g. '1-150').

    Ignored when the address starts with a single 'Apt/Apartment/Flat/Unit N',
    since that is one home in a building with a ranged street number.
    """
    ranges = addresses.str.extractall(NUMBER_RANGE).astype(int)
    is_wide = (ranges["end"] - ranges["start"]) >= MIN_BULK_RANGE_SPAN
    has_wide_range = is_wide.groupby(level=0).any().reindex(addresses.index, fill_value=False)
    is_single_home = addresses.str.contains(SINGLE_HOME_PREFIX, regex=True, na=False)
    return has_wide_range & ~is_single_home


def flag_bulk_suspect(price: pd.Series, addresses: pd.Series) -> pd.Series:
    """Flag likely bulk sales: price > €5m or a bulk pattern in the address (rule 6).

    clean_ppr passes price_incl_vat as the price.
    """
    has_keyword = addresses.str.contains(BULK_KEYWORDS, regex=True, na=False)
    return (price > BULK_PRICE_THRESHOLD) | has_keyword | has_bulk_unit_range(addresses)


def flag_low_price_suspect(price: pd.Series) -> pd.Series:
    """Flag prices below €20,000 (rule 7). clean_ppr passes price_incl_vat as the price."""
    return price < LOW_PRICE_THRESHOLD


def flag_model_eligible(df: pd.DataFrame) -> pd.Series:
    """True where none of the exclusion flags are set (rule 9)."""
    excluded = (
        df["not_full_market_price"]
        | df["is_bulk_suspect"]
        | df["is_low_price_suspect"]
        | df["is_new_no_vat"]
    )
    return ~excluded


def _district_from_match(match: re.Match | None) -> str | None:
    """Turn a district regex match into 'Dublin 15' / 'Dublin 6W', or None if not real."""
    if match is None:
        return None
    district = str(int(match.group(1))) + (match.group(2) or "").upper()
    return f"Dublin {district}" if district in VALID_DUBLIN_DISTRICTS else None


def extract_dublin_district(addresses: pd.Series) -> pd.Series:
    """Return the Dublin postal district ('Dublin 15', 'Dublin 6W') in each address, else None.

    Accepts 'Dublin 15', 'Dublin15', 'Dublin 6 W', the typos 'Dubin'/'Dubln'/'Dubliin',
    Irish 'Baile Atha Cliath 16', and short 'D15' only at the very end of the address.
    Only real districts (1–18, 20, 22, 24, 6W) are kept. Uses the last match.
    """
    def find(address: str) -> str | None:
        if not isinstance(address, str):
            return None
        long_matches = list(DUBLIN_DISTRICT_LONG.finditer(address))
        if long_matches:
            return _district_from_match(long_matches[-1])
        return _district_from_match(DUBLIN_DISTRICT_SHORT.search(address))

    return pd.Series([find(a) for a in addresses], index=addresses.index, dtype="str")


def tidy_place(text: str) -> str:
    """Tidy a place name: drop accents, dots and apostrophes, squash spaces, capitalise words."""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"[.'\"’]", "", text)
    return " ".join(word.capitalize() for word in text.split())


def _is_county_label(part: str, county: str) -> bool:
    """True if part is 'Kildare', 'Co Kildare', 'County Kildare' or 'CoKildare' for that county."""
    lowered, county = part.lower(), county.lower()
    return lowered == county or re.sub(r"^(?:county|co)\s*", "", lowered) == county


def extract_place(addresses: pd.Series, counties: pd.Series) -> pd.Series:
    """Return the place at the end of each address, tidied (e.g. 'Leixlip').

    Drops one trailing county label ('Kildare', 'Co Kildare', 'County Kildare'), then
    takes the last remaining comma part and removes a county name glued onto its end
    ('Mallow Co Cork' -> 'Mallow'). Returns None for an empty address.
    """
    def find(address: str, county: str) -> str | None:
        if not isinstance(address, str):
            return None
        parts = [tidy_place(p) for p in address.split(",")]
        parts = [p for p in parts if p]
        if not parts:
            return None
        if len(parts) > 1 and _is_county_label(parts[-1], county):
            parts.pop()
        glued = re.compile(rf"\s+(?:(?:county|co)\s*)?{re.escape(county)}$", re.IGNORECASE)
        return glued.sub("", parts[-1]) or parts[-1]

    places = [find(a, c) for a, c in zip(addresses, counties)]
    return pd.Series(places, index=addresses.index, dtype="str")


def is_road_like(places: pd.Series) -> pd.Series:
    """True where the place looks like a street, not a town: a street word or a digit.

    Whole words only. 'St' counts only when it is not the first word, so
    'Main St' is road-like but 'St Margarets' is not.
    """
    return places.str.contains(ROAD_LIKE, na=False)


def _ends_with_co_label(addresses: pd.Series, counties: pd.Series) -> pd.Series:
    """True where the address ends with 'Co X' / 'County X' (the county, not the city)."""
    return pd.Series(
        [
            isinstance(a, str)
            and re.search(rf"\b(?:county|co)\.?\s*{re.escape(c)}\W*$", a, re.IGNORECASE) is not None
            for a, c in zip(addresses, counties)
        ],
        index=addresses.index,
    )


def to_area(
    addresses: pd.Series, counties: pd.Series, min_count: int = MIN_AREA_COUNT
) -> pd.DataFrame:
    """Return area, area_type and area_label for each address (rule 10).

    - Dublin with a real postal district -> 'Dublin 15', 'Dublin district'.
    - Cork/Galway/Limerick/Waterford where the place is the city name, or road-like
      and the address does not end in 'Co X' -> 'Cork City', 'City'.
    - Otherwise a place that is not road-like and has at least min_count sales in
      the same county -> 'Dublin suburb' (Dublin) or 'Town'.
    - Anything else -> area None, 'Unknown'.
    area_label is unique across counties: 'Dublin 15', 'Cork City', 'Blackrock, Co. Dublin'.
    """
    is_dublin = counties == "Dublin"
    district = extract_dublin_district(addresses.where(is_dublin))
    place = extract_place(addresses, counties)
    road_like = is_road_like(place)

    place_lower = place.str.lower()
    county_lower = counties.str.lower()
    is_city_county = counties.isin(CITY_COUNTIES)
    names_city = (place_lower == county_lower) | (place_lower == county_lower + " city")
    is_city = (
        district.isna()
        & is_city_county
        & (names_city | (road_like & ~_ends_with_co_label(addresses, counties)))
    )

    place_count = place.groupby([counties, place]).transform("size")
    is_county_name_only = (place_lower == county_lower) & counties.isin(
        COUNTIES_WITHOUT_SAME_NAME_TOWN
    )
    is_place = (
        district.isna() & ~is_city & place.notna() & ~road_like
        & ~is_county_name_only & (place_count >= min_count)
    )

    area = pd.Series(None, index=addresses.index, dtype="str")
    area_type = pd.Series("Unknown", index=addresses.index, dtype="str")
    area_label = pd.Series(None, index=addresses.index, dtype="str")

    has_district = district.notna()
    area[has_district] = district[has_district]
    area_type[has_district] = "Dublin district"
    area_label[has_district] = district[has_district]

    city = counties[is_city] + " City"
    area[is_city] = city
    area_type[is_city] = "City"
    area_label[is_city] = city

    area[is_place] = place[is_place]
    area_type[is_place & is_dublin] = "Dublin suburb"
    area_type[is_place & ~is_dublin] = "Town"
    area_label[is_place] = place[is_place] + ", Co. " + counties[is_place]

    return pd.DataFrame({"area": area, "area_type": area_type, "area_label": area_label})


def to_routing_key(eircodes: pd.Series) -> pd.Series:
    """Return the Eircode routing key (first 3 characters, upper case), or None if missing."""
    return eircodes.str.upper().str.replace(r"\s", "", regex=True).str[:3]


def clean_ppr(raw: pd.DataFrame, min_area_count: int = MIN_AREA_COUNT) -> pd.DataFrame:
    """Return a cleaned copy of the DataFrame from load_raw_ppr() (rules 1–10).

    Removes exact duplicates, parses dates and prices, adds property_type,
    converts Yes/No columns to booleans, adds price_incl_vat, the is_* flags,
    and area / area_type / area_label / routing_key. Flagged rows are kept.
    min_area_count is the minimum sales a place needs (per county) to count as an area.
    The input DataFrame is not changed.
    """
    df = drop_exact_duplicates(raw.copy())
    df["is_possible_duplicate"] = flag_possible_duplicates(df)

    df["sale_date"] = parse_sale_date(df["sale_date"])
    df["price"] = parse_price(df["price"])
    df["property_type"] = to_property_type(df["description"])
    df["not_full_market_price"] = yes_no_to_bool(df["not_full_market_price"])
    df["vat_exclusive"] = yes_no_to_bool(df["vat_exclusive"])

    df["is_new_no_vat"] = flag_new_no_vat(df["property_type"], df["vat_exclusive"])
    df["price_incl_vat"] = add_vat(df["price"], df["vat_exclusive"])
    df["is_bulk_suspect"] = flag_bulk_suspect(df["price_incl_vat"], df["address"])
    df["is_low_price_suspect"] = flag_low_price_suspect(df["price_incl_vat"])
    df["is_model_eligible"] = flag_model_eligible(df)

    areas = to_area(df["address"], df["county"], min_count=min_area_count)
    df[["area", "area_type", "area_label"]] = areas
    df["routing_key"] = to_routing_key(df["eircode"])

    return df.reset_index(drop=True)
