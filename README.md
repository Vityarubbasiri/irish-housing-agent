# Irish Housing Market Agent

Analysis of 814,413 Irish residential property sales (2010–2026) from the Property Price Register. It is the foundation for a price model and an AI agent that will answer questions about Irish property prices.

Status: data cleaning and exploratory analysis are done. The price model, agent and web app are next (see [Roadmap](#roadmap)).

## Key findings so far

All figures are median sale prices including VAT. They use only the sales that pass the cleaning checks below (see `is_model_eligible`). Source notebook: [notebooks/02_findings.ipynb](notebooks/02_findings.ipynb).

1. The national median bottomed at €150,000 in 2013. It is €397,500 in 2026 (Jan–Oct, provisional).

![National median price by year](figures/01_national_price_trend.png)

2. The Dublin premium over the rest of Ireland fell from 118% (2014) to 43% (2026, provisional). Prices outside Dublin have been catching up.

![Dublin vs rest of Ireland median price](figures/02_dublin_vs_rest.png)

3. Since 2013, Laois grew fastest (+296%). Dublin grew least in percentage terms (+111%) but joint-most in euros (+€262k, level with Meath).

![Median price growth by county since 2013](figures/03_county_growth.png)

## The data

The [Property Price Register](https://www.propertypriceregister.ie) (PPR) is published by the Property Services Regulatory Authority. It records every residential property sale in Ireland since 1 January 2010.

- **814,413 sales**, 1 Jan 2010 – 23 Oct 2026
- 9 columns, all stored as text: sale date, address, county, Eircode, price, not-full-market-price flag, VAT-exclusive flag, description (new / second-hand), size description
- Eircode is present on only 31% of rows and property size on only 6.5%
- There are no bedroom, floor-area or house/apartment fields

## Data cleaning

The register is a legal record, not an analysis-ready dataset. I explored it in [notebooks/01_explore_ppr.ipynb](notebooks/01_explore_ppr.ipynb), then turned each decision into a tested function in [src/housing/clean.py](src/housing/clean.py).

**Principle:** apart from exact duplicates, no row is deleted. Problem rows are flagged and then excluded from analysis and modelling through one column, `is_model_eligible`.

| Problem | How it's handled | Rows |
|---|---|---|
| Exact duplicate rows | Removed (first copy kept) | 1,092 removed |
| Near-duplicates (same date, address and price; another field differs) | Flagged `is_possible_duplicate` | 171 |
| Sales not at full market value (the register's own flag, e.g. family transfers) | Kept as a boolean, excluded | 41,251 |
| Partial or share sales (very low prices) | Flagged `is_low_price_suspect` (price incl. VAT < €20,000), excluded | 4,704 |
| Bulk sales: several homes sold under one price | Flagged `is_bulk_suspect`: price incl. VAT > €5M, or address patterns like "units", "& others", "1-150". Each pattern was checked on real data to avoid flagging single homes | 2,253 |
| Prices recorded excluding VAT | 13.5% VAT added to get `price_incl_vat` | 143,526 adjusted |
| New homes recorded with no VAT (unusually cheap) | Flagged `is_new_no_vat`, excluded | 2,377 |
| Category labels in English and Irish | Mapped to `property_type` = New / Second-Hand, including one row with broken encoding | 49 Irish-language rows |
| Text dates (dd/mm/yyyy) and prices ("€343,000.00") | Parsed to proper date and number types | all |
| No clean location below county level | `area` taken from the free-text address: Dublin postal districts (with typos and Irish spellings handled), Dublin suburbs, towns, and the cities of Cork, Galway, Limerick and Waterford. A place must have at least 50 sales to count as an area | 87% of rows get one of 1,246 areas |

**Result:** 813,321 rows, of which **764,476 (94%)** are eligible for analysis and modelling.

## Project structure

```
data/
  raw/            PPR-ALL.csv, the original download (never modified, not committed)
  processed/      housing.duckdb, the cleaned sales table (not committed)
figures/          Charts used in this README
notebooks/
  01_explore_ppr.ipynb   Data exploration and notes behind the cleaning rules
  02_findings.ipynb      Key findings and charts
src/housing/
  ingest.py       Load the raw CSV with the correct encoding
  clean.py        All cleaning, flagging and area extraction
  build_db.py     Build the DuckDB database; load_sales() reads it back
tests/            pytest tests for ingest, cleaning and database build
```

## How to run it

Requires Python 3.12. The commands below are for Windows PowerShell.

```powershell
# 1. Set up the environment
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev,notebooks]"

# 2. Get the data: download the full register (PPR-ALL.zip) from
#    https://www.propertypriceregister.ie and extract PPR-ALL.csv into data/raw/

# 3. Build the cleaned database (data/processed/housing.duckdb)
python -m housing.build_db

# 4. Run the tests (they use small hand-made tables, not the full file)
pytest
```

Then open the notebooks with `jupyter notebook`, or load the cleaned data in Python:

```python
from housing.build_db import load_sales
sales = load_sales()
```

## Limitations

- **Medians only.** The findings compare median prices. Changes in the mix of homes sold (size, type, location) are not controlled for.
- **No size or bedroom data.** The register has no bedroom count or floor area, and its size field covers only 6.5% of rows. Price per m² can't be calculated.
- **VAT rate is approximate.** Since 8 October 2025, new apartments have 9% VAT, but the register doesn't separate houses from apartments, so 13.5% is used for all VAT-exclusive prices.
- **Areas are not official boundaries.** Suburbs and towns come from address text, not from a geographic boundary dataset. 13% of sales have no area.
- **Areas follow county lines.** Place names shared across counties (e.g. Blackrock in Dublin, Cork and Louth) are kept apart with `area_label`, but a town that crosses a county border (e.g. Drogheda) appears as two separate areas.
- **Recent months are undercounted.** Sales are added to the register with a delay, so the latest months are incomplete and 2026 figures are provisional.

## Roadmap

1. **Price model:** predict sale price from date, location and property type with scikit-learn or LightGBM. Train/test splits will be by time, never random.
2. **AI agent:** an LLM agent that answers questions about Irish property prices by querying the cleaned data, not by guessing.
3. **Web app:** a Streamlit app for the findings, the model and the agent.

## How I built this

I built this project with Claude Code, which helped with scaffolding, code and tests. The analysis, the cleaning decisions (each one checked against the real data) and the evaluation of results are my own.

## Data source

Data: Property Price Register, Property Services Regulatory Authority (PSRA). This project is not affiliated with the PSRA.
