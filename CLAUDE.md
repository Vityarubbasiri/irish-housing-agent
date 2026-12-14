# Irish Housing Market Agent

## Project goal
A portfolio project: analyse Ireland's Property Price Register (PPR), build a price model,
and an LLM agent that answers questions about Irish property prices using the data.
Audience: recruiters and hiring managers for data scientist roles in Ireland.

## Tech stack
- Python 3.12, virtual environment in `.venv` (Windows, PowerShell)
- pandas, duckdb, matplotlib, jupyter, pytest
- scikit-learn (optional group "model" in pyproject.toml)
- Later: LightGBM (only after the linear model works), Streamlit

## Project structure
- `data/raw/PPR-ALL.csv` — original download. NEVER modify or overwrite.
- `data/processed/` — cleaned outputs (gitignored)
- `notebooks/` — exploration only. `01_explore_ppr.ipynb` contains my findings (54 notes).
- `src/housing/` — reusable, tested code (ingest, clean, features, model, agent)
- `tests/` — pytest tests

## Data facts (from my exploration)
- Encoding: `cp1252`. Load with `low_memory=False`.
- 814,413 rows, 9 columns, all text. Sales from 1 Jan 2010 to 23 Oct 2026.
- Dates are dd/mm/yyyy (Irish, day-first) — always use format="%d/%m/%Y".
- Price is text like "€343,000.00" — strip € and commas, convert to float.
- Eircode only 31% present; Property Size Description only 6.5% present.

## Cleaning rules (decided — follow these exactly)
1. Rename columns to snake_case (sale_date, address, county, eircode, price, not_full_market_price, vat_exclusive, description, size_description).
2. Remove exact duplicate rows (all original columns identical), keep first. Expect 1,092 removed.
3. Flag (do NOT remove) near-duplicates: same date + address + price but another column differs → `is_possible_duplicate`.
4. Map Description of Property to `property_type` = "New" / "Second-Hand". Irish versions: "Teach/Árasán Cónaithe Atháimhe" = Second-Hand; anything containing "Nua" = New (includes one broken-encoding row).
5. VAT: where vat_exclusive == "Yes", add 13.5% → `price_incl_vat`. Otherwise price_incl_vat = price.
   Do NOT add VAT where property_type == "New" and vat_exclusive == "No" — flag those as `is_new_no_vat` (2,377 rows, odd/cheap).
   (2,387 in the raw file; 10 of those are exact duplicates removed by rule 2.)
6. Flag `is_bulk_suspect`: price_incl_vat > €5,000,000 OR address matches a bulk pattern (case-insensitive, whole words):
   - "blocks" (plural), "units" (plural), "& others" / "and others"
   - a number range covering 3+ numbers (e.g. "1-3", "1-150"), UNLESS the address starts with a single "Apt / Apartment / Flat / Unit + number" (one home in a building with a ranged street number, e.g. "Apartment 9, 1-4 Sussex Street").
   Do NOT use singular "apartment", "apt", "block", nor "apartments", "apts", "folio" — checked on real data, they mostly flag ordinary single homes (development names, block letters, folio-described properties).
7. Flag `is_low_price_suspect`: price_incl_vat < €20,000.
8. Keep `not_full_market_price` as a boolean.
9. Add `is_model_eligible` = not any of: not_full_market_price, is_bulk_suspect, is_low_price_suspect, is_new_no_vat.
   Never delete flagged rows — only exclude them in analysis/modelling.
10. Add `area`, `area_type`, `area_label` (from the address) and `routing_key` (first 3 chars of eircode, upper case, no spaces; null if no eircode):
   - Dublin district: county Dublin and the address contains a real postal district (1–18, 20, 22, 24, 6W).
     Accept "Dublin 15", "Dublin15", "Dublin 6 W", typos "Dubin"/"Dubln"/"Dubliin", Irish "Baile Atha Cliath 16".
     Accept short "D15"/"d 15" only at the very end of the address, never after "Block". Other numbers → no district. area = "Dublin 15".
   - Place = drop ONE trailing county label ("Kildare", "Co Kildare", "Co. Kildare", "County Kildare"), take the last comma part,
     remove a county name glued to its end ("Mallow Co Cork"), and tidy it (no accents/dots/apostrophes, single spaces, Capitalised Words).
   - Road-like place = contains a digit or a whole street word (Road, Rd, Street, Avenue, Park, Lane, Hill, Green, …);
     "St" only when not the first word ("Main St" yes, "St Margarets" no).
   - City: county Cork/Galway/Limerick/Waterford and the place is the city name (or "X City"), or the place is road-like
     and the address does not end in "Co X"/"County X" → area "Cork City" etc.
   - Dublin suburb (Dublin) / Town (elsewhere): place not road-like, with at least 50 sales for that (county, place).
     A place equal to a county with no same-name town (Dublin, Meath, Kerry, Clare, Mayo, Laois, Offaly, Westmeath) is not accepted.
   - Otherwise area_type "Unknown" and area / area_label null.
   - area_label is unique across counties: "Dublin 15", "Cork City", "Blackrock, Co. Dublin", "Blackrock, Co. Cork".

## Modelling decisions (decided — follow these exactly)
Goal: estimate `price_incl_vat` from location (county, area_label), time (sale_date) and property_type,
using only `is_model_eligible` rows of the `sales` table in `data/processed/housing.duckdb`.

1. Time split (never random). Train on years before the test year, test on one full year:
   - Tuning split: train up to end of 2022, check on 2023. Choose ALL model settings here (trend window, Ridge alpha, …).
   - Practice split: train up to end of 2023, test on 2024. Compare models here with the settings already chosen — don't tune on it.
   - Final test: train up to end of 2024, test on 2025. Run ONCE at the end; never tune against it.
   - Bonus check (optional): 2026 (Jan–Oct only, and late-registered sales are still arriving).
2. Baseline to beat = "last year's median": predict each sale with the median price_incl_vat of the
   final training year, taking the first group below with at least 30 sales:
   area_label + property_type → area_label → county + property_type → county → national median.
   (This also covers sales with no area_label and areas not seen in training.)
   Known weakness: it ignores price growth, so in a rising market it predicts too low.
3. Error measures (overall, and by area_type and property_type):
   - Main: median absolute % error = middle value of |predicted − actual| / actual.
   - Share of predictions within ±10% and within ±20% of the actual price.
   - Bias: median signed % error, (predicted − actual) / actual, to show whether we guess too high or too low.
   - Not RMSE / R² as headline numbers — prices are skewed, so a few very expensive sales dominate them.
4. Linear model first: Ridge on log(price_incl_vat) with area, property_type and a time trend.
   Why: tree models (e.g. LightGBM) cannot extend a trend beyond the training years, so they would predict
   the test year at the last training year's price level. A linear time trend can extrapolate, and it is easy to explain.
   Try LightGBM only afterwards, as a comparison.
   - Trend window: train only on the last 2, 3 or 5 years before the test year (chosen on the tuning split).
     Checked on 2016–2024: a 2–3 year straight-line trend missed the next year's national median by ~3–4% on average;
     all years since 2010 missed by ~17% (the 2010–2013 crash drags the trend down).
   - Time = years since the start of the window (fractions for months), one national trend.
   - One-hot layers: property_type, county, county × property_type, area_label, area_label × property_type.
     Ridge pulls small groups towards zero = towards the broader layer, so rare areas shrink towards their county.
     Missing or unseen area → area layers off → county + property_type price.
   - Ridge alpha chosen from {1, 3, 10, 30, 100, 300} on the tuning split. Prediction = exp(predicted log price) (a median).
5. Picking the final model (decided in advance, before scoring the candidates on 2024):
   - Candidates, simplest first: baseline → Ridge → Ridge + Dublin trend → Ridge + Dublin trend + "no area, Co. X" group.
     Each Ridge candidate's window and alpha are tuned on the tuning split (2023) only.
   - Step 1: take every model within 0.5 percentage points of the lowest median % error on the 2024 practice split.
   - Step 2: among those, pick the smallest absolute bias (|median signed % error|).
   - Step 3: if absolute biases are also within 0.5 percentage points of each other, pick the simpler model.
   - After the pick: no more tuning. Run the 2025 final test once with exactly the chosen model and settings.
   - Result (14 Dec 2026), 2024 practice split, median % error / bias:
     baseline 23.64 / −6.45; Ridge 23.93 / +1.65; + Dublin trend 23.54 / +1.39; + no-area group 23.68 / +1.59.
     Step 1: all four are within 0.5 of 23.54. Step 2: smallest |bias| = + Dublin trend (1.39).
     Step 3: Ridge (1.65) and + no-area group (1.59) are within 0.5 of 1.39 → the simplest of these three wins.
   - **Final model: Ridge (no Dublin trend, no no-area group), window_years=5, alpha=10.**
     For 2025: fit_ridge_model(train up to end of 2024, window_years=5, alpha=10.0).
   - Final 2025 test (run ONCE, 14 Dec 2026; train 2010–2024 = 662,500 sales, Ridge learns from 2020–2024;
     test = 58,394 sales in 2025; 2026 not used). Median % error / within ±10% / within ±20% / bias:
     baseline 23.08 / 24.54 / 44.70 / −7.26; **Ridge 23.06 / 25.14 / 44.78 / +1.84**.
     - Typical error ties the baseline; Ridge removes the baseline's growth bias
       (median prediction €380,897 vs actual €380,000; baseline €340,000).
     - Biggest gain where data is thin (baseline's "area only" step): 25.7% → 16.7% error.
     - As on 2024, Ridge overshoots Dublin districts (+6.8%), Dublin suburbs (+5.7%) and cities (+6.3%).
     - 2025 is now used: don't tune or pick models against it.
   - Known weaknesses / future work:
     - Ridge overshoots Dublin districts by ~8.6% on 2024 (one national trend). The Dublin trend fixed this
       (+1.5%), but its overall gain was within the 0.5-point bands, so the rule didn't select it.
       Revisit on fresh data (complete 2026) — without changing the rule after the fact.
     - The "No area, Co. X" group didn't help (Unknown areas 27.0% → 27.3%): rural homes vary too much
       for location alone to price them.
6. Expect a high typical error (roughly 20–25%): there is no size, bedrooms or condition in the data. Say so openly.

## Coding rules
- Put logic in functions inside `src/housing/`, with type hints and short docstrings.
- Write pytest tests for every cleaning and modelling function (small hand-made DataFrames, not the full file).
- Never use random train/test splits for modelling — always split by time.
- Don't install new packages without asking me first.
- Don't commit data files.

## How to work with me
- I'm learning: work in small steps, one task at a time.
- Before writing code, briefly explain your plan. After, explain what you changed in plain language.
- If anything in my rules looks wrong or unclear, ask instead of guessing.