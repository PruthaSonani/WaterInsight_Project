# Data source and preparation notes

Real publicly reported California water deliveries were used to construct area-month observations. The forecast model also uses each area's own past deliveries (same month last year and the previous 12-month average); a dashboard user supplies these from their own billing or supply records.

| Source | Variables and use |
|---|---|
| California Water Board per-water-system conservation, supply and demand | Actual residential water delivery and served population. Monthly volume converted to litres; divide by days and population for LPCD. |
| California Department of Finance E-5 population and housing estimates | Annual occupied household counts and housing-unit structure shares for original city-matched areas. |
| U.S. Census ACS 2019–2023 B25032 and B25033 | Occupied housing units and occupied population by structure type, aggregated to water service area via block-group overlap. |
| California drinking-water service area boundaries (March 2023), Census TIGER/Line block groups and places | Geography alignment audit. Area-weighted interpolation assumes uniform distribution inside a block group. Not all polygons are verified. Use geospatial estimates only where service-area ACS population is within ±20% of reporting population and household size is plausible (1.5–5.5), with ≥98% boundary coverage. Fallback to original city estimates where alignment is insufficient. |
| NASA POWER monthly weather | Mean temperature, total rainfall (daily mean times calendar days), relative humidity; matched to area and month. |
| California Water Board monthly combined supplier history | Additional historical 2020–2022 experiments; source group and system IDs checked against overlapping 2023+ reports. Not used by the deployed models (archived in the original source project ZIP). |

Housing categories are normalized among individual homes, 2–4-unit multifamily and apartments (5+ units). Mobile home share is not an input. Occupied household counts are approximate, and household-level consumption is estimated from reported aggregate residential deliveries. Existing held-out labels and reported consumption were not removed or altered to raise the score. One clearly suspicious population record (original development Fresno September 2023) was removed from training. The original held-out record with a similar suspicious population was retained.

The supplied geography-corrected clean CSV contains the final inputs and labels. Raw files and geospatial audit tables preserve the relevant source evidence. The previous source project includes expanded cohort and historical research files. They are not needed for the deployed model; the full raw GIS layers and complete GIS pipeline are not included.

## Past-consumption features

`same_month_last_year_lpcd` and `prev12_avg_lpcd` in `datasets/processed/residential_water.csv` come from the same Water Board residential deliveries as the target:

- **Same month last year:** L/person/day of the same area exactly 12 months earlier.
- **Previous 12-month average:** mean L/person/day of the 12 months before the target month, using 12 preceding reports within a 14-month window; both history inputs together require 12 consecutive months.

Only earlier months of the same area are used, so the target month never enters its own inputs (history calculation in notebook 03).

- **Coverage:** the values are blank for months without enough earlier records, mainly 2023, the first year of the source.
- **Excluded fresh area:** CA1510029 never reports June–September, so it has no 12-month average and is excluded from the forecast evaluation.
- **No new source:** no new dataset was added for this version.

## Weather resolution note

NASA POWER monthly values are on a coarse grid of about 0.5° × 0.625°. About 87% of area-months share their weather series with at least one other area, so weather cannot separate nearby coastal and inland areas. Finer gridded sources (PRISM, gridMET) could improve this but were not reachable from the build environment.

## Official source links

- California State Water Resources Control Board: https://data.ca.gov/dataset/urws-conservation-supply-demand
- Per-water-system water deliveries: https://publish.data.ca.gov/dataset/c69ac02b-adfb-459a-bc58-bf69a8b572d2/resource/264c7888-f7eb-42b4-9a19-ceb162f3ae8a/download/clearinghouse_report.csv
- Monthly supplier reports: https://publish.data.ca.gov/dataset/c69ac02b-adfb-459a-bc58-bf69a8b572d2/resource/f4d50112-5fb5-4066-b45c-44696b10a49e/download/monthly_combined_dataset.csv
- California DOF E-5: https://dof.ca.gov/forecasting/demographics/estimates/
- Census B25032/B25033: https://www.census.gov/programs-surveys/acs/data/summary-file.html
- Service area boundaries: https://publish.data.ca.gov/dataset/d7193835-8161-4ff6-bcc3-da894965d53c/resource/918f76a9-e9f0-4bf3-8761-4999a869fb9d/download/sabl_public_230322.zip
- TIGER/Line shapefiles: https://www.census.gov/geographies/mapping-files/time-series/geo/tiger-line-file.html
- NASA POWER: https://power.larc.nasa.gov/docs/services/api/temporal/monthly/

Public data attribution: California Water Board and California Department of Finance; U.S. Census Bureau; NASA POWER Project. Source downloads and processing were performed in December 2026. The original region is California, not India. The model's scores cannot be generalized to an untested country.

**Evaluation note:** the 20 reserved systems are excluded from model fitting, but were previously examined in research. The strict 2026 figures are a reused benchmark; an additional untouched area cohort would be needed for independent generalization claims.
