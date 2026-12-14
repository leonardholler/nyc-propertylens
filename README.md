# NYC PropertyLens

**Do aerial photos of a building help estimate what a New York City condo sells for?**

Final project for COMS W4995 Deep Learning for Computer Vision (Columbia, Fall 2026), by Leonard Holler (lh3391).

PropertyLens estimates the recorded sale price of a Manhattan or Brooklyn condo unit from three inputs:

1. **Layout**: interior square feet, floor, penthouse flag, building height, year built and building size.
2. **Address / location**: coordinates, ZIP code and DOF neighbourhood.
3. **Photos**: a public 12-inch aerial photo of the building (an 80 m building view and a 256 m neighbourhood view), encoded by a frozen ImageNet ResNet-18 or CLIP ViT-B/32.

Every model is evaluated on **buildings it has never seen**. The train, validation and test sets are split by tax block, so no building or block appears in more than one split.

A second, smaller experiment uses a public 535-house benchmark with interior listing photos (Ahmed & Moustafa, 2016) to test whether listing photos help, and how one photo compares with four.

## Results

**Aerial photos of the building do not improve on address and layout. Street-level entrance photos give a small test-set gain that the pre-registered cross-validation does not confirm. Interior photos do help.**

| Model | Test MAE | Test MdAPE | 5-fold CV MAE | CV change from photos [95% CI] |
|---|---:|---:|---:|---|
| GBT, layout + location (no photos) | $472K | 13.6% | $521K | baseline |
| + CLIP photo features | $515K | 14.5% | $541K | +3.8% [+0.4, +7.4] |
| + ResNet-18 photo features | $485K | 14.0% | $529K | +1.5% [-0.9, +4.4] |
| + CLIP photo residual head | $473K | 14.1% | $525K | +0.8% [-0.9, +2.6] |
| + ResNet-18 photo residual head | $467K | 13.3% | $525K | +0.7% [-0.6, +2.0] |

* Test: 2,674 sales in 327 tax blocks the model never saw. CV: 5-fold cross-validation by tax block over all 17,014 sales. Intervals come from 2,000 bootstrap resamples of tax blocks.
* Location matters most: adding it to layout cuts test MAE by 24% (95% CI 18% to 30%).
* CLIP photo features looked 6.6% better on validation, but the gain reversed on test and in cross-validation.
* On the 535-house benchmark, **four CLIP interior photos cut MAE by 8.9%** (95% CI 1.0% to 16.7%). ResNet-18 features of the same photos did not help.

### Street-level entrance photos (pre-registered)

The plan in [`docs/preregistration_street_entrances.md`](docs/preregistration_street_entrances.md) was committed before any street image was downloaded. Mapillary photos facing each building's address cover 47% of sales (58% Manhattan, 29% Brooklyn). Each entrance is scored with 50 fixed CLIP descriptions (canopy, doorman, lobby, facade, condition) plus a luxury-entrance score built only from training buildings.

| Evaluation | No photo | + entrance head | Change [95% CI] |
|---|---:|---:|---|
| 5-fold CV, all sales (primary, pre-registered) | $521K | $521K | 0.0% [-0.5, +0.6] |
| Test blocks, all sales | $472K | $465K | -1.5% [-2.6, -0.5] |
| Test blocks, sales with a photo | $569K | $556K | -2.2% [-4.1, -0.4] |

Awnings and sidewalk canopies get positive weights and trash bags, walk-up doors and ground-floor retail negative ones, but all effects are below 0.7% per standard deviation. In a hand check of 150 photos a doorman was visible once, and the canopy detector reached ROC AUC 0.73, so image coverage and quality limit this test.

The full write-up is in [`report/NYC_PropertyLens_Report.pdf`](report/NYC_PropertyLens_Report.pdf).

![Change in error from adding photos](figures/forest.png)


## Data (all public, rebuilt by the scripts)

| Source | Used for |
|---|---|
| NYC DOF citywide rolling sales, [NYC Open Data `w2pb-icbu`](https://data.cityofnewyork.us/City-Government/NYC-Citywide-Annualized-Calendar-Sales-Update/w2pb-icbu) | recorded sale price and date, unit address, coordinates, building class, year built |
| NYC DOF Property Valuation and Assessment Data, [NYC Open Data `8y4t-faws`](https://data.cityofnewyork.us/City-Government/Property-Valuation-and-Assessment-Data-Tax-Classes/8y4t-faws) | condo **unit** square footage, apartment number, building stories, units per building. Market and assessed values are never downloaded or used. |
| [NYC Planning GeoSearch](https://geosearch.planninglabs.nyc/) | coordinates for the 203 sales without them, and addresses in the demo |
| [NYS ITS orthoimagery](https://orthos.its.ny.gov/arcgis/rest/services/wms/Latest/MapServer) (2022-2025, 12-inch) | aerial photos |
| [Mapillary API v4](https://www.mapillary.com/developer/api-documentation) | street-level entrance photos (openly licensed, CC BY-SA) |
| [Houses Dataset](https://github.com/emanhamed/Houses-dataset) (Ahmed & Moustafa, 2016) | secondary interior-photo benchmark |

The cleaned condo dataset contains **17,014 sales of 3,616 buildings on 2,184 tax blocks** (January 2024 to December 2025). Exclusions, in order: price below $100,000 (6,745 rows); the same price and date recorded for several units on one tax block, i.e. bundled sales (752); unit area outside 250 to 10,000 sq ft (6); non-dwelling unit labels (52); price per sq ft outside $150 to $20,000 (47). The exact counts are written to `data/processed/exclusions.csv`.

## How to run

Python 3.11+ on a laptop CPU is enough (no GPU needed). The full pipeline takes about 1.5 hours, most of it spent downloading and embedding images.

```bash
git clone https://github.com/<your-username>/nyc-propertylens.git
cd nyc-propertylens
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=.

# 1. data
python scripts/01_download_records.py          # DOF sales + unit records (NYC Open Data)
python scripts/01b_download_missing_units.py   # 2027 roll rows for new developments
python scripts/02_build_dataset.py             # join, exclusions, tax-block split
python scripts/03_geocode_and_buildings.py     # GeoSearch for missing coordinates
python scripts/03b_building_attributes.py      # units per building
python scripts/04_download_aerial.py 6         # one NYS orthophoto per building (resumable)

# 2. features and experiments
python scripts/07_aerial_features.py resnet18 clip
python scripts/08_condo_experiment.py          # main experiment -> results/
git clone https://github.com/emanhamed/Houses-dataset.git /tmp/hd && mkdir -p data/houses && cp -r "/tmp/hd/Houses Dataset" data/houses/raw
python scripts/05_houses_features.py && python scripts/06_houses_experiment.py

# 2b. street-level entrance experiment (needs a free Mapillary client token in ~/.mapillary_token)
python scripts/12_entrance_images.py         # geocode addresses, select facing images, download
python scripts/12b_entrance_crop_angles.py   # signed camera-to-address angle for cropping
python scripts/13_entrance_features.py       # CLIP embeddings + 50 description scores
python scripts/14_entrance_experiment.py     # pre-registered evaluation -> results/entrance_*
python scripts/15_entrance_figures.py

# 3. figures and demo
python scripts/09a_dataset_figures.py && python scripts/09b_result_figures.py && python scripts/09c_slide_figures.py && python scripts/09d_pipeline_figure.py
python scripts/10_report_tables.py             # LaTeX tables and numbers for the report
streamlit run app/streamlit_app.py
```

### Demo

The repository ships the cleaned tables, image embeddings and fitted demo model, so after `pip install -r requirements.txt` the demo runs immediately with `PYTHONPATH=. streamlit run app/streamlit_app.py` (aerial crops are downloaded on first use if `data/images/` is empty). It opens two tabs:

* **Value a condo**: type any Manhattan or Brooklyn address, an apartment number and the square footage. The app geocodes the address, downloads the live aerial photo, embeds it with CLIP and shows the estimate with and without the photo, plus visually similar training buildings.
* **Held-out test sales**: pick a recorded sale from the test set (a block the model never saw) and compare the estimate with the actual closing price.

## Repository layout

```
propertylens/        library code (data helpers, aerial download, encoders, models, demo predictor)
scripts/             numbered pipeline steps, run in order
app/                 Streamlit demo
results/             metrics, predictions and the fitted demo models
figures/             figures used in the report and slides
data/processed/      cleaned tables (raw downloads and images are recreated by the scripts)
```

## Limitations

* Photos are aerial and street views of the building, not listing photos of the unit, so every unit in a building shares the same images.
* Mapillary street images are crowd-sourced (2011 to 2026), often dashcam frames, and missing for 53% of sales.
* The orthoimagery is a 2022-2025 mosaic, so some photos were taken after the sale.
* DOF unit square footage is the assessor's figure and can differ from a listing's interior area. Bedrooms and bathrooms are not available.
* Results describe recorded 2024-2025 closing prices in two boroughs; other periods or markets need fresh validation.

## Citation of data and models

Ahmed, E. and Moustafa, M. *House price estimation from visual and textual features.* IJCCI 2016. ·
Radford et al. *Learning transferable visual models from natural language supervision.* ICML 2021 (CLIP); OpenCLIP `ViT-B-32 / laion2b_s34b_b79k`. ·
He et al. *Deep residual learning for image recognition.* CVPR 2016 (ResNet-18, torchvision weights). ·
NYC Department of Finance; NYC Department of City Planning; NYS ITS Geospatial Services.
