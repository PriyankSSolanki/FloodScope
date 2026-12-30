# FloodScope

FloodScope is a staged, reproducible benchmark for flood classification from tabular Sentinel-1 VV/VH backscatter and HAND samples. The selected initial source is HydroShare's [Flood Mapping Training Samples from Sentinel-1 and HAND](https://www.hydroshare.org/resource/fb2fb1e511f7456c8379912db441845a/) (CC BY 4.0).

## Current stage

Stages 1 and 2 implement schema-aware loading, validation, deterministic features, and descriptive EDA. The grouped Otsu and Random Forest benchmark and tabular error analysis are also implemented for the local `InHouse_samples/` and `Sen1Flood11_samples/` CSV folders. These are sampled pixel observations, not complete satellite scenes. They contain no spatial coordinates, CRS, raster transform, or complete masks, so this project does not create georeferenced prediction maps from this input.

The initial inspection and current constraints are documented in [INITIAL_DATASET_INSPECTION.md](INITIAL_DATASET_INSPECTION.md). The downloader fetches the complete HydroShare resource into ignored `data/raw/`; raw CSVs and extracted source data are not committed.

## Setup and run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
$env:PYTHONPATH = "src"
python scripts/download_hydroshare.py
$dataset = "data/raw/hydroshare-resource/fb2fb1e511f7456c8379912db441845a/data/contents"
python scripts/profile_dataset.py --root $dataset --output outputs/reports/dataset-profile.json
python scripts/run_eda.py --root $dataset --output outputs/eda
python scripts/run_benchmark.py --root $dataset --config configs/default.json --output outputs
python scripts/run_error_analysis.py --predictions outputs/predictions/test_predictions.csv --benchmark outputs/metrics/benchmark.json --output outputs/analysis
python -m unittest discover -s tests -v
```

The downloader stores the BagIt archive and extracted files beneath ignored `data/raw/`. The loader validates each source's actual schema, numeric finiteness, binary labels, event and chip identifiers, and duplicate rows. Its profile reports class counts, source and group counts, and feature summaries. It fails on unexpected columns so source schema changes are visible.

The EDA command writes class balance, class-conditioned VV/VH/HAND histograms and box plots, a feature correlation heatmap, an IQR outlier summary, and source-specific descriptive statistics. Engineered VV/VH features include the dB difference and the linear power ratio computed as `10 ** ((VV_db - VH_db) / 10)`; raw dB values are not divided.

```powershell
## Implemented stages and next work

Dataset inspection, schema-aware loading, EDA, deterministic features, training-fitted Otsu baselines, validation-selected Random Forest experiments, group-held-out evaluation, and tabular error analysis are implemented. Automated tests cover loading, feature construction, split grouping, model persistence, metrics, and error summaries.

The next extension is raster integration. It requires original Sentinel-1 imagery and complete masks with CRS and transform metadata. Until those spatial inputs are available, FloodScope does not claim to produce georeferenced maps or verified geographic holdouts.

The reported metrics below are calculated from actual model predictions on the held-out groups.

## Initial grouped benchmark results

These are actual predictions from the complete downloadable HydroShare resource (100 sample CSVs, 25,000 pixel rows), not metrics copied from the source description. The split contains 14,250 training rows, 3,000 validation rows, and 7,750 held-out test rows. All rows from an in-house `case_id` or a Sen1Floods11 `chip_id` stay in one partition. Training uses cases 95/96/97 and 35 Sen1 chips; validation uses case 99 and eight chips; test uses case 98 and seven chips. Otsu thresholds and direction are fit from training rows only. Random Forest hyperparameters are selected on validation water-class F1; the test partition is not used for selection.

| Test method | Water IoU | Water F1 | Water precision | Water recall | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Otsu VV | 0.3717 | 0.5419 | 0.7813 | 0.4148 | 0.7195 |
| Otsu VH | 0.3453 | 0.5133 | 0.8396 | 0.3697 | 0.7196 |
| Random Forest A: VV + VH | 0.3794 | 0.5501 | 0.7946 | 0.4206 | 0.7248 |
| Random Forest B: VV + VH + HAND | 0.4813 | 0.6498 | 0.6523 | 0.6474 | 0.7209 |
| Random Forest C: B + engineered VV/VH | 0.4749 | 0.6440 | 0.6356 | 0.6526 | 0.7114 |

The test contains 6,000 rows from in-house case 98 and 1,750 rows from seven held-out Sen1Floods11 chips. On case 98, Model B water F1 is 0.6151; on the held-out Sen1 chips combined, it is 0.7814. Sen1 `country` is `USA` on every observed row, so those scores are chip-held-out and do not establish event-level or geographic generalization. The event and chip counts in this sample are too limited to support broad generalization claims.

Model B had the highest aggregate test water F1 in this run. That is a result for this split and sample snapshot, not evidence that it will generalize to other flood events. Full class metrics, confusion matrices, selected parameters, inference time, and per-group results are in [`outputs/metrics/benchmark.json`](outputs/metrics/benchmark.json).

### EDA and error-analysis figures

![Flooded and non-flooded sample counts](outputs/eda/class_balance.png)

![Feature correlation matrix](outputs/eda/correlation_matrix.png)

![Model C feature importance](outputs/analysis/model_c_feature_importance.png)

![Model C water F1 by held-out group](outputs/analysis/model_c_group_water_f1.png)

The error analysis found 1,160 false positives and 1,077 false negatives among Model C's 7,750 test predictions. These are tabular sample-level errors; no spatial false-positive/false-negative maps are available without coordinates and full masks.
