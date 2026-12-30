# FloodScope

FloodScope is a reproducible flood classification project with a tabular HydroShare benchmark and a georeferenced Sen1Floods11 raster benchmark. The tabular source is HydroShare's [Flood Mapping Training Samples from Sentinel-1 and HAND](https://www.hydroshare.org/resource/fb2fb1e511f7456c8379912db441845a/) (CC BY 4.0); raster scenes and hand labels come from the official [Sen1Floods11 dataset](https://github.com/cloudtostreet/Sen1Floods11) (CC BY 4.0).

## Current stage

FloodScope includes schema-aware loading, validation, deterministic features, EDA, group-held-out Otsu and Random Forest benchmarks, tabular error analysis, paired GeoTIFF validation, country-held-out raster evaluation, and georeferenced prediction and error products. HydroShare's CSV samples remain tabular observations; the raster maps are made from the separate Sen1Floods11 scene files.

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
python scripts/download_sen1floods11_sample.py
python scripts/run_geospatial_benchmark.py
python -m unittest discover -s tests -v
```

The downloader stores the BagIt archive and extracted files beneath ignored `data/raw/`. The loader validates each source's actual schema, numeric finiteness, binary labels, event and chip identifiers, and duplicate rows. Its profile reports class counts, source and group counts, and feature summaries. It fails on unexpected columns so source schema changes are visible.

The EDA command writes class balance, class-conditioned VV/VH/HAND histograms and box plots, a feature correlation heatmap, an IQR outlier summary, and source-specific descriptive statistics. Engineered VV/VH features include the dB difference and the linear power ratio computed as `10 ** ((VV_db - VH_db) / 10)`; raw dB values are not divided.

```powershell
## Raster benchmark

The downloader uses the official Sen1Floods11 v1.1 split manifests and fetches a reproducible subset of complete S1Hand and LabelHand GeoTIFF pairs. By default, it selects up to four training chips from each of eight training countries, eight validation chips from Paraguay, and eight test chips from the USA. Country groups are disjoint. Training pixels are sampled by class and chip; the validation country selects the Random Forest settings; all valid pixels from test scenes are scored. Otsu thresholds are fit using training scenes only.

The raster model uses VV, VH, their dB difference, and the corresponding linear power ratio. The source S1Hand rasters contain no HAND layer. The tool writes per-scene ground truth, Random Forest prediction, false-positive, false-negative, and confusion-code GeoTIFFs, preserving each source grid's CRS, transform, and dimensions. Label nodata is encoded as 255 in output layers. It also saves scene comparison figures, a fitted model, preprocessing/configuration metadata, and aggregate/per-scene metrics under ignored `outputs/geospatial/`.

The selected chip sample is recorded at `data/raw/sen1floods11/chip_manifest.json`. Raw satellite scenes, labels, and fitted models are intentionally excluded from Git; users can recreate them with the downloader command above.

### Country-held-out raster results

These are actual predictions from the selected official Sen1Floods11 raster chips. The run used 32 training chips, 8 Paraguay validation chips, and 8 USA test chips, with 7,389,373, 2,089,590, and 2,096,843 valid pixels in each partition. The Random Forest fit used 115,876 class-balanced sampled training pixels. The held-out USA results show substantial domain shift: the Random Forest water F1 fell from 0.4608 on Paraguay validation to 0.1978 on USA test scenes.

| Test method | Water IoU | Water F1 | Water precision | Water recall |
| --- | ---: | ---: | ---: | ---: |
| Otsu VV | 0.2090 | 0.3457 | 0.2172 | 0.8460 |
| Otsu VH | 0.4286 | 0.6000 | 0.4826 | 0.7931 |
| Raster Random Forest | 0.1098 | 0.1978 | 0.1107 | 0.9314 |

The selected raster Random Forest parameters were 150 trees, maximum depth 20, and minimum leaf size 2. Its weak USA result is retained as measured and signals poor transfer to this held-out country; it should not be presented as a production-ready water map. The sample is small relative to the full Sen1Floods11 collection and does not establish performance across all flood events. Detailed scores, per-scene metrics, selected parameters, and inference times are in [`outputs/geospatial/geospatial_benchmark.json`](outputs/geospatial/geospatial_benchmark.json).

The run also writes one four-panel comparison figure per test chip beneath `outputs/geospatial/maps/`. These generated figures are kept local with the raster outputs.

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

The tabular error analysis found 1,160 false positives and 1,077 false negatives among Model C's 7,750 test predictions. The raster benchmark additionally creates georeferenced false-positive and false-negative layers for every held-out scene.

