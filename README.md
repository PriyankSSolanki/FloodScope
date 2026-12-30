# FloodScope

FloodScope is a staged, reproducible benchmark for flood classification from tabular Sentinel-1 VV/VH backscatter and HAND samples. The selected initial source is HydroShare's [Flood Mapping Training Samples from Sentinel-1 and HAND](https://www.hydroshare.org/resource/fb2fb1e511f7456c8379912db441845a/) (CC BY 4.0).

## Current stage

Stages 1 and 2 implement schema-aware loading, validation, deterministic features, and descriptive EDA for the local `InHouse_samples/` and `Sen1Flood11_samples/` CSV folders. These are sampled pixel observations, not complete satellite scenes. They contain no spatial coordinates, CRS, raster transform, or complete masks, so this stage does not create georeferenced prediction maps.

The initial inspection and current constraints are documented in [INITIAL_DATASET_INSPECTION.md](INITIAL_DATASET_INSPECTION.md). Source CSV folders are intentionally ignored by Git; obtain the source data separately and place both folders in the project root before profiling.

## Setup and run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
$env:PYTHONPATH = "src"
python scripts/profile_dataset.py --root . --output outputs/reports/dataset-profile.json
python -m unittest discover -s tests -v
```

The loader validates each source's actual schema, numeric finiteness, binary labels, event and chip identifiers, and duplicate rows. Its profile reports class counts, source and group counts, and feature summaries. It fails on unexpected columns so source schema changes are visible.

The EDA command writes class balance, class-conditioned VV/VH/HAND histograms and box plots, a feature correlation heatmap, an IQR outlier summary, and source-specific descriptive statistics. Engineered VV/VH features include the dB difference and the linear power ratio computed as `10 ** ((VV_db - VH_db) / 10)`; raw dB values are not divided.

```powershell
python scripts/run_eda.py --root . --output outputs/eda
```

## Planned work

1. Dataset inspection, loading, EDA, and deterministic feature construction are implemented.
2. Add training-only Otsu baselines.
3. Compare Random Forest feature sets with grouped tuning.
4. Evaluate only on supportable held-out groups and document geographic limits.
5. Add tabular error analysis and extend tests/documentation.
6. Add raster and georeferenced outputs only when source imagery and masks with spatial metadata are available.

Metrics will be computed from model predictions; no performance claims are made at this stage.
