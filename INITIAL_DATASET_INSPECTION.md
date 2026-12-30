# FloodScope initial dataset inspection

Inspection date: 2026-12-29

## Scope and sources

The complete public HydroShare BagIt resource was downloaded to the ignored `data/raw/` directory and inspected. It contains 100 CSV files (50 per source directory), 25,000 pixel rows, and HydroShare metadata sidecars. SHA-256 comparisons confirm all 100 workspace CSV files match the downloaded resource files. This is the complete downloadable HydroShare resource, but it is still a sampled table: it is not the underlying collection of all source imagery chips. The resource page abstract describes 466 Sen1Floods11 chips, while its embedded README says 446; only 50 Sen1Floods11 CSV sample files are present in this resource. Do not treat the abstract/README source-chip counts as the row or file count of the downloaded resource. [HydroShare resource](https://www.hydroshare.org/resource/fb2fb1e511f7456c8379912db441845a/)

## What is in the workspace

- 100 CSV files: 50 under each source directory.
- 250 observations in every file, 25,000 rows total.
- The CSVs total about 1.18 MB (617,352 bytes in `InHouse_samples`, 566,003 bytes in `Sen1Flood11_samples`). Each has two HydroShare XML sidecars, a metadata file and a resource map.
- Every inspected metadata sidecar describes 250 data rows. A representative sidecar records the CC BY license.
- This is a sampled, tabular pixel dataset. It contains no raster arrays, pixel coordinates, CRS, affine transform, or complete masks. It cannot directly support GeoTIFF prediction output or spatially rendered false-positive/false-negative maps.
- The downloaded ZIP is 631,273 bytes; its extracted resource has 307 files and 2,072,465 bytes. The sample CSV files in the workspace are byte-for-byte identical to the 100 CSV files in the complete HydroShare resource.

## Actual CSV schemas

| Source folder | Columns observed | Rows | Files |
| --- | --- | ---: | ---: |
| `InHouse_samples` | `VV_db`, `VH_db`, `HAND`, `label`, `case_id`, `chip_id` | 12,500 | 50 |
| `Sen1Flood11_samples` | `VV_db`, `VH_db`, `HAND`, `label`, `country`, `chip_id` | 12,500 | 50 |

The prompt and HydroShare README call the chip identifier `clip_id`, but the supplied CSVs use `chip_id`. The loader should validate each source schema and normalize this naming only at the internal interface, preserving the original field in provenance. The fields that do not apply to a source are absent from its schema, not missing values in that source.

## Validation and label balance

- All 100 files have exactly 250 rows and the expected source-specific schema.
- `VV_db`, `VH_db`, `HAND`, `label`, and the source's identifiers have no blank cells in the inspected rows.
- Labels are only `0` and `1`: 15,000 non-flooded (60%) and 10,000 flooded (40%). Each source has the same 7,500/5,000 split. Treat this as the sampling balance, not an estimate of flood prevalence in imagery.
- 341 rows repeat an identical full feature/label/identifier record. None of the identical feature triples (`VV_db`, `VH_db`, `HAND`) have conflicting labels in this snapshot. Keep duplicates visible during profiling; determine whether they are repeated samples before deciding whether to remove them.

## Identifier and evaluation limits

- In-house: five `case_id` values (`case95` through `case99`), 50 distinct `(case_id, chip_id)` pairs, and 47 distinct `chip_id` strings. Rows per case are 2,750, 1,500, 1,250, 6,000, and 1,000 respectively.
- Sen1Floods11: 50 distinct `chip_id` values, but only one `country` value (`USA`). In this snapshot `country` cannot separate events. The HydroShare README describes country as a unique source-event identifier, which conflicts with the observed value and field name.
- Keep all rows from each chip together for chip-level evaluation. In-house `case_id` supports grouping five events, but that is a small number of event groups. The available Sen1Floods11 identifier does not establish event or geographic separation. Do not label chip-held-out results “geographic” without independent evidence of geographic separation.
- A defensible final event/geographic benchmark may require the full source metadata or a mapping from chips to events/locations. Report grouped results as limited if that mapping cannot be verified.

## Numeric profile

Ranges and averages below are calculated from the 12,500 rows per source. Units for `HAND` are metres according to the HydroShare README. Backscatter columns are in dB.

| Source | Feature | Min | Median | Mean | Max |
| --- | --- | ---: | ---: | ---: | ---: |
| In-house | `VV_db` | -42.930 | -10.779 | -11.612 | 5.886 |
| In-house | `VH_db` | -48.336 | -18.716 | -19.850 | 0.000 |
| In-house | `HAND` | 0.000 | 0.000 | 3.027 | 42.411 |
| Sen1Floods11 | `VV_db` | -46.848 | -12.328 | -13.294 | 10.822 |
| Sen1Floods11 | `VH_db` | -49.987 | -18.626 | -20.218 | -1.199 |
| Sen1Floods11 | `HAND` | 0.000 | 4.366 | 8.142 | 77.758 |

Class means (`VV_db`, `VH_db`, `HAND`) are:

| Source | Label | VV mean | VH mean | HAND mean |
| --- | ---: | ---: | ---: | ---: |
| In-house | 0 | -10.288 | -18.395 | 4.500 |
| In-house | 1 | -13.598 | -22.033 | 0.817 |
| Sen1Floods11 | 0 | -11.021 | -17.336 | 11.383 |
| Sen1Floods11 | 1 | -16.703 | -24.541 | 3.280 |

The observed class means suggest lower backscatter and lower HAND for flooded samples in this snapshot. This is descriptive evidence only; it does not validate a universal threshold or establish model performance. `VV_db - VH_db` is a meaningful dB difference corresponding to a log ratio of linear backscatter. Dividing dB values is not a physical VV/VH ratio and should not be used as such.

## Initial technical decisions and risks

1. Build a configurable CSV loader for both real schemas. Record source, file, case, country, and chip identifiers; validate numeric conversion, finite values, label domain, empty files, duplicates, and schema drift.
2. Keep the raw sample folders out of Git. Store a manifest/profile summary and provenance instead of copying source CSVs into tracked project paths.
3. Begin EDA with class-conditioned histograms/box plots, correlations, and outlier summaries. Profile source-specific distributions before pooling, because `HAND` and backscatter ranges differ between the two source folders.
4. Use the additive dB contrast `VV_db - VH_db` as an engineered feature. Do not divide log-domain dB values. Fit any learned imputation/scaling only on training groups.
5. Fit each Otsu threshold and choose threshold direction on training groups only, then freeze before evaluation. Document that tabular Otsu is a one-dimensional distribution threshold, not image segmentation.
6. Compare the requested RF feature sets with group-aware validation. Keep chips intact. The five in-house event groups and lack of a usable Sen1Floods11 event identifier constrain validation and final generalization claims.
7. Defer raster I/O, georeferenced maps, and spatial visual error maps until original rasters/masks with coordinates and georeferencing are available.

## Proposed milestones

1. Resolve full-resource versus sample-snapshot scope and event/chip identifier semantics; preserve the current snapshot as a small reproducible input.
2. Implement schema-aware loading and validation, then generate EDA outputs from the real files.
3. Add training-only preprocessing and feature construction.
4. Add Otsu baseline and training-only direction selection.
5. Add RF feature-set experiments, grouped tuning, and model persistence.
6. Evaluate on held-out groups only where the group definitions are supportable; explicitly report limitations.
7. Add tabular error analysis and confidence summaries; defer spatial map outputs.
8. Add tests and reproduction documentation, then update this report with actual run details and measured results.

## Repository and access status

The local workspace currently contains the sample folders but is not a Git checkout. The GitHub repository `PriyankSSolanki/FloodScope` was checked during this inspection; the connector still authenticated as `ashwani0506` with pull-only permission. No remote commit or push has been made.
