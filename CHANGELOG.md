# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.0.0] - 2026-12-15

### Added
- Upgraded from Sentinel-2-only to a **Multi-Sensor Supervised LULC Classifier (1984–2026)** with `Auto Best Optical` harmonization across **Sentinel-2 SR + Cloud Score+ (`10m`)**, **Landsat 8+9 (`30m`)**, and **Landsat 5+7 (`30m`)**.
- Added optional multi-modal predictor fusion: **Copernicus DEM GLO-30** (`ELEV`, `SLOPE`) and **Sentinel-1 SAR GRD** (`VV`, `VH`, `VV−VH`).
- Added selectable classifiers (**Random Forest**, **Gradient Tree Boost**, **SVM**), confusion-matrix accuracy metrics (Overall Accuracy, Kappa, per-class Producer's/User's accuracy), 5 cartographic palettes, and **FAO GAUL 2025** + **geoBoundaries v6.0.0** boundaries.
- Upgraded UI to a **Graphite Pro** 3-pane dashboard and renamed repository from `Sentinel-2-Land-Cover-Classifier` to `Multi-Sensor-LULC-Classifier`.

### Fixed
- Scoped Cloud Score+ and Copernicus DEM queries to the active ROI and date window to prevent Earth Engine memory limit errors on large scenes.

## [1.0.0] - 2026-12-08

### Added
- Initial Google Earth Engine script (`Sentinel-2-Land-Cover-Classifier`) for supervised Sentinel-2 land cover classification.

[2.0.0]: https://github.com/rdhgstwn/Multi-Sensor-LULC-Classifier/compare/v1.0.0...v2.0.0
[1.0.0]: https://github.com/rdhgstwn/Multi-Sensor-LULC-Classifier/releases/tag/v1.0.0
