# Multi-Sensor LULC Classifier

<p>
  <img src="https://img.shields.io/badge/Google_Earth_Engine-4285F4?style=flat&logo=googleearthengine&logoColor=FFFFFF" alt="Google Earth Engine" />
  <img src="https://img.shields.io/badge/JavaScript-F7DF1E?style=flat&logo=javascript&logoColor=1D1D1F" alt="JavaScript" />
  <img src="https://img.shields.io/badge/Sentinel--2_%26_Landsat_5--9-047857?style=flat" alt="Sentinel-2 and Landsat 5-9" />
  <img src="https://img.shields.io/badge/SAR_%26_DEM_Predictors-B45309?style=flat" alt="SAR and DEM Predictors" />
  <img src="https://img.shields.io/badge/RF_%7C_GTB_%7C_SVM-1D4ED8?style=flat" alt="RF GTB SVM" />
  <img src="https://img.shields.io/badge/License-MIT-334155?style=flat" alt="MIT License" />
</p>

Interactive multi-sensor **Google Earth Engine (GEE)** application for supervised **Land Use / Land Cover (LULC)** classification across **1984–2026**, harmonizing **Sentinel-2 SR (`10 m`)**, **Landsat 8 & 9 (`30 m`)**, and **Landsat 5 & 7 (`30 m`)** with optional **Copernicus DEM GLO-30** and **Sentinel-1 SAR** machine learning predictors.

**[Open Live GEE App](https://ee-rdhgstwnn18.projects.earthengine.app/view/multi-sensor-lulc-classifier)** · **[Portfolio (rdhgstwn.vercel.app)](https://rdhgstwn.vercel.app)**

![Multi-Sensor LULC Classifier Interface](assets/preview.png)

*Live GEE App showing Kota Bogor (FAO GAUL 2025) with a Cloud Score+ Sentinel-2 10 m True Color composite + Copernicus DEM GLO-30 predictors loaded in the Graphite Pro three-pane UI.*

---

## Supported Multi-Sensor & Predictor Catalog

| Dataset / Predictor | GEE Collection ID | Native Scale | Temporal Span | Role in Classification |
| :--- | :--- | :---: | :---: | :--- |
| **Sentinel-2 SR Harmonized** | `COPERNICUS/S2_SR_HARMONIZED` + `GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED` | `10 m` | `2017–2026` | 10 optical + Red-Edge bands & 16 spectral indices (`IRECI`, `NDRE` included) |
| **Landsat 8 & 9 OLI/TIRS** *(C2 T1 L2)* | `LANDSAT/LC08/C02/T1_L2`, `LC09` | `30 m` | `2013–2026` | 6 harmonized optical bands + 14 spectral indices; `QA_PIXEL` cloud mask |
| **Landsat 5 & 7 TM/ETM+** *(C2 T1 L2)* | `LANDSAT/LT05/C02/T1_L2`, `LE07` | `30 m` | `1984–2022` | Historical LULC archive (e.g., 1995, 2004, 2010); 6 bands + 14 indices |
| **Copernicus DEM GLO-30** *(optional)* | `COPERNICUS/DEM/GLO30` | `30 m` | Global | `ELEV` & `SLOPE` topographic predictors for highland/forest separation |
| **Sentinel-1 SAR GRD** *(optional)* | `COPERNICUS/S1_GRD` (`IW`, `VV`/`VH`) | `10 m` | `2015–2026` | `SAR_VV`, `SAR_VH`, `SAR_RATIO` (`VV − VH` dB) for cloud-prone tropical areas |

> **Auto Best Optical Mode:** Set any historical or modern date range (`1984–2026`) and the engine automatically selects **Sentinel-2 (`2017+`)**, **Landsat 8/9 (`2013–2016`)**, or **Landsat 5/7 (`1984–2012`)**, harmonizing band names and matching export/sampling resolution automatically.

---

## Key Capabilities

- **Modern Multi-Source AOI Boundaries:**
  - **FAO GAUL 2025** (`FAO/GAUL/2025/level0..2`) — latest UN/FAO global boundaries.
  - **geoBoundaries v6.0.0** (`WM/geoLab/geoBoundaries/600/ADM0..ADM2`) — open-license boundaries reflecting modern provincial and regency divisions.
  - **FAO GAUL 2015** (`FAO/GAUL/2015/level0..2`) — legacy compatibility fallback.
  - **Personal GEE Asset** folder scanner for custom Shapefiles (`FeatureCollection`) + interactive Polygon / Rectangle drawing tools.
- **Cloud Masking & Seasonal Compositing:** Supports **Cloud Score+**, **ESA SCL**, and **QA60** for Sentinel-2, and **`QA_PIXEL`** bitmask filtering for Landsat 5–9, with Annual Median, Dry Season (lowest NDVI quartile), and Wet Season (highest NDVI quartile) composites.
- **Up to 31 Input ML Predictors:** Harmonized optical bands (`BLUE`, `GREEN`, `RED`, `NIR`, `SWIR1`, `SWIR2`, plus `RE1`–`RE3` & `NIR2` on Sentinel-2), 14–16 spectral indices (`NDVI`, `EVI2`, `CAI`, `NDWI`, `GCVI`, `SAVI`, `PRI`, `HALL_COVER`, `MNDWI`, `NDMI`, `NDBI`, `NBR`, `GVS`, `NDFI`, plus `IRECI` & `NDRE`), optional `ELEV`/`SLOPE`, and optional `SAR_VV`/`SAR_VH`/`SAR_RATIO`.
- **3 Configurable Machine Learning Classifiers:** Tune hyperparameters for `smileRandomForest` (RF), `smileGradientTreeBoost` (GTB), or `libsvm` (SVM) with customizable train/validation split.
- **5 Standard Classification Schemes:** One-click presets for **KLHK**, **ESA WorldCover**, **IGBP**, **MapBiomas**, and **NLCD**, plus manual class creation and GEE Asset training sample import.
- **Accuracy & Area Analytics:** Overall Accuracy (OA), Kappa coefficient, active pipeline tag, per-class area breakdown (`Ha`, `%`, `km²`), Column Chart, and Donut Chart.
- **Bilingual Graphite Pro UI (`EN` / `ID`):** Instant language switching and collapsible analytics drawer.

---

## Usage Modes: Live App vs. GEE Code Editor

| Capability | Live GEE App | GEE Code Editor (`multi-sensor-lulc-classifier.js`) |
| :--- | :---: | :---: |
| No Google Earth Engine account required | Yes | No |
| FAO GAUL 2025, geoBoundaries v6.0.0 & manual AOI drawing | Yes | Yes |
| Multi-sensor compositing (`1984–2026`), DEM/SAR & ML classification | Yes | Yes |
| Manual training sample digitization, accuracy metrics & charts | Yes | Yes |
| Browse/import private GEE Asset shapefiles | Public assets only | Yes |
| Export GeoTIFF to Google Drive or GEE Asset | No | Yes (via **Tasks** tab) |

### Option 1 — Live Earth Engine App
Open **[ee-rdhgstwnn18.projects.earthengine.app/view/multi-sensor-lulc-classifier](https://ee-rdhgstwnn18.projects.earthengine.app/view/multi-sensor-lulc-classifier)** directly in your browser.

### Option 2 — GEE Code Editor (Full Export & Private Asset Support)
1. Copy [`multi-sensor-lulc-classifier.js`](./multi-sensor-lulc-classifier.js) into [code.earthengine.google.com](https://code.earthengine.google.com/) and click **Run**.
2. Load or draw an AOI, select a sensor & date range (`1984–2026`), optionally toggle **DEM** or **Sentinel-1 SAR**, and click **Load Satellite Composite**.
3. Configure RF, GTB, or SVM, register at least 2 classes, digitize or import training samples, and click **Run Classification**.
4. Queue an export to **Google Drive (`GeoTIFF`)** or **GEE Asset**, then start the job in the **Tasks** tab.

---

## Repository Structure

```text
Multi-Sensor-LULC-Classifier/
├── .gitignore                        # Excludes local rasters, shapefiles, and secrets
├── LICENSE                           # MIT License
├── README.md                         # Multi-sensor catalog, workflow, and usage guide
├── assets/
│   └── preview.png                   # Live GEE App interface screenshot
└── multi-sensor-lulc-classifier.js   # Self-contained GEE App script (strict ES5)
```

---

## Limitations

- **Compute Limits:** Running `10 m` Sentinel-2 classification + area reduction over very large provincial or national AOIs may hit GEE memory/timeout limits. Use smaller regency-level AOIs, switch to `30 m` Landsat, or export the classified raster via Code Editor.
- **Internal Validation Notice:** When classifying purely with manually digitized samples (without an external validation dataset), the analytics panel flags that Overall Accuracy and Kappa come from an internal train/validation split.

---

## License & Author

Licensed under the [MIT License](./LICENSE) — built by **Ridho Gustiawan** ([Portfolio](https://rdhgstwn.vercel.app) · [GitHub](https://github.com/rdhgstwn) · [LinkedIn](https://www.linkedin.com/in/rdhgstwn)).
