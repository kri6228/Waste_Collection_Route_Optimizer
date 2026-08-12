# Waste Collection Route Optimizer

## Overview

Waste Collection Route Optimizer is a data analytics and operations-research project for analysing solid-waste collection zones, prioritising collection demand through a transparent proxy score, grouping zones spatially, and producing cluster-level collection routes. The project includes a Streamlit dashboard for exploring priority zones, route results, cluster assignment, and route-performance summaries.

## Problem Statement

Collection services need a practical way to understand service coverage, focus operational attention on higher-priority zones, and sequence zone visits efficiently. This project uses the available route and geographic data to support those decisions.

## Objectives

- Inspect and validate the supplied collection-route data.
- Engineer service, route-load, and spatial features.
- Produce a documented zone-priority proxy from available fields.
- Spatially cluster zones for operational route planning.
- Optimise visit sequences within clusters using OR-Tools.
- Present the completed analysis in an interactive Streamlit dashboard.

## Dataset

The project uses the Kaggle **Solid Waste and Recycling Collection Routes** dataset. The unmodified raw CSV is deliberately excluded from Git because it is a source dataset; download it from Kaggle and place it under `data/raw/` when reproducing the notebook pipeline.

## Important Dataset Limitation

The supplied data describes collection routes, service schedules, zone geometry, coordinates, and area. It does **not** contain direct sensor-based bin fill-level measurements or historical waste-quantity observations. Consequently, this project does not claim sensor-based fill-level prediction. Its priority score is a rule-based proxy constructed from normalised zone area, number of collected streams, and solid-waste route load.

## Methodology

```text
Data Inspection
      ↓
Data Preprocessing & Feature Engineering
      ↓
Priority Analysis / Modeling
      ↓
Priority Scoring & Spatial Clustering
      ↓
Route Optimization
      ↓
Streamlit Dashboard
```

The implementation is documented in the ordered notebooks:

1. `01_data_inspection_EDA.ipynb`
2. `02_data_preprocessing_&_feature_engg.ipynb`
3. `03_spatial_clustering.ipynb`
4. `04_route_optimization_vrp.ipynb`
5. `05_dashboard_prep_export.ipynb`

`src/` contains reusable feature-engineering, clustering, and OR-Tools routing utilities. The final dashboard consumes the prepared artifact set rather than regenerating the pipeline at runtime.

## Project Structure

```text
Waste_Collection_Route_Optimizer/
├── dashboard/                         # Streamlit application and pages
├── data/
│   ├── raw/                           # Kaggle source data (ignored)
│   └── processed/                     # Dashboard and pipeline artifacts
├── models/                            # Fitted scaler and K-Means bundle
├── notebooks/                         # EDA through dashboard-export notebooks
├── reports/                           # PDF deliverables, figures, and report script
├── src/                               # Reusable pipeline utilities
├── .gitignore
├── requirements.txt
└── README.md
```

## Key Features

- Dashboard overview of service coverage, priority tiers, clusters, and route results.
- Filterable priority-zone exploration with geographic visualisations.
- Cluster-level route visualisation and route summary tables.
- Coordinate-based zone-cluster prediction using the persisted scaler and K-Means model.
- Cluster profiles and route-performance views.

## Route Optimization

Zones are spatially grouped with K-Means before route optimisation. For each cluster, the project uses the OR-Tools `RoutingModel` with `PATH_CHEAPEST_ARC` for the initial solution and `GUIDED_LOCAL_SEARCH` for improvement. Distances use the geographic coordinates; the configured depot is the centroid of the 345 zone coordinates and is explicitly an assumption rather than a real facility location.

## Reports

The repository includes the generated EDA report and final PDF deliverables in `reports/`, together with `reports/generate_final_reports.py` for reproducing the final reports from the processed artifacts.

## Installation

Python 3.10+ is recommended.

```bash
git clone https://github.com/kri6228/Waste_Collection_Route_Optimizer.git
python -m venv .venv
```

Activate the environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

```bash
pip install -r requirements.txt
```

## Running Locally

The required dashboard artifacts are committed under `data/processed/` and `models/`. From the project root, run:

```bash
streamlit run dashboard/app.py
```

To regenerate the included final reports after installing dependencies:

```bash
python reports/generate_final_reports.py
```

## Technologies

Python, Pandas, NumPy, Scikit-learn, OR-Tools, Streamlit, Plotly, Matplotlib, Seaborn, SciPy, ReportLab, and PyPDF.

## Project Limitations

- There are no direct sensor readings, historical waste quantities, or a validated fill-level target.
- The priority score is a transparent rule-based operational proxy, not a supervised fill-level model.
- The depot is a geographic-centroid assumption, not a verified collection facility.
- Routes are based on geographic distance and available zone data; they do not include road-network travel time, vehicle capacity, traffic, driver constraints, or live operational updates.

## Author

KRISH PATEL  
AI/ML Intern
