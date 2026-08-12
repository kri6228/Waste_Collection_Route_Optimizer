"""Centralized dashboard loaders and shared helpers.

This module keeps every Streamlit page on the same artifact-loading path so the
app never rebuilds features, clusters, or routes inline. The project has had
column-mismatch issues in past notebook-to-dashboard handoffs when pages loaded
CSV and pickle artifacts independently, so this file is the single source of
truth for loading the saved dashboard outputs and for applying the saved model's
label map during cluster prediction.
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

F_MASTER = DATA_DIR / "dashboard_master.csv"
F_CONFIG = DATA_DIR / "dashboard_config.json"
F_ROUTE_SUMMARY = DATA_DIR / "route_optimization_summary.csv"
F_SCALER = MODELS_DIR / "cluster_scaler.pkl"
F_KMEANS = MODELS_DIR / "kmeans_model.pkl"

CLUSTER_COLORS = [
    "#4cc9f0", "#f72585", "#7209b7", "#3a0ca3", "#4361ee",
    "#4895ef", "#560bad", "#480ca8", "#b5179e", "#f4a261",
    "#2a9d8f", "#e9c46a", "#e76f51", "#264653", "#06d6a0",
    "#ef476f", "#ffd166",
]
PRIORITY_TIER_COLORS = {
    "High": "#ef476f",
    "Medium": "#f4a261",
    "Low": "#2a9d8f",
}


def _stop_missing(path: Path, notebook_label: str) -> None:
    st.error(
        f"Missing artifact: {path}\n\n"
        f"Expected output from {notebook_label}.\n"
        f"Please re-run the notebook pipeline before opening this dashboard."
    )
    st.stop()


def _read_csv(path: Path, notebook_label: str) -> pd.DataFrame:
    try:
        if not path.exists():
            _stop_missing(path, notebook_label)
        return pd.read_csv(path)
    except Exception as exc:
        st.error(f"Failed to load CSV artifact at {path}: {exc}")
        st.stop()


def _read_json(path: Path, notebook_label: str) -> dict:
    try:
        if not path.exists():
            _stop_missing(path, notebook_label)
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception as exc:
        st.error(f"Failed to load JSON artifact at {path}: {exc}")
        st.stop()


def _read_pickle(path: Path, notebook_label: str):
    try:
        if not path.exists():
            _stop_missing(path, notebook_label)
        with open(path, "rb") as handle:
            return pickle.load(handle)
    except Exception as exc:
        st.error(f"Failed to load model artifact at {path}: {exc}")
        st.stop()


def _derive_geo_bounds(df: pd.DataFrame) -> dict:
    lat_min = float(df["geo_point_X"].min())
    lat_max = float(df["geo_point_X"].max())
    lon_min = float(df["geo_point_Y"].min())
    lon_max = float(df["geo_point_Y"].max())

    lat_pad = max(0.01, (lat_max - lat_min) * 0.15)
    lon_pad = max(0.01, (lon_max - lon_min) * 0.15)

    return {
        "lat_min": lat_min - lat_pad,
        "lat_max": lat_max + lat_pad,
        "lon_min": lon_min - lon_pad,
        "lon_max": lon_max + lon_pad,
    }


@st.cache_data(show_spinner=False)
def load_master_data() -> pd.DataFrame:
    """Load the consolidated dashboard table created in Notebook 05."""
    df = _read_csv(F_MASTER, "Notebook 05 -- Dashboard Preparation & Export")
    for column in ["kmeans_cluster", "dbscan_cluster", "cluster_id", "visit_order"]:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    return df


@st.cache_data(show_spinner=False)
def load_config() -> dict:
    """Load dashboard_config.json and attach derived geo bounds if absent."""
    config = _read_json(F_CONFIG, "Notebook 05 -- Dashboard Preparation & Export")
    if "geo_bounds" not in config:
        config["geo_bounds"] = _derive_geo_bounds(load_master_data())
    return config


@st.cache_data(show_spinner=False)
def load_route_summary() -> pd.DataFrame:
    """Load the 17-row per-cluster route summary from Notebook 04 outputs."""
    df = _read_csv(F_ROUTE_SUMMARY, "Notebook 04 -- Route Optimization / VRP")
    if "cluster_id" in df.columns:
        df["cluster_id"] = pd.to_numeric(df["cluster_id"], errors="coerce")
    return df


@st.cache_resource(show_spinner=False)
def load_cluster_model() -> tuple:
    """Load the saved scaler, KMeans model, and label map bundle from Notebook 05."""
    scaler = _read_pickle(F_SCALER, "Notebook 05 -- Dashboard Preparation & Export")
    bundle = _read_pickle(F_KMEANS, "Notebook 05 -- Dashboard Preparation & Export")

    if not isinstance(bundle, dict):
        st.error("kmeans_model.pkl is expected to contain a dict with keys 'model' and 'label_map'.")
        st.stop()

    if "model" not in bundle or "label_map" not in bundle:
        st.error("kmeans_model.pkl is missing the required 'model' and/or 'label_map' keys.")
        st.stop()

    model = bundle["model"]
    label_map = {int(key): int(value) for key, value in bundle["label_map"].items()}
    return scaler, model, label_map


def get_depot_coords() -> tuple[float, float]:
    """Return the assumed depot centroid used across the dashboard."""
    config = load_config()
    depot = config["depot"]
    return float(depot["DEPOT_LAT"]), float(depot["DEPOT_LON"])


@st.cache_data(show_spinner=False)
def _load_final_cluster_centroids() -> pd.DataFrame:
    """Compute final-cluster centroids in scaled space from the saved master data."""
    master = load_master_data()
    scaler, _, _ = load_cluster_model()
    scaled = scaler.transform(master[["geo_point_X", "geo_point_Y"]].values)
    centroid_df = (
        pd.DataFrame(scaled, columns=["geo_point_X", "geo_point_Y"])
        .assign(cluster=master["kmeans_cluster"].astype(int).values)
        .groupby("cluster")[ ["geo_point_X", "geo_point_Y"] ]
        .mean()
    )
    return centroid_df


def predict_cluster(lat: float, lon: float) -> int:
    """Predict the final cluster id for a new coordinate using the saved model."""
    config = load_config()
    bounds = config.get("geo_bounds", {})

    lat_min = bounds.get("lat_min")
    lat_max = bounds.get("lat_max")
    lon_min = bounds.get("lon_min")
    lon_max = bounds.get("lon_max")

    if None not in (lat_min, lat_max, lon_min, lon_max):
        if not (lat_min <= lat <= lat_max and lon_min <= lon <= lon_max):
            st.warning(
                "This point falls outside the observed zone coverage stored in the dashboard artifacts. "
                "The cluster prediction is still computed, but extrapolation risk is higher."
            )

    scaler, model, label_map = load_cluster_model()
    point = np.array([[float(lat), float(lon)]], dtype=float)
    scaled_point = scaler.transform(point)
    raw_prediction = int(model.predict(scaled_point)[0])

    if raw_prediction in label_map:
        return int(label_map[raw_prediction])

    centroid_df = _load_final_cluster_centroids()
    distances = np.linalg.norm(centroid_df.to_numpy() - scaled_point[0], axis=1)
    nearest_cluster = int(centroid_df.index[int(np.argmin(distances))])
    st.warning(
        f"Saved label map does not include raw K-Means label {raw_prediction}; "
        f"using nearest final cluster centroid {nearest_cluster} as a fallback."
    )
    return nearest_cluster
