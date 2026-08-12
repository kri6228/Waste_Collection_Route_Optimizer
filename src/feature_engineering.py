"""
feature_engineering.py
======================
Reusable feature-engineering utilities for the Waste Collection Route Optimizer.
Extracted from Notebook 02 — Data Preprocessing & Feature Engineering.

Import pattern
--------------
    from src.feature_engineering import (
        haversine_mi,
        min_max_normalize,
        missing_value_summary,
        compute_priority_score,
    )
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Spatial distance
# ---------------------------------------------------------------------------

def haversine_mi(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Compute the Haversine great-circle distance in miles between two points.

    Extracted from Notebook 02 (validated against zones_features.csv outputs).

    Parameters
    ----------
    lat1, lon1 : float
        Latitude and longitude of the first point (decimal degrees).
    lat2, lon2 : float
        Latitude and longitude of the second point (decimal degrees).

    Returns
    -------
    float
        Great-circle distance in miles.
    """
    R_MILES = 3958.8
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi       = np.radians(lat2 - lat1)
    dlambda    = np.radians(lon2 - lon1)
    a = (
        np.sin(dphi / 2) ** 2
        + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2) ** 2
    )
    return R_MILES * 2 * np.arcsin(np.sqrt(a))


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

def min_max_normalize(series: pd.Series) -> pd.Series:
    """
    Min-max normalise a numeric Series to [0, 1].

    Returns 0.0 for all values if the range is zero (flat series).
    Extracted from Notebook 02.

    Parameters
    ----------
    series : pd.Series
        Numeric series to normalise.

    Returns
    -------
    pd.Series
        Normalised series with values in [0, 1].
    """
    lo, hi = series.min(), series.max()
    if hi == lo:
        return pd.Series(0.0, index=series.index)
    return (series - lo) / (hi - lo)


# ---------------------------------------------------------------------------
# Missing value summary
# ---------------------------------------------------------------------------

def missing_value_summary(dataframe: pd.DataFrame) -> pd.DataFrame:
    """
    Return a sorted missing-value summary table.

    Parameters
    ----------
    dataframe : pd.DataFrame
        Input DataFrame to summarise.

    Returns
    -------
    pd.DataFrame
        Summary with columns: missing_count, missing_pct, present_count, dtype.
        Sorted descending by missing_count.
    """
    missing = dataframe.isnull().sum()
    pct     = (missing / len(dataframe) * 100).round(2)
    return pd.DataFrame({
        "missing_count": missing,
        "missing_pct":   pct,
        "present_count": len(dataframe) - missing,
        "dtype":         dataframe.dtypes.astype(str),
    }).sort_values("missing_count", ascending=False)


# ---------------------------------------------------------------------------
# Zone Priority Score (rule-based proxy from Notebook 02, Section 5)
# ---------------------------------------------------------------------------
#
# NOTE ON THIS FIX: the previous version of this function used 4 components
# (streams 0.35, area 0.30, route_load 0.20, is_full_service 0.15), which
# does NOT match the formula actually validated and executed in Notebook 02.
# Notebook 02 used exactly 3 min-max-normalised components with named weight
# constants PRIORITY_WEIGHT_AREA / PRIORITY_WEIGHT_SERVICE /
# PRIORITY_WEIGHT_ROUTE_LOAD, summing to 1.0, with NO separate full-service
# term. This version has been corrected to match that formula.
#
# IMPORTANT: verify these three weight values against the actual
# PRIORITY_WEIGHT_* constants printed/used in your executed Notebook 02 —
# if Notebook 02 was retuned after its first run, update the defaults below
# to match so this module stays a faithful extraction, not a re-derivation.

DEFAULT_PRIORITY_WEIGHT_AREA       = 0.40  # weight on normalised square_miles
DEFAULT_PRIORITY_WEIGHT_SERVICE    = 0.30  # weight on normalised n_streams_collected
DEFAULT_PRIORITY_WEIGHT_ROUTE_LOAD = 0.30  # weight on normalised zones_per_sw_route


def compute_priority_score(
    df: pd.DataFrame,
    weight_area:       float = DEFAULT_PRIORITY_WEIGHT_AREA,
    weight_streams:    float = DEFAULT_PRIORITY_WEIGHT_SERVICE,
    weight_route_load: float = DEFAULT_PRIORITY_WEIGHT_ROUTE_LOAD,
) -> pd.Series:
    """
    Compute the weighted Zone Priority Score from Notebook 02's rule-based proxy.

    priority_score = weight_area * norm(square_miles)
                    + weight_streams * norm(n_streams_collected)
                    + weight_route_load * norm(zones_per_sw_route)

    This is a documented composite proxy for collection burden/demand, used
    in place of a true fill-level measurement (which this dataset does not
    contain). It is deterministically derived from its own input columns and
    must NOT be used as a supervised regression target elsewhere in the
    pipeline (circularity risk — see Notebook 02, Section 5 markdown note).

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing 'square_miles', 'n_streams_collected', and
        'zones_per_sw_route' columns (as produced by Notebook 02).
    weight_area, weight_streams, weight_route_load : float
        Weights for each sub-component. Should sum to 1.0. Defaults match
        Notebook 02's validated PRIORITY_WEIGHT_* constants.

    Returns
    -------
    pd.Series
        Priority scores in [0, 1], indexed as *df*.
    """
    total_weight = weight_area + weight_streams + weight_route_load
    if not np.isclose(total_weight, 1.0):
        raise ValueError(
            f"Priority weights must sum to 1.0, got {total_weight:.4f} "
            f"(area={weight_area}, streams={weight_streams}, route_load={weight_route_load})"
        )

    norm_area       = min_max_normalize(df["square_miles"])
    norm_streams    = min_max_normalize(df["n_streams_collected"])
    norm_route_load = min_max_normalize(df["zones_per_sw_route"])

    score = (
        weight_area       * norm_area
        + weight_streams    * norm_streams
        + weight_route_load * norm_route_load
    )
    return score
