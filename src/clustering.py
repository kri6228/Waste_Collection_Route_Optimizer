"""
clustering.py
=============
Reusable clustering utilities for the Waste Collection Route Optimizer project.
Extracted from Notebook 03 — Spatial Clustering (and its merge step, replicated
in Notebook 05).

Import pattern:
    from src.clustering import (
        run_kmeans_sweep,
        run_dbscan_sweep,
        select_best_kmeans_k,
        merge_undersized_clusters,
        select_best_dbscan_params,
        build_cluster_profile,
    )
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

RANDOM_SEED = 42

TARGET_ZONES_PER_CLUSTER_MIN = 15
TARGET_ZONES_PER_CLUSTER_MAX = 35
MIN_VIABLE_CLUSTER_SIZE = 5

# Default DBSCAN sweep grids
DEFAULT_EPS_VALUES         = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.8]
DEFAULT_MIN_SAMPLES_VALUES = [3, 4, 5, 6, 7, 8, 10]


# ---------------------------------------------------------------------------
# K-Means
# ---------------------------------------------------------------------------

def run_kmeans_sweep(
    X_scaled: np.ndarray,
    k_range: range = range(2, 26),
    random_state: int = RANDOM_SEED,
) -> dict:
    """
    Fit K-Means for each k in *k_range* and collect diagnostics.

    Parameters
    ----------
    X_scaled : np.ndarray
        Pre-scaled feature matrix (n_samples x n_features).
    k_range : range
        Range of k values to evaluate.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    dict with keys:
        'ks'         : list[int]        -- k values evaluated
        'inertias'   : list[float]      -- within-cluster sum of squares
        'silhouettes': list[float]      -- silhouette score per k
        'models'     : list[KMeans]     -- fitted model per k
        'labels_list': list[np.ndarray] -- cluster labels per k
    """
    ks, inertias, silhouettes, models, labels_list = [], [], [], [], []

    for k in k_range:
        km     = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = km.fit_predict(X_scaled)
        sil    = silhouette_score(X_scaled, labels) if k > 1 else float("nan")
        ks.append(k)
        inertias.append(km.inertia_)
        silhouettes.append(sil)
        models.append(km)
        labels_list.append(labels)

    return {
        "ks":          ks,
        "inertias":    inertias,
        "silhouettes": silhouettes,
        "models":      models,
        "labels_list": labels_list,
    }


def select_best_kmeans_k(
    km_results: dict,
    n_samples: int = 345,
    target_min: int = TARGET_ZONES_PER_CLUSTER_MIN,
    target_max: int = TARGET_ZONES_PER_CLUSTER_MAX,
) -> int:
    """
    Select k by minimising per-cluster size-band VIOLATIONS, not silhouette
    alone.

    CORRECTED (do not revert): an earlier version of this function picked k
    purely by "highest silhouette within [k_min, k_max]", which selected
    k=10 for this dataset -- a k that looked fine on AVERAGE cluster size
    (34.5 zones) but actually contained one 76-zone cluster and one 4-zone
    cluster, both operationally unusable for VRP. This version instead scores
    every candidate k by how many zones fall outside the target band and by
    the spread between its largest and smallest cluster, using silhouette
    only as the final tie-breaker. This is the logic that correctly selected
    k=18 (pre-merge) in the validated Notebook 03 pipeline.

    Strategy
    --------
    1. k_min = ceil(n_samples / target_max), k_max = floor(n_samples / target_min).
    2. For each k in [k_min, k_max], compute:
         violation = zones in clusters below target_min or above target_max
         spread    = max cluster size - min cluster size
    3. Pick the k with lowest violation; ties broken by lowest spread; final
       tie broken by highest silhouette.

    Parameters
    ----------
    km_results : dict
        Output from :func:`run_kmeans_sweep` (must include 'labels_list').
    n_samples : int
        Total number of zones.
    target_min, target_max : int
        Target zones-per-cluster band.

    Returns
    -------
    int -- the selected k value.
    """
    k_min = math.ceil(n_samples / target_max)
    k_max = math.floor(n_samples / target_min)

    ks   = km_results["ks"]
    sils = km_results["silhouettes"]
    labels_list = km_results["labels_list"]

    candidates = []
    for k, sil in zip(ks, sils):
        if k_min <= k <= k_max:
            idx = ks.index(k)
            labels_k = labels_list[idx]
            sizes = pd.Series(labels_k).value_counts()
            over  = (sizes[sizes > target_max] - target_max).clip(lower=0).sum()
            under = (target_min - sizes[sizes < target_min]).clip(lower=0).sum()
            violation = over + under
            spread = sizes.max() - sizes.min()
            candidates.append((k, violation, spread, sil))

    if not candidates:
        # Fallback to global max silhouette if range has no evaluated k
        best_idx = int(np.argmax(sils))
        return ks[best_idx]

    # Sort by: lowest violation, then lowest spread, then highest silhouette
    candidates.sort(key=lambda c: (c[1], c[2], -c[3]))
    best_k = candidates[0][0]
    return best_k


def merge_undersized_clusters(
    X_scaled: np.ndarray,
    labels: np.ndarray,
    min_viable_size: int = MIN_VIABLE_CLUSTER_SIZE,
) -> tuple[np.ndarray, dict]:
    """
    Merge any cluster below *min_viable_size* into its nearest neighbouring
    cluster by centroid distance, then relabel clusters to a clean 0..N-1
    sequence.

    Extracted from Notebook 03, Section 3.4, and replicated in Notebook 05,
    Section 3.2c, to persist a refit model that reproduces the same final
    clustering. This is the two-stage procedure: fit K-Means with a larger
    pre-merge k, then merge undersized clusters down to the final count.

    Parameters
    ----------
    X_scaled : np.ndarray
        The same scaled feature matrix the labels were fit on.
    labels : np.ndarray
        Cluster labels from a KMeans fit (pre-merge).
    min_viable_size : int
        Clusters with fewer zones than this are merged away (default 5).

    Returns
    -------
    (merged_labels, merge_log) where merge_log is a dict describing which
    clusters were merged into which, e.g. {4: 6} means cluster 4 was merged
    into cluster 6 (pre-relabel IDs).
    """
    labels = labels.copy()
    sizes = pd.Series(labels).value_counts()
    small_clusters = sizes[sizes < min_viable_size].index.tolist()

    merge_log = {}
    if not small_clusters:
        return labels, merge_log

    centroids = {c: X_scaled[labels == c].mean(axis=0) for c in np.unique(labels)}

    for small_c in small_clusters:
        other_ids = [c for c in centroids if c != small_c]
        dists = {c: np.linalg.norm(centroids[small_c] - centroids[c]) for c in other_ids}
        nearest_c = min(dists, key=dists.get)

        labels[labels == small_c] = nearest_c
        merge_log[int(small_c)] = int(nearest_c)

        centroids[nearest_c] = X_scaled[labels == nearest_c].mean(axis=0)
        del centroids[small_c]

    # Relabel to a clean 0..N-1 sequence
    unique_sorted = sorted(np.unique(labels))
    relabel_map = {old: new for new, old in enumerate(unique_sorted)}
    labels = np.array([relabel_map[l] for l in labels])

    return labels, merge_log


# ---------------------------------------------------------------------------
# DBSCAN
# ---------------------------------------------------------------------------

def run_dbscan_sweep(
    X_scaled: np.ndarray,
    eps_values: Optional[list] = None,
    min_samples_values: Optional[list] = None,
) -> list:
    """
    Run DBSCAN over a grid of (eps, min_samples) combinations.

    Parameters
    ----------
    X_scaled : np.ndarray
        Pre-scaled feature matrix.
    eps_values : list[float], optional
        eps values to test. Defaults to :data:`DEFAULT_EPS_VALUES`.
    min_samples_values : list[int], optional
        min_samples values to test. Defaults to :data:`DEFAULT_MIN_SAMPLES_VALUES`.

    Returns
    -------
    list of dicts, each with keys:
        'eps', 'min_samples', 'n_clusters', 'n_noise', 'noise_pct',
        'silhouette', 'labels'
    """
    if eps_values is None:
        eps_values = DEFAULT_EPS_VALUES
    if min_samples_values is None:
        min_samples_values = DEFAULT_MIN_SAMPLES_VALUES

    results = []
    for eps in eps_values:
        for min_s in min_samples_values:
            db     = DBSCAN(eps=eps, min_samples=min_s)
            labels = db.fit_predict(X_scaled)

            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
            n_noise    = int((labels == -1).sum())
            noise_pct  = n_noise / len(labels) * 100

            if n_clusters > 1 and n_noise < len(labels):
                sil_val = silhouette_score(X_scaled, labels)
            else:
                sil_val = float("nan")

            results.append({
                "eps":         eps,
                "min_samples": min_s,
                "n_clusters":  n_clusters,
                "n_noise":     n_noise,
                "noise_pct":   round(noise_pct, 1),
                "silhouette":  round(sil_val, 4) if not np.isnan(sil_val) else "N/A",
                "labels":      labels,
            })

    return results


def select_best_dbscan_params(
    dbscan_results: list,
    k_min: int,
    k_max: int,
    max_noise_pct: float = 15.0,
) -> tuple[dict, str]:
    """
    Choose the best (eps, min_samples) combination from a DBSCAN sweep.

    Selection criteria:
    1. n_clusters in [k_min, k_max].
    2. noise_pct <= max_noise_pct.
    3. Highest silhouette among qualifying.
    4. If no combination qualifies, widen noise threshold first, then cluster count.

    Returns
    -------
    (best_dict, rationale_note)
    """
    qualifying = [
        r for r in dbscan_results
        if k_min <= r["n_clusters"] <= k_max
        and r["noise_pct"] <= max_noise_pct
        and r["silhouette"] != "N/A"
    ]

    if qualifying:
        best = max(qualifying, key=lambda r: r["silhouette"])
        note = f"Selected from {len(qualifying)} candidate(s) meeting both cluster count [{k_min}, {k_max}] and noise <= {max_noise_pct}%."
        return best, note

    # Step 1 relaxation: relax noise threshold
    qualifying_relaxed_noise = [
        r for r in dbscan_results
        if k_min <= r["n_clusters"] <= k_max
        and r["silhouette"] != "N/A"
    ]

    if qualifying_relaxed_noise:
        best = max(qualifying_relaxed_noise, key=lambda r: r["silhouette"])
        note = f"Constraint relaxed: Noise threshold widened from {max_noise_pct}% to {best['noise_pct']}% because no combination in cluster count range [{k_min}, {k_max}] had noise <= {max_noise_pct}%."
        return best, note

    # Step 2 relaxation: relax cluster count range
    valid = [r for r in dbscan_results if r["n_clusters"] >= 2 and r["silhouette"] != "N/A"]
    if valid:
        best = max(valid, key=lambda r: r["silhouette"])
        note = f"Constraint relaxed: Cluster count range [{k_min}, {k_max}] widened to {best['n_clusters']} clusters."
        return best, note

    return dbscan_results[0], "Default selection (fallback)."


# ---------------------------------------------------------------------------
# Cluster profiling
# ---------------------------------------------------------------------------

def build_cluster_profile(
    df: pd.DataFrame,
    cluster_col: str,
    too_small_threshold: int = 5,
) -> pd.DataFrame:
    """
    Build a profile table for each cluster in *cluster_col*.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame from zones_clustered.csv (must contain all Notebook 02 columns).
    cluster_col : str
        Name of the cluster label column (e.g. 'kmeans_cluster').
    too_small_threshold : int
        Clusters with fewer zones than this are flagged.

    Returns
    -------
    pd.DataFrame
        Profile table indexed by cluster label.
    """
    rows = []
    for cluster_id, grp in df.groupby(cluster_col):
        label             = "Noise" if cluster_id == -1 else str(cluster_id)
        most_common_day   = grp["day"].mode().iloc[0]
        most_common_cycle = grp["cycle"].mode().iloc[0]
        pct_full_service  = grp["is_full_service"].mean() * 100
        n_high_load       = int(grp["is_high_load_route"].sum())
        flag = "TOO_SMALL" if len(grp) < too_small_threshold else ""

        rows.append({
            "cluster":           label,
            "zone_count":        len(grp),
            "total_sq_miles":    round(grp["square_miles"].sum(), 4),
            "avg_priority":      round(grp["priority_score"].mean(), 4),
            "common_day":        most_common_day,
            "common_cycle":      most_common_cycle,
            "pct_full_service":  round(pct_full_service, 1),
            "n_high_load":       n_high_load,
            "flag":              flag,
        })

    return pd.DataFrame(rows).set_index("cluster")
