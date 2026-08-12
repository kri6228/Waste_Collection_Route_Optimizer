"""
route_optimizer.py
===================
Reusable route-optimization (TSP) utilities for the Waste Collection Route
Optimizer. Extracted from Notebook 04 — Route Optimization (VRP).

Each geographic cluster (from Notebook 03) is treated as a single-vehicle
TSP: depot -> all zones in the cluster -> depot. Solved with OR-Tools.

Import pattern
--------------
    from src.route_optimizer import (
        build_distance_matrix,
        solve_cluster_tsp,
        compare_baseline_vs_optimized,
    )
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp

try:
    from src.feature_engineering import haversine_mi
except ImportError:
    # Fallback if imported outside the src package context
    def haversine_mi(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        R_MILES = 3958.8
        phi1, phi2 = np.radians(lat1), np.radians(lat2)
        dphi = np.radians(lat2 - lat1)
        dlambda = np.radians(lon2 - lon1)
        a = (
            np.sin(dphi / 2) ** 2
            + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2) ** 2
        )
        return R_MILES * 2 * np.arcsin(np.sqrt(a))


# Integer scaling factor for OR-Tools, which requires integer distances.
# Matches Notebook 04 Section 3 (x10,000 scaling for mile-precision).
_DISTANCE_SCALE = 10_000


# ---------------------------------------------------------------------------
# Distance matrix construction
# ---------------------------------------------------------------------------

def build_distance_matrix(
    cluster_zones_df: pd.DataFrame,
    depot_lat: float,
    depot_lon: float,
    lat_col: str = "geo_point_X",
    lon_col: str = "geo_point_Y",
) -> np.ndarray:
    """
    Build a haversine-distance matrix for one cluster, with the depot as
    node 0 and each zone as nodes 1..N.

    Extracted from Notebook 04, Section 3.

    Parameters
    ----------
    cluster_zones_df : pd.DataFrame
        Rows for a single cluster, containing lat_col and lon_col.
    depot_lat, depot_lon : float
        Depot coordinates (node 0 in the resulting matrix).
    lat_col, lon_col : str
        Column names for latitude/longitude in cluster_zones_df.

    Returns
    -------
    np.ndarray
        (N+1) x (N+1) matrix of haversine distances in miles, where index 0
        is the depot and indices 1..N correspond to cluster_zones_df rows
        in their given order.
    """
    coords = [(depot_lat, depot_lon)] + list(
        zip(cluster_zones_df[lat_col].values, cluster_zones_df[lon_col].values)
    )
    n = len(coords)
    matrix = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            if i != j:
                matrix[i, j] = haversine_mi(
                    coords[i][0], coords[i][1], coords[j][0], coords[j][1]
                )
    return matrix


# ---------------------------------------------------------------------------
# TSP solver (single vehicle, depot -> all zones -> depot)
# ---------------------------------------------------------------------------

def solve_cluster_tsp(
    distance_matrix: np.ndarray,
    time_limit_seconds: int = 12,
) -> dict:
    """
    Solve a single-vehicle TSP over a cluster's distance matrix using OR-Tools.

    Extracted from Notebook 04, Section 5. Uses PATH_CHEAPEST_ARC as the
    first-solution strategy with GUIDED_LOCAL_SEARCH metaheuristic and a
    per-cluster time limit, matching the validated Notebook 04 configuration.

    Parameters
    ----------
    distance_matrix : np.ndarray
        (N+1) x (N+1) matrix from build_distance_matrix(), node 0 = depot.
    time_limit_seconds : int
        Solver time limit per cluster (default 12s, matches Notebook 04).

    Returns
    -------
    dict with keys:
        'status'          : 'SOLVED' | 'TIME_LIMIT' | 'INFEASIBLE'
        'visit_order'     : list[int] of node indices in optimized visiting
                             order, excluding the depot (i.e. 1..N reindexed
                             to match the original cluster_zones_df row order)
        'total_distance'  : float, total optimized route distance in miles
    """
    n = distance_matrix.shape[0]
    scaled_matrix = (distance_matrix * _DISTANCE_SCALE).astype(int)

    manager = pywrapcp.RoutingIndexManager(n, 1, 0)  # 1 vehicle, depot = node 0
    routing = pywrapcp.RoutingModel(manager)

    def distance_callback(from_index, to_index):
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return int(scaled_matrix[from_node][to_node])

    transit_callback_index = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)

    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )
    search_parameters.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    search_parameters.time_limit.FromSeconds(time_limit_seconds)

    solution = routing.SolveWithParameters(search_parameters)

    if solution is None:
        return {"status": "INFEASIBLE", "visit_order": [], "total_distance": None}

    index = routing.Start(0)
    visit_order = []
    total_distance_scaled = 0
    while not routing.IsEnd(index):
        node = manager.IndexToNode(index)
        if node != 0:  # exclude depot from the visit order list
            visit_order.append(node)
        next_index = solution.Value(routing.NextVar(index))
        total_distance_scaled += routing.GetArcCostForVehicle(index, next_index, 0)
        index = next_index

    status = "SOLVED" if routing.status() == routing.ROUTING_SUCCESS else "TIME_LIMIT"

    return {
        "status": status,
        "visit_order": visit_order,
        "total_distance": total_distance_scaled / _DISTANCE_SCALE,
    }


# ---------------------------------------------------------------------------
# Baseline vs optimized comparison
# ---------------------------------------------------------------------------

def compare_baseline_vs_optimized(
    baseline_distance: float,
    optimized_distance: float,
) -> dict:
    """
    Compute distance saved and percent saved between a baseline route and
    an optimized route for one cluster.

    Extracted from Notebook 04, Section 6.

    Parameters
    ----------
    baseline_distance : float
        Total distance (miles) of the unoptimized/baseline route.
    optimized_distance : float
        Total distance (miles) of the OR-Tools optimized route.

    Returns
    -------
    dict with keys: 'distance_saved_mi', 'pct_saved'
    """
    distance_saved = baseline_distance - optimized_distance
    pct_saved = (
        (distance_saved / baseline_distance * 100) if baseline_distance > 0 else 0.0
    )
    return {
        "distance_saved_mi": round(distance_saved, 4),
        "pct_saved": round(pct_saved, 2),
    }
