from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from utils.page_setup import (
    CLUSTER_COLORS,
    get_depot_coords,
    load_config,
    load_master_data,
)

st.set_page_config(
    page_title="Waste Collection Route Optimizer",
    page_icon="\U0001F69A",
    layout="wide",
)

cfg = load_config()
master = load_master_data().copy()
depot_lat, depot_lon = get_depot_coords()
route_stats = cfg["route_optimization"]
clustering_stats = cfg["clustering"]

st.sidebar.caption(
    "Pages: Priority Zones, Route Optimizer, Predict Zone Cluster, Model Performance, About. "
    "Use the page menu to explore the saved dashboard artifacts."
)

st.title("Waste Collection Route Optimizer")
st.write(
    "This dashboard presents the completed five-notebook pipeline as a read-only Streamlit app. "
    "The project intentionally reframed the missing fill-level problem into a documented, rule-based "
    "priority-score proxy, so every view is anchored to the same transparent operational inputs."
)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Zones", f"{int(route_stats['total_zones'])}")
col2.metric("Number of Clusters", f"{int(clustering_stats['n_clusters'])}")
col3.metric("Total Distance Saved", f"{float(route_stats['total_saved_mi']):.2f} mi")
col4.metric("Overall % Saved", f"{float(route_stats['overall_pct_saved']):.2f}%")

map_df = master[["objectid", "geo_point_X", "geo_point_Y", "kmeans_cluster", "priority_tier", "priority_score"]].copy()
map_df["cluster_label"] = map_df["kmeans_cluster"].astype(int).astype(str)

fig = px.scatter_mapbox(
    map_df,
    lat="geo_point_X",
    lon="geo_point_Y",
    color="cluster_label",
    color_discrete_sequence=CLUSTER_COLORS,
    hover_name="objectid",
    hover_data={
        "geo_point_X": ":.5f",
        "geo_point_Y": ":.5f",
        "priority_tier": True,
        "priority_score": ":.3f",
        "kmeans_cluster": True,
        "cluster_label": False,
    },
    zoom=9.4,
    height=650,
    title="All Zone Centroids by Final K-Means Cluster",
)
fig.update_layout(mapbox_style="open-street-map", margin={"l": 0, "r": 0, "t": 45, "b": 0})
fig.add_trace(
    go.Scattermapbox(
        lat=[depot_lat],
        lon=[depot_lon],
        mode="markers+text",
        marker={"size": 18, "color": "#ffd166", "symbol": "star"},
        text=["Assumed Depot"],
        textposition="top center",
        name="Assumed Depot",
        hovertemplate="Assumed depot centroid<extra></extra>",
    )
)

st.plotly_chart(fig, use_container_width=True)

st.markdown(
    """
    **Data source and assumption note**
    - Source dataset: [Kaggle](https://www.kaggle.com/datasets) waste collection snapshot used in the notebook pipeline.
    - Depot location is an assumed centroid of all 345 zones, not a real municipal facility.
    """
)
