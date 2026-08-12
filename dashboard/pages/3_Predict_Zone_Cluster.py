from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.clustering import build_cluster_profile
from utils.page_setup import CLUSTER_COLORS, get_depot_coords, load_master_data, predict_cluster

st.title("Predict Zone Cluster")

master = load_master_data().copy()
depot_lat, depot_lon = get_depot_coords()
profile = build_cluster_profile(master, "kmeans_cluster")

with st.form("predict_cluster_form"):
    lat = st.number_input("Latitude", value=float(depot_lat), format="%.6f")
    lon = st.number_input("Longitude", value=float(depot_lon), format="%.6f")
    submitted = st.form_submit_button("Predict cluster")

if submitted:
    cluster_id = predict_cluster(lat, lon)
    st.success(f"Predicted final cluster_id: {cluster_id}")

    cluster_key = str(cluster_id)
    if cluster_key in profile.index:
        row = profile.loc[cluster_key]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Zone Count", f"{int(row['zone_count'])}")
        c2.metric("Avg Priority Score", f"{float(row['avg_priority']):.3f}")
        c3.metric("Common Day", str(row['common_day']))
        c4.metric("Common Cycle", str(row['common_cycle']))

    map_df = master.copy()
    map_df["cluster_label"] = map_df["kmeans_cluster"].astype(int).astype(str)
    fig = px.scatter_mapbox(
        map_df,
        lat="geo_point_X",
        lon="geo_point_Y",
        color="cluster_label",
        color_discrete_sequence=CLUSTER_COLORS,
        hover_name="objectid",
        zoom=9.4,
        height=650,
        title="Existing Cluster Layout with New Point Overlay",
    )
    fig.add_trace(
        go.Scattermapbox(
            lat=[lat],
            lon=[lon],
            mode="markers+text",
            marker={"size": 20, "color": "#ffffff", "symbol": "star"},
            text=[f"Predicted cluster {cluster_id}"],
            textposition="top center",
            name="New point",
            hovertemplate="New coordinate<extra></extra>",
        )
    )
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
    fig.update_layout(mapbox_style="open-street-map", margin={"l": 0, "r": 0, "t": 45, "b": 0})
    st.plotly_chart(fig, use_container_width=True)

st.caption(
    "This assigns a new hypothetical coordinate to the nearest existing saved K-Means cluster. "
    "It does not re-run clustering or re-optimize any route."
)
