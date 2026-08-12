from __future__ import annotations

import plotly.express as px
import streamlit as st

from utils.page_setup import get_depot_coords, load_config, load_master_data, load_route_summary

st.title("Model Performance")

cfg = load_config()
master = load_master_data().copy()
summary = load_route_summary().copy().sort_values("cluster_id")
depot_lat, depot_lon = get_depot_coords()

route_stats = cfg["route_optimization"]
clustering_stats = cfg["clustering"]

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Zones", f"{int(route_stats['total_zones'])}")
k2.metric("Number of Clusters", f"{int(clustering_stats['n_clusters'])}")
k3.metric("Total Distance Saved", f"{float(route_stats['total_saved_mi']):.2f} mi")
k4.metric("Overall % Saved", f"{float(route_stats['overall_pct_saved']):.2f}%")

st.subheader("Route Summary Table")
st.dataframe(summary, use_container_width=True, hide_index=True)

pct_fig = px.bar(
    summary.sort_values("pct_saved", ascending=False),
    x="cluster_id",
    y="pct_saved",
    color="pct_saved",
    color_continuous_scale="Turbo",
    title="Percent Distance Saved by Cluster",
)
pct_fig.update_layout(xaxis_title="Cluster", yaxis_title="Percent Saved", coloraxis_showscale=False)
st.plotly_chart(pct_fig, use_container_width=True)

zone_fig = px.bar(
    summary.sort_values("cluster_id"),
    x="cluster_id",
    y="zone_count",
    title="Zone Count by Cluster",
)
zone_fig.update_layout(xaxis_title="Cluster", yaxis_title="Zone Count")
st.plotly_chart(zone_fig, use_container_width=True)

with st.expander("Methodology & Assumptions", expanded=False):
    st.markdown(
        f"""
        - Depot is assumed: the marker shows the centroid of all 345 zones, not a real municipal facility.
        - Baseline is neutral: the saved baseline distance comes from an unsequenced CSV row order, not the real municipal route.
        - Priority score is a rule-based composite proxy, not a fill-level prediction.
        - Route solving used OR-Tools PATH_CHEAPEST_ARC with GUIDED_LOCAL_SEARCH and a 12-second per-cluster time limit.
        """
    )
