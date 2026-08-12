from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from utils.page_setup import CLUSTER_COLORS, get_depot_coords, load_config, load_master_data, load_route_summary

st.title("Route Optimizer")

cfg = load_config()
master = load_master_data().copy()
summary = load_route_summary().copy().sort_values("cluster_id")
depot_lat, depot_lon = get_depot_coords()

cluster_ids = sorted(summary["cluster_id"].dropna().astype(int).unique().tolist())
selected_cluster = st.selectbox("Select cluster", cluster_ids, index=0)

cluster_summary = summary.loc[summary["cluster_id"].astype(int) == int(selected_cluster)].iloc[0]
cluster_zones = master.loc[master["kmeans_cluster"].astype(int) == int(selected_cluster)].copy()
cluster_zones = cluster_zones.sort_values("visit_order")

st.caption(
    "Baseline distance is the unsequenced CSV row order used as a neutral comparison, not the municipal driver route. "
    "The depot is an assumed centroid, not a real facility."
)

metric_cols = st.columns(5)
metric_cols[0].metric("Zone Count", f"{int(cluster_summary['zone_count'])}")
metric_cols[1].metric("Baseline Distance", f"{float(cluster_summary['baseline_distance_mi']):.2f} mi")
metric_cols[2].metric("Optimized Distance", f"{float(cluster_summary['optimized_distance_mi']):.2f} mi")
metric_cols[3].metric("Distance Saved", f"{float(cluster_summary['distance_saved_mi']):.2f} mi")
metric_cols[4].metric("Pct Saved", f"{float(cluster_summary['pct_saved']):.2f}%")

route_lat = [depot_lat] + cluster_zones["geo_point_X"].tolist() + [depot_lat]
route_lon = [depot_lon] + cluster_zones["geo_point_Y"].tolist() + [depot_lon]
route_labels = ["Depot"] + [f"Stop {int(v)}" for v in cluster_zones["visit_order"].tolist()] + ["Depot"]
route_hover = ["Assumed depot"] + [f"Visit order {int(v)} | cumulative {float(c):.2f} mi" for v, c in zip(cluster_zones["visit_order"], cluster_zones["cumulative_distance_mi"])] + ["Assumed depot"]

map_fig = go.Figure()
map_fig.add_trace(
    go.Scattermapbox(
        lat=route_lat,
        lon=route_lon,
        mode="lines+markers",
        line={"color": CLUSTER_COLORS[int(selected_cluster) % len(CLUSTER_COLORS)], "width": 4},
        marker={"size": 9, "color": CLUSTER_COLORS[int(selected_cluster) % len(CLUSTER_COLORS)]},
        text=route_labels,
        hovertext=route_hover,
        hovertemplate="%{hovertext}<extra></extra>",
        name=f"Cluster {selected_cluster} route",
    )
)
map_fig.add_trace(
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
map_fig.update_layout(
    mapbox={
        "style": "open-street-map",
        "center": {"lat": depot_lat, "lon": depot_lon},
        "zoom": 10,
    },
    height=650,
    margin={"l": 0, "r": 0, "t": 40, "b": 0},
    title=f"Optimized Route for Cluster {selected_cluster}",
)
st.plotly_chart(map_fig, use_container_width=True)

comparison = summary.copy().sort_values("cluster_id")
selected_mask = comparison["cluster_id"].astype(int) == int(selected_cluster)
baseline_colors = ["#7a7f8c" if not flag else "#ffd166" for flag in selected_mask]
optimized_colors = ["#4cc9f0" if not flag else "#f72585" for flag in selected_mask]

bar_fig = go.Figure()
bar_fig.add_bar(
    name="Baseline",
    x=comparison["cluster_id"].astype(int).astype(str),
    y=comparison["baseline_distance_mi"],
    marker_color=baseline_colors,
)
bar_fig.add_bar(
    name="Optimized",
    x=comparison["cluster_id"].astype(int).astype(str),
    y=comparison["optimized_distance_mi"],
    marker_color=optimized_colors,
)
bar_fig.update_layout(
    barmode="group",
    height=500,
    title="Baseline vs Optimized Distance by Cluster",
    xaxis_title="Cluster",
    yaxis_title="Distance (mi)",
)
st.plotly_chart(bar_fig, use_container_width=True)
