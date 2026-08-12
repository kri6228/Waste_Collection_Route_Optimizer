from __future__ import annotations

import plotly.express as px
import streamlit as st

from utils.page_setup import PRIORITY_TIER_COLORS, load_master_data

st.title("Priority Zones")

master = load_master_data().copy()

st.sidebar.header("Filters")
priority_options = sorted(master["priority_tier"].dropna().astype(str).unique().tolist())
day_options = sorted(master["day"].dropna().astype(str).unique().tolist())
cycle_options = sorted(master["cycle"].dropna().astype(str).unique().tolist())
cluster_options = sorted(master["kmeans_cluster"].dropna().astype(int).unique().tolist())

selected_priority = st.sidebar.multiselect("Priority tier", priority_options, default=priority_options)
selected_day = st.sidebar.multiselect("Day", day_options, default=day_options)
selected_cycle = st.sidebar.multiselect("Cycle", cycle_options, default=cycle_options)
selected_clusters = st.sidebar.multiselect("K-Means cluster", cluster_options, default=cluster_options)

mask = (
    master["priority_tier"].astype(str).isin(selected_priority)
    & master["day"].astype(str).isin(selected_day)
    & master["cycle"].astype(str).isin(selected_cycle)
    & master["kmeans_cluster"].astype(int).isin(selected_clusters)
)
filtered = master.loc[mask].copy()
filtered = filtered.sort_values(["priority_score", "objectid"], ascending=[False, True])

if filtered.empty:
    st.warning("No zones match the current filters.")
    st.stop()

st.caption(
    "Priority score is a rule-based composite proxy, not a predicted fill level. "
    "See src/feature_engineering.py compute_priority_score for the normalized inputs and weights."
)

st.subheader(f"Filtered zones: {len(filtered)}")
st.dataframe(
    filtered[["objectid", "priority_score", "priority_tier", "day", "cycle", "square_miles", "kmeans_cluster", "n_streams_collected"]],
    use_container_width=True,
    hide_index=True,
)

map_fig = px.scatter_mapbox(
    filtered,
    lat="geo_point_X",
    lon="geo_point_Y",
    color="priority_tier",
    color_discrete_map=PRIORITY_TIER_COLORS,
    hover_name="objectid",
    hover_data={
        "priority_score": ":.3f",
        "square_miles": ":.2f",
        "day": True,
        "cycle": True,
        "kmeans_cluster": True,
        "geo_point_X": ":.5f",
        "geo_point_Y": ":.5f",
    },
    zoom=9.4,
    height=600,
    title="Zone Priority Map",
)
map_fig.update_layout(mapbox_style="open-street-map", margin={"l": 0, "r": 0, "t": 45, "b": 0})
st.plotly_chart(map_fig, use_container_width=True)

priority_counts = filtered.groupby("priority_tier").size().reindex(["Low", "Medium", "High"], fill_value=0).reset_index(name="count")
count_fig = px.bar(
    priority_counts,
    x="priority_tier",
    y="count",
    color="priority_tier",
    color_discrete_map=PRIORITY_TIER_COLORS,
    title="Zone Count by Priority Tier",
)
count_fig.update_layout(showlegend=False)
st.plotly_chart(count_fig, use_container_width=True)
