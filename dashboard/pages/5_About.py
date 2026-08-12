from __future__ import annotations

import streamlit as st

st.title("About This Project")

st.markdown(
    """
    **Waste Collection Route Optimizer** is a five-notebook workflow turned into a read-only dashboard.
    The app surfaces the final artifacts only; it does not rebuild clustering, priority scoring, or routing.
    """
)

st.markdown(
    """
    **Dataset source**
    - Wake County, NC municipal waste collection snapshot derived from a Kaggle-hosted dataset used in the notebooks.
    - The project explicitly documents that no true fill-level or sensor data exists in the source snapshot.
    """
)

st.markdown(
    """
    **Pipeline stages**
    - **NB01:** EDA and raw data inspection.
    - **NB02:** Preprocessing and feature engineering, including the rule-based priority score.
    - **NB03:** Spatial clustering with K-Means plus undersized-cluster merge post-processing.
    - **NB04:** Route optimization with OR-Tools for one TSP per cluster.
    - **NB05:** Dashboard preparation and artifact export.
    """
)

st.markdown(
    """
    **Key reframe**
    - The missing fill-level problem was transparently reframed into a documented, rule-based priority-score proxy.
    - That decision keeps the dashboard honest about what the data can and cannot support.
    """
)

st.markdown(
    """
    **Tech stack**
    - Python, pandas, scikit-learn, OR-Tools, Plotly, and Streamlit.
    - Shared domain logic lives in `src/` and is imported by the dashboard pages.
    """
)

st.markdown(
    """
    **Credit**
    - Prepared as part of the project implementation pipeline by the project intern with Copilot-assisted development.
    """
)
