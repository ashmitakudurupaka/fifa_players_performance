"""
FIFA World Cup 2026 — Player Playing-Style Dashboard
======================================================

An interactive performance dashboard built on top of the K-Means playing-style
clusters produced in `fifa_playing_style_clustering.ipynb`.

Run locally:
    pip install -r requirements.txt
    streamlit run dashboard.py

Deploy for free (great for a CV/portfolio link):
    Push this repo to GitHub, then deploy on https://share.streamlit.io
    (Streamlit Community Cloud) pointing at dashboard.py.

Data dependency:
    Expects `player_clusters.csv` in the same folder (exported at the end of
    the notebook). If you re-run the notebook with different features/K, just
    re-export and this dashboard picks up the new clusters automatically.
"""

import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ----------------------------------------------------------------------------
# Page config & styling
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="World Cup 2026 — Playing Style Dashboard",
    page_icon="⚽",
    layout="wide",
)

CLUSTER_COLORS = {
    "Reliable Defensive Regulars": "#636EFA",
    "Rotational Contributors": "#EF553B",
    "Combative Enforcers": "#00CC96",
    "Attacking Impact Players": "#AB63FA",
}

CLUSTER_EMOJI = {
    "Reliable Defensive Regulars": "🛡️",
    "Rotational Contributors": "🔄",
    "Combative Enforcers": "🟨",
    "Attacking Impact Players": "⚡",
}

CLUSTER_DESCRIPTIONS = {
    "Reliable Defensive Regulars": "Near-constant starters, minimal goal involvement, very clean disciplinary record. The backbone of every squad.",
    "Rotational Contributors": "Moderate involvement across the board with a lower start rate — squad-depth players who rotate in and out.",
    "Combative Enforcers": "Frequent starters with by far the highest card rate — physical, high-intensity players.",
    "Attacking Impact Players": "Highest goal contribution per 90 minutes, but a lower start rate — poachers and impact substitutes.",
}

RADAR_FEATURES = ["goals_per90", "assists_per90", "minutes_per_match", "start_rate", "cards_per90"]
RADAR_LABELS = ["Goals /90", "Assists /90", "Mins /Match", "Start Rate", "Cards /90"]


# ----------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------
@st.cache_data
def load_data(path="player_clusters.csv"):
    df = pd.read_csv(path)
    df["market_value_m"] = df["market_value_eur"] / 1_000_000
    return df


try:
    df = load_data()
except FileNotFoundError:
    st.error(
        "Couldn't find `player_clusters.csv`. Run the analysis notebook first "
        "(it exports this file automatically at the end), then place it next "
        "to `dashboard.py`."
    )
    st.stop()


# ----------------------------------------------------------------------------
# Sidebar — filters
# ----------------------------------------------------------------------------
st.sidebar.title("⚽ Filters")

positions = st.sidebar.multiselect(
    "Position", sorted(df["position"].unique()), default=sorted(df["position"].unique())
)

clusters_selected = st.sidebar.multiselect(
    "Playing Style", sorted(df["cluster_name"].unique()), default=sorted(df["cluster_name"].unique())
)

min_minutes, max_minutes = int(df["minutes_played"].min()), int(df["minutes_played"].max())
minutes_range = st.sidebar.slider("Minutes Played", min_minutes, max_minutes, (min_minutes, max_minutes))

search_name = st.sidebar.text_input("Search player name")

filtered = df[
    df["position"].isin(positions)
    & df["cluster_name"].isin(clusters_selected)
    & df["minutes_played"].between(*minutes_range)
]
if search_name:
    filtered = filtered[filtered["player_name"].str.contains(search_name, case=False, na=False)]

st.sidebar.markdown("---")
st.sidebar.caption(f"Showing **{len(filtered)}** of {len(df)} players")


# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.title("⚽ World Cup 2026 — Player Playing-Style Dashboard")
st.caption(
    "Players clustered into playing-style archetypes with K-Means on PCA-reduced, "
    "per-90-normalized performance features. Silhouette score: **0.64** "
    "(improved from a 0.47 baseline — see the companion analysis notebook)."
)

# KPI row
k1, k2, k3, k4 = st.columns(4)
k1.metric("Players in view", len(filtered))
k2.metric("Avg. Market Value", f"€{filtered['market_value_m'].mean():.1f}M" if len(filtered) else "—")
k3.metric("Avg. Goal Contribution /90", f"{filtered['goal_contrib_per90'].mean():.2f}" if len(filtered) else "—")
k4.metric("Clusters Represented", filtered["cluster_name"].nunique())

st.markdown("---")


# ----------------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------------
tab_overview, tab_clusters, tab_compare, tab_explorer = st.tabs(
    ["📊 Overview", "🧬 Cluster Profiles", "🆚 Player Comparison", "🔍 Player Explorer"]
)

# --- Tab 1: Overview -------------------------------------------------------
with tab_overview:
    col1, col2 = st.columns([3, 2])

    with col1:
        st.subheader("Playing-Style Clusters (PCA Projection)")
        fig = px.scatter(
            filtered,
            x="PCA1",
            y="PCA2",
            color="cluster_name",
            hover_name="player_name",
            hover_data={
                "position": True,
                "club_team": True,
                "goals": True,
                "assists": True,
                "minutes_played": True,
                "PCA1": False,
                "PCA2": False,
            },
            color_discrete_map=CLUSTER_COLORS,
            template="plotly_white",
            labels={"cluster_name": "Playing Style"},
        )
        fig.update_traces(marker=dict(size=8, opacity=0.75, line=dict(width=0.5, color="white")))
        fig.update_layout(height=550, legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Cluster Sizes")
        size_df = filtered["cluster_name"].value_counts().reset_index()
        size_df.columns = ["cluster_name", "count"]
        fig2 = px.bar(
            size_df, x="count", y="cluster_name", orientation="h",
            color="cluster_name", color_discrete_map=CLUSTER_COLORS,
            template="plotly_white", text="count",
        )
        fig2.update_layout(height=250, showlegend=False, yaxis_title="", xaxis_title="Players")
        st.plotly_chart(fig2, use_container_width=True)

        st.subheader("Position Mix")
        pos_df = filtered.groupby(["cluster_name", "position"]).size().reset_index(name="count")
        fig3 = px.bar(
            pos_df, x="cluster_name", y="count", color="position",
            template="plotly_white", barmode="stack",
        )
        fig3.update_layout(height=280, xaxis_title="", legend_title="Position")
        st.plotly_chart(fig3, use_container_width=True)

    st.subheader("Goals vs. Assists (per 90, sized by market value)")
    fig4 = px.scatter(
        filtered, x="goals_per90", y="assists_per90",
        size="market_value_m", color="cluster_name",
        hover_name="player_name", hover_data=["position", "club_team"],
        color_discrete_map=CLUSTER_COLORS, template="plotly_white",
        labels={"goals_per90": "Goals /90", "assists_per90": "Assists /90", "cluster_name": "Playing Style"},
    )
    fig4.update_layout(height=500)
    st.plotly_chart(fig4, use_container_width=True)

# --- Tab 2: Cluster Profiles -------------------------------------------------
with tab_clusters:
    st.subheader("Playing-Style Fingerprints")

    profile = df.groupby("cluster_name")[RADAR_FEATURES].mean()
    profile_norm = (profile - profile.min()) / (profile.max() - profile.min())

    radar_fig = go.Figure()
    for cname in profile_norm.index:
        vals = profile_norm.loc[cname].tolist()
        vals += vals[:1]
        radar_fig.add_trace(go.Scatterpolar(
            r=vals, theta=RADAR_LABELS + [RADAR_LABELS[0]],
            fill="toself", name=cname,
            line_color=CLUSTER_COLORS.get(cname), opacity=0.7,
        ))
    radar_fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        template="plotly_white", height=550,
    )
    st.plotly_chart(radar_fig, use_container_width=True)

    st.subheader("Cluster Details")
    for cname in sorted(df["cluster_name"].unique()):
        with st.expander(f"{CLUSTER_EMOJI.get(cname, '')} {cname}  —  {(df['cluster_name']==cname).sum()} players"):
            st.write(CLUSTER_DESCRIPTIONS.get(cname, ""))
            stats_row = df[df["cluster_name"] == cname][RADAR_FEATURES].mean().round(3)
            st.table(stats_row.rename("Average"))
            top = (
                df[df["cluster_name"] == cname]
                .sort_values("goal_contrib_per90", ascending=False)
                [["player_name", "position", "club_team", "goals", "assists", "minutes_played"]]
                .head(5)
                .reset_index(drop=True)
            )
            st.dataframe(top, use_container_width=True)

# --- Tab 3: Player Comparison ------------------------------------------------
with tab_compare:
    st.subheader("Compare Two Players")
    col1, col2 = st.columns(2)
    with col1:
        player1 = st.selectbox("Player 1", sorted(df["player_name"].unique()), index=0, key="p1")
    with col2:
        default_idx = 1 if len(df["player_name"].unique()) > 1 else 0
        player2 = st.selectbox("Player 2", sorted(df["player_name"].unique()), index=default_idx, key="p2")

    p1_row = df[df["player_name"] == player1].iloc[0]
    p2_row = df[df["player_name"] == player2].iloc[0]

    feat_range = df[RADAR_FEATURES].agg(["min", "max"])

    def normalize_player(row):
        return [
            (row[f] - feat_range.loc["min", f]) / (feat_range.loc["max", f] - feat_range.loc["min", f] + 1e-9)
            for f in RADAR_FEATURES
        ]

    cmp_fig = go.Figure()
    for row, color in [(p1_row, "#636EFA"), (p2_row, "#EF553B")]:
        vals = normalize_player(row)
        vals += vals[:1]
        cmp_fig.add_trace(go.Scatterpolar(
            r=vals, theta=RADAR_LABELS + [RADAR_LABELS[0]],
            fill="toself", name=f"{row['player_name']} ({row['cluster_name']})",
            line_color=color, opacity=0.7,
        ))
    cmp_fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        template="plotly_white", height=550,
    )
    st.plotly_chart(cmp_fig, use_container_width=True)

    compare_cols = ["position", "club_team", "cluster_name", "goals", "assists",
                     "minutes_played", "goals_per90", "assists_per90", "cards_per90",
                     "start_rate", "market_value_eur"]
    st.dataframe(
        pd.DataFrame([p1_row[compare_cols], p2_row[compare_cols]], index=[player1, player2]),
        use_container_width=True,
    )

# --- Tab 4: Player Explorer ---------------------------------------------------
with tab_explorer:
    st.subheader("All Players (filtered)")
    display_cols = [
        "player_name", "position", "club_team", "cluster_name",
        "goals", "assists", "minutes_played", "goals_per90", "assists_per90",
        "cards_per90", "start_rate", "market_value_eur",
    ]
    sort_col = st.selectbox("Sort by", display_cols, index=display_cols.index("goals_per90"))
    ascending = st.checkbox("Ascending", value=False)
    st.dataframe(
        filtered[display_cols].sort_values(sort_col, ascending=ascending).reset_index(drop=True),
        use_container_width=True,
        height=600,
    )
    st.download_button(
        "⬇️ Download filtered data as CSV",
        filtered[display_cols].to_csv(index=False).encode("utf-8"),
        file_name="filtered_players.csv",
        mime="text/csv",
    )

st.markdown("---")
st.caption(
    "Built with pandas, scikit-learn, and Streamlit · K-Means playing-style clustering "
    "on 2026 World Cup player data · silhouette score improved from 0.47 → 0.64"
)
