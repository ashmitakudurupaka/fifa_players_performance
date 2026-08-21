# ⚽ World Cup 2026 Player Playing-Style Clustering & Dashboard

Unsupervised clustering project that segments 500+ World Cup 2026 outfield players into
data-driven **playing-style archetypes** using K-Means, with a full interactive
**Streamlit performance dashboard** on top.

**Live demo:** *(deploy `dashboard.py` to [Streamlit Community Cloud](https://share.streamlit.io) — free — and put the link here)*

---

## 🎯 Project Summary

| | |
|---|---|
| **Problem** | Group players by how they play, not just who they are, using only publicly available match statistics — no scouting labels or manual tagging. |
| **Approach** | Feature engineering (per-90 normalization) → outlier handling → StandardScaler → PCA → K-Means, with model selection validated by silhouette score across K values and alternative algorithms (Agglomerative, GMM). |
| **Result** | **Silhouette score improved from 0.47 (naive baseline) to 0.64** (+35% relative) — four clearly interpretable, statistically well-separated playing-style clusters. |
| **Output** | A reusable, filterable, interactive dashboard (Streamlit + Plotly) for exploring clusters, comparing individual players, and drilling into the underlying data. |

## 🧠 The Four Playing-Style Clusters

| Cluster | Profile | Typical Position Mix |
|---|---|---|
| 🛡️ **Reliable Defensive Regulars** | Near-constant starters (99.5% start rate), minimal goal involvement, virtually no cards | 52% DEF |
| 🔄 **Rotational Contributors** | Moderate involvement across every metric, lower start rate — squad depth | Balanced DEF/FWD/MID |
| 🟨 **Combative Enforcers** | Frequent starters, by far the highest card rate — physical, high-intensity players | 48% DEF, 45% MID |
| ⚡ **Attacking Impact Players** | Highest goal contribution per 90 by a wide margin, lower start rate — poachers/impact subs | 47% FWD |

## 📁 Repository Structure

```
├── fifa_playing_style_clustering.ipynb   # Full analysis: EDA → feature engineering → clustering → evaluation
├── dashboard.py                          # Streamlit interactive dashboard
├── player_clusters.csv                   # Exported clustered dataset (dashboard's data source)
├── requirements.txt
└── README.md
```

## 🛠️ Methodology

1. **Data audit** — identified that `shots`, `shots_on_target`, and `average_rating` were 100%
   missing in the source data and excluded them, rather than silently imputing or ignoring the issue.
2. **Feature engineering** — converted raw counting stats into per-90-minute rates
   (`goals_per90`, `assists_per90`, `cards_per90`) plus role-indicator features
   (`minutes_per_match`, `start_rate`) so playing time doesn't confound the clustering.
3. **Outlier handling** — capped per-90 statistics at the 99th percentile after discovering that
   small-sample players (e.g., 1 goal in 2 minutes) produced statistically meaningless values
   (`goals_per90 = 45`) that would otherwise distort K-Means centroids.
4. **Dimensionality reduction** — applied PCA (2 components, ~73% variance retained) after
   scaling, which measurably improved cluster separation.
5. **Model selection** — swept K from 2–8 using the elbow method and silhouette score, and
   cross-checked K-Means against Agglomerative Clustering and Gaussian Mixture Models to confirm
   K-Means was the right algorithm for this feature space.
6. **Validation & interpretation** — profiled each cluster's feature means, named them based on
   their statistical signature (not guesswork), and cross-tabulated against player position to
   sanity-check the results against footballing intuition.

## 🚀 Running It Yourself

```bash
pip install -r requirements.txt

# Re-run the full analysis (regenerates player_clusters.csv)
jupyter notebook fifa_playing_style_clustering.ipynb

# Launch the dashboard
streamlit run dashboard.py
```

## 📊 Dashboard Features

- **Overview** — interactive PCA cluster map, position mix, goals-vs-assists scatter
- **Cluster Profiles** — radar "fingerprint" charts, expandable cluster details with top players
- **Player Comparison** — side-by-side radar comparison of any two players
- **Player Explorer** — sortable, filterable, downloadable full dataset

## 🔮 Possible Extensions

- Incorporate event-level data (passes, tackles, duels, pressures) for genuinely tactical
  (rather than primarily output-based) style clusters
- Cross-validate cluster stability with bootstrapped resampling
- Add a "find similar players" recommendation feature using nearest-neighbor search in PCA space
- Deploy the dashboard publicly and add the live link here

---

*Built with pandas, scikit-learn, Plotly, seaborn, and Streamlit.*
