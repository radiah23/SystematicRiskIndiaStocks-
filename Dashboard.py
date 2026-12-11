import json
import math
from pathlib import Path

import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA_DIR = Path(__file__).resolve().parent

# ---------- palette (validated: categorical slots 1-3, all-pairs, light surface) ----------
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
UNLINKED = "#b3b3b3"
CLUSTER_COLORS = ["#257de0", "#f47230", "#00b894"]  # blue, orange, aqua (fixed order)

NAMES = {
    "HDFCBANK.NS": "HDFC Bank", "ICICIBANK.NS": "ICICI Bank", "SBIN.NS": "State Bank of India",
    "KOTAKBANK.NS": "Kotak Mahindra Bank", "TCS.NS": "TCS", "INFY.NS": "Infosys",
    "WIPRO.NS": "Wipro", "HCLTECH.NS": "HCL Tech", "RELIANCE.NS": "Reliance Industries",
    "ONGC.NS": "ONGC", "POWERGRID.NS": "Power Grid", "HINDUNILVR.NS": "Hindustan Unilever",
    "ITC.NS": "ITC", "NESTLEIND.NS": "Nestlé India", "SUNPHARMA.NS": "Sun Pharma",
    "DRREDDY.NS": "Dr. Reddy's", "CIPLA.NS": "Cipla", "BHARTIARTL.NS": "Bharti Airtel",
    "MARUTI.NS": "Maruti Suzuki",
}
SECTORS = {
    "HDFCBANK.NS": "Banking", "ICICIBANK.NS": "Banking", "SBIN.NS": "Banking",
    "KOTAKBANK.NS": "Banking", "TCS.NS": "IT", "INFY.NS": "IT", "WIPRO.NS": "IT",
    "HCLTECH.NS": "IT", "RELIANCE.NS": "Energy", "ONGC.NS": "Energy",
    "POWERGRID.NS": "Utilities", "HINDUNILVR.NS": "Consumer staples",
    "ITC.NS": "Consumer staples", "NESTLEIND.NS": "Consumer staples",
    "SUNPHARMA.NS": "Pharma", "DRREDDY.NS": "Pharma", "CIPLA.NS": "Pharma",
    "BHARTIARTL.NS": "Telecom", "MARUTI.NS": "Autos",
}


def short(t):
    return t.replace(".NS", "")


# ---------- data ----------
with open(DATA_DIR / "pagerank_results.json", "r") as f:
    pr_df = pd.DataFrame(json.load(f))
edges_df = pd.read_csv(DATA_DIR / "edges.csv")
pr = dict(zip(pr_df["ticker"], pr_df["pagerank"]))

G = nx.Graph()
G.add_nodes_from(pr_df["ticker"])
for _, row in edges_df.iterrows():
    G.add_edge(row["stock_a"], row["stock_b"], weight=abs(row["weight"]))

# clusters = connected components with >= 2 stocks, largest / most central first
components = [c for c in nx.connected_components(G) if len(c) > 1]
components.sort(key=lambda c: (-len(c), -sum(pr[n] for n in c)))
unlinked = sorted((n for n in G.nodes if G.degree(n) == 0), key=lambda n: NAMES.get(n, n))


def cluster_label(nodes):
    sectors = {SECTORS.get(n, "Mixed") for n in nodes}
    return sectors.pop() if len(sectors) == 1 else "Mixed"


clusters = []  # (label, color, members)
for i, comp in enumerate(components):
    color = CLUSTER_COLORS[i] if i < len(CLUSTER_COLORS) else UNLINKED
    members = sorted(comp, key=lambda n: -pr[n])
    clusters.append((cluster_label(comp), color, members))

node_cluster = {n: (label, color) for label, color, members in clusters for n in members}
for n in unlinked:
    node_cluster[n] = ("No strong link", UNLINKED)

# ---------- layout: each cluster on its own ring, unlinked stocks in a row below ----------
pos = {}
k = len(clusters)
spacing = 3.0
for i, (_, _, members) in enumerate(clusters):
    cx = (i - (k - 1) / 2) * spacing
    cy = 1.2
    m = len(members)
    r = 0.0 if m == 1 else 0.75 if m == 2 else 0.85
    start = math.pi if m == 2 else math.pi / 4
    for j, n in enumerate(members):
        a = start + 2 * math.pi * j / m
        pos[n] = (cx + r * math.cos(a), cy + r * math.sin(a))

row_width = max(spacing * (k - 1), 1) + 1.6
for j, n in enumerate(unlinked):
    x = -row_width / 2 + row_width * j / max(len(unlinked) - 1, 1)
    pos[n] = (x, -1.1)

max_pr = max(pr.values())


def node_size(score):
    return 14 + 34 * math.sqrt(score / max_pr)  # area-proportional


# ---------- network figure ----------
fig = go.Figure()

# edges: width and opacity scale with correlation
weights = [d["weight"] for _, _, d in G.edges(data=True)]
w_lo, w_hi = (min(weights), max(weights)) if weights else (0, 1)
mid_x, mid_y, mid_text = [], [], []
for a, b, d in G.edges(data=True):
    t = (d["weight"] - w_lo) / ((w_hi - w_lo) or 1)
    (x0, y0), (x1, y1) = pos[a], pos[b]
    fig.add_trace(go.Scatter(
        x=[x0, x1], y=[y0, y1], mode="lines",
        line=dict(width=1.5 + 4 * t, color=f"rgba(110,110,110,{0.25 + 0.5 * t:.2f})"),
        hoverinfo="skip", showlegend=False,
    ))
    mid_x.append((x0 + x1) / 2)
    mid_y.append((y0 + y1) / 2)
    mid_text.append(f"{NAMES[a]} – {NAMES[b]}<br>Correlation ρ = {d['weight']:.2f}")

# invisible hover targets at edge midpoints
fig.add_trace(go.Scatter(
    x=mid_x, y=mid_y, mode="markers",
    marker=dict(size=14, color="rgba(0,0,0,0)"),
    hovertext=mid_text, hoverinfo="text", showlegend=False,
))

# nodes, one trace per group so the legend names each group
groups = [(label, color, members) for label, color, members in clusters]
if unlinked:
    groups.append(("No strong link", UNLINKED, unlinked))
for label, color, members in groups:
    fig.add_trace(go.Scatter(
        x=[pos[n][0] for n in members],
        y=[pos[n][1] for n in members],
        mode="markers+text",
        name=label,
        text=[short(n) for n in members],
        textposition="bottom center",
        textfont=dict(size=12, color=TEXT),
        marker=dict(
            size=[node_size(pr[n]) for n in members],
            color=color,
            opacity=1,
            line=dict(width=2, color="#ffffff"),
        ),
        hovertext=[
            f"<b>{NAMES[n]}</b> ({short(n)})<br>Sector: {SECTORS.get(n, '-')}"
            f"<br>PageRank: {pr[n]:.3f}<br>Links: {G.degree(n)}"
            for n in members
        ],
        hoverinfo="text",
    ))

# direct group labels
for i, (label, color, members) in enumerate(clusters):
    xs = [pos[n][0] for n in members]
    ys = [pos[n][1] for n in members]
    fig.add_annotation(
        x=sum(xs) / len(xs), y=max(ys) + 0.55, text=f"<b>{label}</b>",
        showarrow=False, font=dict(size=14, color=TEXT),
    )
if unlinked:
    fig.add_annotation(
        x=0, y=-0.45, text="No correlation above 0.5 with any other stock",
        showarrow=False, font=dict(size=12, color=TEXT_2),
    )

fig.update_layout(
    height=520,
    margin=dict(l=10, r=10, t=30, b=10),
    plot_bgcolor="#ffffff",
    paper_bgcolor="#ffffff",
    font=dict(color=TEXT),
    hovermode="closest",
    hoverlabel=dict(bgcolor="#ffffff", font_color=TEXT, bordercolor=GRID),
    legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0,
                font=dict(size=12, color=TEXT_2)),
    xaxis=dict(visible=False, range=[-row_width / 2 - 0.6, row_width / 2 + 0.6]),
    yaxis=dict(visible=False, range=[-1.55, 2.6], scaleanchor="x", scaleratio=1),
)

# ---------- ranking bar chart ----------
rank = pr_df.sort_values("pagerank", ascending=True)
bar = go.Figure(go.Bar(
    x=rank["pagerank"],
    y=[NAMES[t] for t in rank["ticker"]],
    orientation="h",
    marker=dict(color=[node_cluster[t][1] for t in rank["ticker"]], cornerradius=4),
    hovertext=[f"<b>{NAMES[t]}</b><br>PageRank: {pr[t]:.3f}<br>{node_cluster[t][0]}"
               for t in rank["ticker"]],
    hoverinfo="text",
))
bar.update_layout(
    height=520,
    bargap=0.35,
    showlegend=False,
    margin=dict(l=10, r=20, t=30, b=40),
    plot_bgcolor="#ffffff",
    paper_bgcolor="#ffffff",
    font=dict(color=TEXT),
    hoverlabel=dict(bgcolor="#ffffff", font_color=TEXT, bordercolor=GRID),
    xaxis=dict(title=dict(text="PageRank score", font=dict(color=TEXT_2)),
               gridcolor=GRID, zeroline=False, tickfont=dict(color=TEXT_2)),
    yaxis=dict(tickfont=dict(size=12, color=TEXT), automargin=True, ticksuffix='  '),
)

# ---------- page ----------
st.set_page_config(page_title="SysRisk-SA", layout="wide")
st.title("SysRisk-SA")
st.markdown(
    "<span style='color:#666'>Can correlation-network centrality rank which Indian large caps "
    "will lose most in the next market sell-off?</span>",
    unsafe_allow_html=True,
)
st.markdown(
    "**Key finding:** no. In a purged walk-forward learning-to-rank test (37 quarterly queries, "
    "2015–2024), plain **beta** ranks next-year downside risk best (NDCG@5 0.89 vs 0.54 random). "
    "The best network ranker reaches 0.80, and adding network features to Ridge or LambdaMART "
    "makes them *worse*. Centrality on raw correlations mostly re-measures market exposure."
)
PLOT_CONFIG = {"displayModeBar": False}
FAMILY_COLORS = {"Network": CLUSTER_COLORS[0], "Baseline": CLUSTER_COLORS[1],
                 "Learned": CLUSTER_COLORS[2]}


def load_json(name):
    path = DATA_DIR / name
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def base_layout(fig, height):
    fig.update_layout(
        height=height, plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", font=dict(color=TEXT),
        hoverlabel=dict(bgcolor="#ffffff", font_color=TEXT, bordercolor=GRID),
        margin=dict(l=10, r=20, t=30, b=40),
    )
    return fig


tab_net, tab_rank, tab_rob = st.tabs(["Network (2020–2024)", "Ranking evaluation", "Robustness"])

# ======================= network tab =======================
with tab_net:
    top = pr_df.iloc[pr_df["pagerank"].idxmax()]["ticker"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Stocks", G.number_of_nodes())
    c2.metric("Strong links (|ρ| > 0.5)", G.number_of_edges())
    c3.metric("Clusters", len(clusters))
    c4.metric("Most central", NAMES[top])

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Correlation network")
        st.caption(
            "Two stocks are linked when their daily returns have a correlation above 0.5. "
            "Thicker lines mean stronger correlation; bigger circles mean higher PageRank. "
            "Hover a line or circle for details."
        )
        st.plotly_chart(fig, width="stretch", theme=None, config=PLOT_CONFIG)
    with right:
        st.subheader("Centrality ranking")
        st.caption("Weighted PageRank, colored by cluster. Scores sum to 1.")
        st.plotly_chart(bar, width="stretch", theme=None, config=PLOT_CONFIG)

    st.subheader("All stocks")
    table = pd.DataFrame({
        "Stock": [NAMES[t] for t in pr_df["ticker"]],
        "Ticker": [short(t) for t in pr_df["ticker"]],
        "Sector": [SECTORS.get(t, "-") for t in pr_df["ticker"]],
        "Cluster": [node_cluster[t][0] for t in pr_df["ticker"]],
        "Links": [G.degree(t) for t in pr_df["ticker"]],
        "PageRank": pr_df["pagerank"],
    }).sort_values("PageRank", ascending=False).reset_index(drop=True)
    table.index = table.index + 1
    st.dataframe(
        table,
        width="stretch",
        height=35 * (len(table) + 1) + 3,
        column_config={
            "PageRank": st.column_config.ProgressColumn(
                "PageRank", format="%.3f", min_value=0.0, max_value=float(max_pr)),
        },
    )

# ======================= ranking tab =======================
with tab_rank:
    rk = load_json("ranking_results.json")
    if rk is None or "dev_summary" not in rk:
        st.warning("Run `python ranking.py --holdout` to generate ranking_results.json.")
    else:
        cfg = rk["config"]
        METRICS = {"ndcg5": "NDCG@5", "spearman": "Spearman ρ", "precision5": "Precision@5",
                   "top5_excess_loss": "Top-5 excess loss (% per day)"}

        st.subheader("Learning to rank next year's systemic risk")
        st.caption(
            f"Each quarter is a query and the 19 stocks are the items. Features come from the "
            f"{cfg['lookback_years']} years before the query date; the label is the next "
            f"{cfg['horizon_months']} months' MES (average loss on the NIFTY's worst 5% of days), "
            f"graded 0–4 by quintile. Models score a query only after training on queries whose "
            f"label window had already ended (purged walk-forward). Design and hyperparameters were "
            f"fixed on the development queries; the 2025 holdout was scored once."
        )

        c1, c2 = st.columns([1, 1])
        with c1:
            split = st.radio(
                "Evaluation set",
                ["dev", "holdout"],
                horizontal=True,
                format_func=lambda k: (f"Development ({cfg['dev_queries']} queries, "
                                       f"{cfg['dev_eval'][0][:4]}–{cfg['dev_eval'][1][:4]})"
                                       if k == "dev" else
                                       f"Holdout ({cfg['holdout_queries']} queries, 2025)"),
            )
        with c2:
            metric = st.radio("Metric", list(METRICS), horizontal=True, format_func=METRICS.get)

        summary = rk["dev_summary"] if split == "dev" else rk.get("holdout_summary")
        rand = rk["random"] if split == "dev" else (rk.get("random_holdout") or rk["random"])
        if not summary:
            st.warning("Holdout not scored yet: run `python ranking.py --holdout`.")
        else:
            summ = pd.DataFrame(summary).sort_values(metric, ascending=True)
            interval_kind = summ["interval"].iloc[0]
            if split == "holdout":
                st.warning(
                    f"Only {cfg['holdout_queries']} overlapping quarterly queries (about one "
                    "independent year): bars show the min–max range, not a confidence interval. "
                    "Read this as a check for a regime change, not as a new ranking of methods."
                )

            dot = go.Figure()
            for fam, color in FAMILY_COLORS.items():
                sub = summ[summ["family"] == fam]
                lo = sub[f"{metric}_ci"].map(lambda c: c[0])
                hi = sub[f"{metric}_ci"].map(lambda c: c[1])
                dot.add_trace(go.Scatter(
                    x=sub[metric], y=sub["ranker"], mode="markers", name=fam,
                    marker=dict(size=11, color=color, line=dict(width=2, color="#ffffff")),
                    error_x=dict(type="data", symmetric=False, array=hi - sub[metric],
                                 arrayminus=sub[metric] - lo, color=color, thickness=2, width=0),
                    hovertext=[f"<b>{r}</b><br>{METRICS[metric]}: {v:.3f}<br>{interval_kind}: "
                               f"{l:.3f} to {h:.3f}" for r, v, l, h in zip(sub["ranker"], sub[metric], lo, hi)],
                    hoverinfo="text",
                ))
            dot.add_vline(x=rand[metric], line=dict(color=TEXT_2, width=1, dash="dot"))
            dot.add_annotation(x=rand[metric], y=0, yref="paper", yanchor="bottom", xanchor="left",
                               xshift=4, text="random", showarrow=False, font=dict(size=11, color=TEXT_2))
            base_layout(dot, 560)
            dot.update_layout(
                legend=dict(orientation="h", y=1.04, x=1, xanchor="right", font=dict(color=TEXT_2)),
                xaxis=dict(title=dict(text=f"Mean {METRICS[metric]} across queries ({interval_kind})",
                                      font=dict(color=TEXT_2)),
                           gridcolor=GRID, zeroline=False, tickfont=dict(color=TEXT_2)),
                yaxis=dict(automargin=True, ticksuffix="  ", tickfont=dict(size=12, color=TEXT),
                           categoryorder="array", categoryarray=summ["ranker"].tolist()),
            )

            # permutation importance (development only)
            imp = pd.DataFrame(rk["importance"]).sort_values("perm_ndcg_drop")
            imp_fig = go.Figure(go.Bar(
                x=imp["perm_ndcg_drop"], y=imp["label"], orientation="h",
                marker=dict(color=[FAMILY_COLORS["Network"] if g == "Network" else FAMILY_COLORS["Baseline"]
                                   for g in imp["group"]], cornerradius=4),
                hovertext=[f"<b>{l}</b> ({g} feature)<br>NDCG@5 drop when shuffled: {v:+.4f}"
                           f"<br>Ridge coefficient: {c:+.3f}"
                           for l, g, v, c in zip(imp["label"], imp["group"], imp["perm_ndcg_drop"], imp["ridge_coef"])],
                hoverinfo="text",
            ))
            imp_fig.add_vline(x=0, line=dict(color=TEXT_2, width=1))
            base_layout(imp_fig, 560)
            imp_fig.update_layout(
                bargap=0.35,
                xaxis=dict(title=dict(text="Drop in NDCG@5 when the feature is shuffled",
                                      font=dict(color=TEXT_2)),
                           gridcolor=GRID, zeroline=False, tickfont=dict(color=TEXT_2)),
                yaxis=dict(automargin=True, ticksuffix="  ", tickfont=dict(size=12, color=TEXT)),
            )

            l, r = st.columns([3, 2], gap="large")
            with l:
                st.markdown(f"**Ranking quality by method** ({'development' if split == 'dev' else 'holdout'})")
                st.plotly_chart(dot, width="stretch", theme=None, config=PLOT_CONFIG)
            with r:
                st.markdown("**What LambdaMART relies on** (development, permutation importance)")
                st.caption("Orange = market features, blue = network features. "
                           "Negative = the model does better without it.")
                st.plotly_chart(imp_fig, width="stretch", theme=None, config=PLOT_CONFIG)

            def fmt_ci(c, signed=False):
                return f"{c[0]:+.3f} to {c[1]:+.3f}" if signed else f"{c[0]:.3f} to {c[1]:.3f}"

            tbl = summ.sort_values("ndcg5", ascending=False)
            st.dataframe(pd.DataFrame({
                "Ranker": tbl["ranker"],
                "Type": tbl["family"],
                "NDCG@5": tbl["ndcg5"].round(3),
                f"NDCG@5 {interval_kind}": tbl["ndcg5_ci"].map(fmt_ci),
                "Spearman ρ": tbl["spearman"].round(3),
                "Precision@5": tbl["precision5"].round(3),
                "Top-5 excess loss": tbl["top5_excess_loss"].round(3),
                "NDCG@5 − Beta": tbl["ndcg5_vs_beta"].round(3),
                f"− Beta {interval_kind}": tbl["ndcg5_vs_beta_ci"].map(lambda c: fmt_ci(c, True)),
                "Win rate vs Beta": tbl["win_rate_vs_beta"].round(2),
            }), width="stretch", hide_index=True, height=35 * (len(tbl) + 1) + 3)
            st.caption(
                f"Random ranking: NDCG@5 = {rand['ndcg5']:.3f}, Precision@5 = {rand['precision5']:.3f}. "
                "Top-5 excess loss = realised MES of the predicted top 5 minus the average stock "
                "(% per day; higher means the ranking found the stocks that really fell more). "
                f"Development intervals: moving-block bootstrap over queries (blocks of "
                f"{cfg['query_block']} quarters, because 12-month labels overlap)."
            )

            if split == "dev":
                d = {row["ranker"]: row for row in summary}
                st.info(
                    f"**Beta is the ranker to beat** (NDCG@5 {d['Beta']['ndcg5']:.3f}). "
                    f"The best learned model, Ridge on market features, reaches "
                    f"{d['Ridge (market features only)']['ndcg5']:.3f} and does not beat it. "
                    f"**Adding network features hurts both models** (Ridge "
                    f"{d['Ridge (market features only)']['ndcg5']:.3f} → {d['Ridge (all features)']['ndcg5']:.3f}, "
                    f"LambdaMART {d['LambdaMART (market features only)']['ndcg5']:.3f} → "
                    f"{d['LambdaMART (all features)']['ndcg5']:.3f}), and network features alone are "
                    f"well below beta."
                )

            # per-query NDCG over time for three representative rankers
            pq = pd.DataFrame(rk["dev_per_query"] + rk.get("holdout_per_query", []))
            pq["date"] = pd.to_datetime(pq["date"])
            show = [("Beta", FAMILY_COLORS["Baseline"]), ("LambdaMART (all features)", FAMILY_COLORS["Learned"]),
                    ("PageRank (full network)", FAMILY_COLORS["Network"])]
            ts = go.Figure()
            hold_start = pd.Timestamp(cfg["holdout_eval"][0])
            for name, color in show:
                d_ = pq[pq["ranker"] == name].sort_values("date")[["date", "ndcg5"]]
                # break the line across the embargo gap between development and holdout
                gap = pd.DataFrame({"date": [hold_start - pd.Timedelta(days=1)], "ndcg5": [None]})
                d_ = pd.concat([d_[d_["date"] < hold_start], gap, d_[d_["date"] >= hold_start]])
                ts.add_trace(go.Scatter(
                    x=d_["date"], y=d_["ndcg5"], mode="lines+markers", name=name, connectgaps=False,
                    line=dict(color=color, width=2), marker=dict(size=6, color=color),
                    hovertemplate=f"{name}<br>%{{x|%Y-%m}}: NDCG@5 %{{y:.3f}}<extra></extra>",
                ))
            ts.add_vrect(x0=cfg["holdout_eval"][0], x1=pd.Timestamp(cfg["holdout_eval"][1]) + pd.Timedelta(days=45),
                         fillcolor="#efefef", line_width=0, layer="below")
            ts.add_annotation(x=cfg["holdout_eval"][0], y=1.02, yref="paper", xanchor="left",
                              text="holdout", showarrow=False, font=dict(size=11, color=TEXT_2))
            ts.add_hline(y=rk["random"]["ndcg5"], line=dict(color=TEXT_2, width=1, dash="dot"))
            base_layout(ts, 340)
            ts.update_layout(
                legend=dict(orientation="h", y=1.12, x=0, font=dict(color=TEXT_2)),
                xaxis=dict(gridcolor=GRID, tickfont=dict(color=TEXT_2)),
                yaxis=dict(title=dict(text="NDCG@5", font=dict(color=TEXT_2)), range=[0, 1.02],
                           tickformat=".1f", automargin=True, ticksuffix=" ",
                           gridcolor=GRID, zeroline=False, tickfont=dict(color=TEXT_2)),
            )
            st.markdown("**Ranking quality per query** (query date = start of the 12-month label window; "
                        "dotted line = random; the 2024-Q2 to Q4 queries are left out because their "
                        "labels run into the holdout period)")
            st.plotly_chart(ts, width="stretch", theme=None, config=PLOT_CONFIG)

        # ---------- leaderboard ----------
        st.subheader("Leaderboard: predicted risk for the next 12 months")
        st.caption(
            f"Ranks as of {cfg['leaderboard_asof']}, from features over {cfg['leaderboard_window']}. "
            f"Learned models are trained on all {cfg['leaderboard_train_queries']} queries with a "
            f"complete label. Bars are 90% intervals from a moving-block bootstrap of trading days "
            f"({cfg['n_boot_days']} resamples of {cfg['day_block']}-day blocks)."
        )
        lb_names = list(rk["leaderboard"].keys())
        choice = st.selectbox("Ranker", lb_names, index=lb_names.index("LambdaMART (all features)")
                              if "LambdaMART (all features)" in lb_names else 0)
        lb = pd.DataFrame(rk["leaderboard"][choice])
        lb["name"] = lb["ticker"].map(NAMES)
        fam = ("Learned" if choice.startswith(("Ridge", "LambdaMART"))
                           else "Network" if choice.startswith("PageRank") else "Baseline")

        forest = go.Figure()
        forest.add_trace(go.Scatter(
            x=lb["rank"], y=lb["name"], mode="markers",
            marker=dict(size=11, color=FAMILY_COLORS[fam], line=dict(width=2, color="#ffffff")),
            error_x=dict(type="data", symmetric=False,
                         array=lb["rank_hi"] - lb["rank"], arrayminus=lb["rank"] - lb["rank_lo"],
                         color="#9c9c9c", thickness=3, width=0),
            hovertext=[f"<b>{r.name}</b><br>Rank {r.rank:g} (90% interval {r.rank_lo:g}–{r.rank_hi:g})"
                       for r in lb.itertuples()],
            hoverinfo="text", showlegend=False,
        ))
        base_layout(forest, 710)
        forest.update_layout(
            xaxis=dict(title=dict(text="Rank (1 = highest predicted risk)", font=dict(color=TEXT_2)),
                       range=[0.5, len(lb) + 0.5], dtick=1, gridcolor=GRID, zeroline=False,
                       tickfont=dict(color=TEXT_2)),
            yaxis=dict(autorange="reversed", automargin=True, ticksuffix="  ",
                       tickfont=dict(size=12, color=TEXT)),
        )
        fl, fr = st.columns([3, 2], gap="large")
        with fl:
            st.plotly_chart(forest, width="stretch", theme=None, config=PLOT_CONFIG)
        with fr:
            st.dataframe(
                pd.DataFrame({
                    "Rank": lb["rank"], "Stock": lb["name"], "Sector": lb["ticker"].map(SECTORS),
                    "90% CI": [f"{a:g}–{b:g}" for a, b in zip(lb["rank_lo"], lb["rank_hi"])],
                }),
                width="stretch", hide_index=True, height=710,
                column_config={"Rank": st.column_config.NumberColumn(width="small"),
                               "Sector": st.column_config.TextColumn(width="medium")},
            )

# ======================= robustness tab =======================
with tab_rob:
    rob = load_json("robustness_results.json")
    if rob is None:
        st.warning("Run `python robustness.py` to generate robustness_results.json.")
    else:
        st.subheader("Robustness checks (2020–2024)")
        st.caption(
            "Spearman correlation between PageRank and each stock's risk, across the 19 stocks. "
            "Market-adjusted networks remove each stock's NIFTY exposure before correlating. "
            "MES is the average loss on the NIFTY's worst 5% of days."
        )

        def fmt(cell):
            return "–" if cell is None else f"{cell[0]:+.2f} (p = {cell[1]:.2f})"

        sweep = pd.DataFrame(rob["sweep"])
        sweep = pd.DataFrame({
            "Correlation": sweep["correlation"],
            "Network": sweep["network"],
            "Links": sweep["edges"],
            "Cross-sector": sweep["cross_sector"],
            "Unlinked": sweep["unlinked"],
            "Top 3 by PageRank": sweep["top3"].replace("-", "–"),
            "ρ with beta": sweep["rho_beta"].map(fmt),
            "ρ with MES": sweep["rho_mes"].map(fmt),
        })
        st.dataframe(sweep, width="stretch", hide_index=True)

        oos = rob["out_of_sample"]
        ll = rob["lead_lag"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Java vs networkx (max diff)", f"{rob['java_vs_networkx_max_abs_diff']:.0e}")
        k2.metric("ρ(PageRank, weighted degree)", f"{rob['pagerank_vs_strength_spearman'][0]:.2f}")
        k3.metric("Out-of-sample ρ with beta", f"{oos['threshold_0.5']['rho_beta'][0]:+.2f}",
                  help=f"Network built on {oos['train']}, beta measured on {oos['test']}; "
                       f"p = {oos['threshold_0.5']['rho_beta'][1]:.2f}")
        k4.metric("Lead-lag links (market-adjusted)",
                  f"{len(ll['market_adjusted'])} of {ll['pairs_tested']}")

        st.info(
            "Centrality from raw correlations moves with market risk mostly because it re-measures "
            "exposure to the market itself. After removing the market, the bank cluster disappears, "
            "the link vanishes or reverses, and a 2020–2022 network does not predict 2023–2024 risk."
        )
