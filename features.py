"""
Risk measures and network features, shared by ranking.py, robustness.py and the tests.

Every function takes a window of past daily returns and returns one value per stock,
so computing features "as of" a date can only ever see data before that date.
"""
import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats

DAMPING = 0.85
MES_TAIL = 0.05     # MES: the market's worst 5% of days
TAIL_NET = 0.10     # tail network: the market's worst 10% of days (enough days to correlate)
THRESHOLD = 0.5


# ---------------- classic risk measures ----------------
def beta(r, m):
    var = m.var(ddof=1)
    return pd.Series({t: r[t].cov(m) / var for t in r.columns})


def downside_beta(r, m):
    down = m < 0
    return beta(r.loc[down], m.loc[down])


def mes(r, m, tail=MES_TAIL):
    """Marginal Expected Shortfall, sign-flipped: higher = bigger loss on the market's worst days."""
    bad = m <= m.quantile(tail)
    return -r.loc[bad].mean()


def max_drawdown(r):
    wealth = (1 + r).cumprod()
    return -(wealth / wealth.cummax() - 1).min()


def residuals(r, m):
    """Remove each stock's market exposure: r_i - (alpha_i + beta_i * r_m)."""
    out = {}
    for t in r.columns:
        slope, intercept, *_ = stats.linregress(m, r[t])
        out[t] = r[t] - (intercept + slope * m)
    return pd.DataFrame(out)


# ---------------- network centrality ----------------
def correlation_graph(corr, threshold=None):
    """Undirected graph, weight |rho|; with a threshold, keep only |rho| > threshold."""
    G = nx.Graph()
    G.add_nodes_from(corr.columns)
    cols = list(corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            w = abs(corr.iloc[i, j])
            if threshold is None or w > threshold:
                G.add_edge(cols[i], cols[j], weight=w)
    return G


def pagerank(G):
    return pd.Series(nx.pagerank(G, alpha=DAMPING, weight="weight", tol=1e-12, max_iter=10_000))


def pagerank_from_corr(corr, threshold=None):
    return pagerank(correlation_graph(corr, threshold))


# ---------------- feature table ----------------
NETWORK_FEATURES = ["pagerank_t05", "pagerank_full", "pagerank_tail", "pagerank_resid"]
MARKET_FEATURES = ["beta", "downside_beta", "volatility", "past_mes", "max_drawdown",
                   "corr_market", "momentum", "log_traded_value"]
FEATURES = MARKET_FEATURES + NETWORK_FEATURES

FEATURE_LABELS = {
    "beta": "Beta", "downside_beta": "Downside beta", "volatility": "Volatility",
    "past_mes": "Past MES", "max_drawdown": "Max drawdown", "corr_market": "Correlation with NIFTY",
    "momentum": "Momentum (trailing return)", "log_traded_value": "Size (traded value)",
    "pagerank_t05": "PageRank (|ρ| > 0.5)", "pagerank_full": "PageRank (full network)",
    "pagerank_tail": "PageRank (tail days)", "pagerank_resid": "PageRank (market-adjusted)",
}


def build_features(r, m, traded_value):
    """One row per stock, one column per feature, from a window of past data only.

    Higher value = predicted riskier for every feature except momentum, whose direction
    is left for the learned models to decide.
    """
    corr = r.corr()
    bad = m <= m.quantile(TAIL_NET)
    f = pd.DataFrame({
        "beta": beta(r, m),
        "downside_beta": downside_beta(r, m),
        "volatility": r.std(),
        "past_mes": mes(r, m),
        "max_drawdown": max_drawdown(r),
        "corr_market": r.corrwith(m),
        "momentum": (1 + r).prod() - 1,
        "log_traded_value": np.log(traded_value.mean()),
        "pagerank_t05": pagerank_from_corr(corr, THRESHOLD),
        "pagerank_full": pagerank_from_corr(corr),
        "pagerank_tail": pagerank_from_corr(r.loc[bad].corr()),
        "pagerank_resid": pagerank_from_corr(residuals(r, m).corr()),
    })
    return f.loc[r.columns, FEATURES]
