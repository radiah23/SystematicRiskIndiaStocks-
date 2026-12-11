"""
Robustness checks for the SysRisk-SA results.

1. Verify the Java PageRank against networkx.
2. Show how close PageRank is to weighted degree (strength) on an undirected graph.
3. Threshold sweep (0.4 / 0.5 / 0.6) on raw and market-adjusted correlations.
4. Minimum spanning tree (no threshold; every stock connected).
5. Out-of-sample test: build the network on 2020-2022, measure risk on 2023-2024.
6. Compare centrality with a downside systemic-risk measure (MES), not only beta.
7. Directed lead-lag network: does stock A's return today predict stock B's tomorrow?
   (Bonferroni-corrected), which is what a directed PageRank would need.

Writes robustness_results.json (read by Dashboard.py) and prints a summary.
"""
import csv
import json

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats

import market_data

DAMPING = 0.85
THRESHOLDS = [0.4, 0.5, 0.6]
TAIL = 0.05  # MES: the market's worst 5% of days

SECTOR = {
    "HDFCBANK.NS": "Banking", "ICICIBANK.NS": "Banking", "SBIN.NS": "Banking",
    "KOTAKBANK.NS": "Banking", "TCS.NS": "IT", "INFY.NS": "IT", "WIPRO.NS": "IT",
    "HCLTECH.NS": "IT", "RELIANCE.NS": "Energy", "ONGC.NS": "Energy",
    "POWERGRID.NS": "Utilities", "HINDUNILVR.NS": "Consumer staples",
    "ITC.NS": "Consumer staples", "NESTLEIND.NS": "Consumer staples",
    "SUNPHARMA.NS": "Pharma", "DRREDDY.NS": "Pharma", "CIPLA.NS": "Pharma",
    "BHARTIARTL.NS": "Telecom", "MARUTI.NS": "Autos",
}

# ---------------- data ----------------
with open("nodes.csv") as f:
    tickers = [row["ticker"] for row in csv.DictReader(f)]
with open("pagerank_results.json") as f:
    java_pr = {d["ticker"]: d["pagerank"] for d in json.load(f)}

returns, _ = market_data.load_returns("2020-01-01", "2024-12-31")
market = returns["^NSEI"]
stocks = returns[tickers]


# ---------------- helpers ----------------
def threshold_graph(corr, threshold):
    G = nx.Graph()
    G.add_nodes_from(corr.columns)
    cols = list(corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            w = corr.iloc[i, j]
            if abs(w) > threshold:
                G.add_edge(cols[i], cols[j], weight=abs(w))
    return G


def mst_graph(corr):
    # Mantegna (1999) distance: d = sqrt(2 (1 - rho))
    full = nx.Graph()
    cols = list(corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            rho = corr.iloc[i, j]
            full.add_edge(cols[i], cols[j], distance=np.sqrt(2 * (1 - rho)), weight=abs(rho))
    return nx.minimum_spanning_tree(full, weight="distance")


def pagerank(G):
    return nx.pagerank(G, alpha=DAMPING, weight="weight", tol=1e-12, max_iter=10_000)


def betas(stock_rets, mkt):
    var = mkt.var(ddof=1)
    return {t: stock_rets[t].cov(mkt) / var for t in stock_rets.columns}


def mes(stock_rets, mkt, tail=TAIL):
    """Marginal Expected Shortfall: mean stock return on the market's worst `tail` days."""
    bad_days = mkt <= mkt.quantile(tail)
    return {t: stock_rets.loc[bad_days, t].mean() for t in stock_rets.columns}


def market_residuals(stock_rets, mkt):
    """Remove each stock's market exposure: r_i - (alpha_i + beta_i * r_m)."""
    out = {}
    for t in stock_rets.columns:
        slope, intercept, *_ = stats.linregress(mkt, stock_rets[t])
        out[t] = stock_rets[t] - (intercept + slope * mkt)
    return pd.DataFrame(out)


def spearman(a, b, keys):
    x = [a[k] for k in keys]
    y = [b[k] for k in keys]
    if np.ptp(x) < 1e-12 or np.ptp(y) < 1e-12:
        return None  # a network with no links gives every stock the same score
    rho, p = stats.spearmanr(x, y)
    return round(float(rho), 3), round(float(p), 3)


def lead_lag_edges(rets, alpha=0.05):
    """Directed edges a -> b where corr(r_a[t], r_b[t+1]) is significant after Bonferroni."""
    cols = list(rets.columns)
    n_tests = len(cols) * (len(cols) - 1)
    edges = []
    for a in cols:
        x = rets[a].to_numpy()[:-1]
        for b in cols:
            if a == b:
                continue
            r, p = stats.pearsonr(x, rets[b].to_numpy()[1:])
            if p < alpha / n_tests:
                edges.append((a.replace(".NS", ""), b.replace(".NS", ""), round(float(r), 3)))
    return edges


def top(scores, k=3):
    return [t.replace(".NS", "") for t, _ in sorted(scores.items(), key=lambda x: -x[1])[:k]]


results = {}
full_beta = betas(stocks, market)
# MES is a loss measure: more negative = worse. Flip the sign so "higher = riskier".
full_mes = {t: -v for t, v in mes(stocks, market).items()}

# ---------------- 1. Java vs networkx ----------------
G_main = nx.Graph()
G_main.add_nodes_from(tickers)
with open("edges.csv") as f:
    for row in csv.DictReader(f):
        G_main.add_edge(row["stock_a"], row["stock_b"], weight=abs(float(row["weight"])))
nx_pr = pagerank(G_main)
max_diff = max(abs(nx_pr[t] - java_pr[t]) for t in tickers)
results["java_vs_networkx_max_abs_diff"] = max_diff

# ---------------- 2. PageRank vs weighted degree ----------------
strength = dict(G_main.degree(weight="weight"))
results["pagerank_vs_strength_spearman"] = spearman(nx_pr, strength, tickers)

# ---------------- 3 + 4. threshold sweep and MST, raw vs market-adjusted ----------------
corr_raw = stocks.corr()
corr_resid = market_residuals(stocks, market).corr()  # residual correlations

rows = []
for label, corr in [("Raw returns", corr_raw), ("Market-adjusted", corr_resid)]:
    networks = [(f"|ρ| > {th}", threshold_graph(corr, th)) for th in THRESHOLDS]
    networks.append(("MST", mst_graph(corr)))
    for name, G in networks:
        pr = pagerank(G)
        rows.append({
            "correlation": label,
            "network": name,
            "edges": G.number_of_edges(),
            "cross_sector": sum(1 for a, b in G.edges() if SECTOR[a] != SECTOR[b]),
            "unlinked": sum(1 for n in G if G.degree(n) == 0),
            "top3": ", ".join(top(pr)) if G.number_of_edges() else "-",
            "rho_beta": spearman(pr, full_beta, tickers),
            "rho_mes": spearman(pr, full_mes, tickers),
        })
results["sweep"] = rows

# ---------------- 5. out-of-sample ----------------
train = returns.loc[:"2022-12-31"]
test = returns.loc["2023-01-01":]
G_train = threshold_graph(train[tickers].corr(), 0.5)
pr_train = pagerank(G_train)
G_train_mst = mst_graph(train[tickers].corr())
pr_train_mst = pagerank(G_train_mst)
test_beta = betas(test[tickers], test["^NSEI"])
test_mes = {t: -v for t, v in mes(test[tickers], test["^NSEI"]).items()}
results["out_of_sample"] = {
    "train": f"{train.index.min().date()} to {train.index.max().date()}",
    "test": f"{test.index.min().date()} to {test.index.max().date()}",
    "threshold_0.5": {"rho_beta": spearman(pr_train, test_beta, tickers),
                      "rho_mes": spearman(pr_train, test_mes, tickers)},
    "mst": {"rho_beta": spearman(pr_train_mst, test_beta, tickers),
            "rho_mes": spearman(pr_train_mst, test_mes, tickers)},
}

# ---------------- 7. directed lead-lag ----------------
resid = market_residuals(stocks, market)
results["lead_lag"] = {
    "pairs_tested": len(tickers) * (len(tickers) - 1),
    "raw": lead_lag_edges(stocks),
    "market_adjusted": lead_lag_edges(resid),
}

with open("robustness_results.json", "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

# ---------------- print ----------------
print(f"1. Java vs networkx PageRank, max abs difference: {max_diff:.2e}")
r, p = results["pagerank_vs_strength_spearman"]
print(f"2. Spearman(PageRank, weighted degree) = {r} (p = {p})")
print("\n3-4. Threshold sweep and MST  (Spearman ρ, p) against full-sample beta and MES")
print(pd.DataFrame(rows).to_string(index=False))
oos = results["out_of_sample"]
print(f"\n5. Out-of-sample: network on {oos['train']}, risk on {oos['test']}")
for k in ("threshold_0.5", "mst"):
    print(f"   {k:14s} beta: {oos[k]['rho_beta']}   MES: {oos[k]['rho_mes']}")
ll = results["lead_lag"]
neg = sum(1 for e in ll["raw"] if e[2] < 0)
print(f"\n7. Lead-lag links (of {ll['pairs_tested']} directed pairs, Bonferroni p < 0.05):")
print(f"   raw returns: {len(ll['raw'])} ({neg} negative)   market-adjusted: {len(ll['market_adjusted'])}"
      f" {ll['market_adjusted']}")
print("\nResults written to robustness_results.json")
