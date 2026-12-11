import json

import numpy as np
import pandas as pd
from scipy import stats

import market_data

with open("pagerank_results.json", "r") as f:
    pr_df = pd.DataFrame(json.load(f))
print(pr_df)

# same window as scrape_india.py, plus NIFTY 50 as the market benchmark (shared price cache)
returns, _ = market_data.load_returns("2020-01-01", "2024-12-31")

# beta = cov(stock, market) / var(market), both with the same ddof
nifty_returns = returns["^NSEI"]
market_variance = nifty_returns.var(ddof=1)
betas = {t: returns[t].cov(nifty_returns) / market_variance for t in pr_df["ticker"]}
beta_df = pd.DataFrame(list(betas.items()), columns=["ticker", "beta"])

merged = pr_df.merge(beta_df, on="ticker")
print(merged.sort_values("pagerank", ascending=False).round(4).to_string(index=False))

# Hypothesis: more central stocks (higher PageRank) carry more market risk (higher beta).
# Test with a simple OLS regression of beta on PageRank across all stocks.
res = stats.linregress(merged["pagerank"], merged["beta"])
print(f"\nn = {len(merged)}")
print(f"Slope: {res.slope:.4f}")
print(f"R-squared: {res.rvalue ** 2:.4f}")
print(f"P-value: {res.pvalue:.4f}")

# Many stocks have no edges and share the same PageRank, so also check a rank correlation.
rho, rho_p = stats.spearmanr(merged["pagerank"], merged["beta"])
print(f"Spearman rho: {rho:.4f} (p = {rho_p:.4f})")

if res.pvalue < 0.05:
    print("\nPageRank and beta are significantly related at the 5% level.")
else:
    # With n = 19 (9 tied scores) the test has little power: absence of evidence, not evidence of absence.
    print("\nNo evidence at the 5% level that PageRank and beta are related "
          "(small sample; see robustness.py for threshold, market-adjusted and out-of-sample checks).")
