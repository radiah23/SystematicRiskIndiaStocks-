import csv

import market_data

# 19 NSE large caps across 7 sectors (defined once in market_data.py)
tickers = market_data.TICKERS

# 5 years of daily returns, 2020-2024, from the shared price cache (downloaded once)
returns, _ = market_data.load_returns("2020-01-01", "2024-12-31")
returns = returns[tickers]

# pairwise correlation between the stocks' daily returns
correlation_matrix = returns.corr()
print(correlation_matrix.round(3))

threshold = 0.5
# collect undirected edges: one row per pair whose |correlation| clears the threshold
edges = []
cols = correlation_matrix.columns
for i in range(len(cols)):
    for j in range(i + 1, len(cols)):
        weight = correlation_matrix.iloc[i, j]
        if abs(weight) > threshold:
            edges.append((cols[i], cols[j], round(float(weight), 4)))

print(f"Total edges: {len(edges)} of {len(cols) * (len(cols) - 1) // 2} possible pairs")
print(edges[:10])

with open("edges.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["stock_a", "stock_b", "weight"])
    writer.writerows(edges)

# write every stock, so stocks with no edges still appear in the network
with open("nodes.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["ticker"])
    for t in cols:
        writer.writerow([t])
