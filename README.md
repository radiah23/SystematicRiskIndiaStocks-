# SysRisk-SA: Learning to Rank Systemic Risk in Indian Equities

**Can correlation-network centrality rank which Indian large caps will lose the most in the next market sell-off, and does it beat plain beta?**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Java](https://img.shields.io/badge/Java-ED8B00?logo=openjdk&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-LambdaMART-2E8B57)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)

The project builds a correlation network of 19 NSE large caps and scores each stock's centrality with a PageRank engine written from scratch in Java. It then frames systemic-risk ranking as a **learning-to-rank problem**. Each quarter is a query, the 19 stocks are the items, and the label is how much each stock lost on the market's worst days over the next 12 months. Network rankers, classic risk baselines, Ridge and LambdaMART are compared under a purged walk-forward evaluation with a final untouched holdout.

## Key findings

1. **Plain beta ranks next-year downside risk best.** Over 37 quarterly queries (2015–2024) it scores NDCG@5 0.889 (bootstrap 95% CI 0.857–0.923), against 0.542 for a random ranking.
2. **Learned rankers match beta but do not beat it.** Ridge on market features scores 0.881. Its difference from beta is −0.008, 95% CI −0.019 to +0.006.
3. **Network features make the models worse.** In the ablation, adding the four PageRank features lowers Ridge from 0.881 to 0.852 and LambdaMART from 0.865 to 0.849. Shuffling most network features *improves* LambdaMART, which means they add noise the model fits.
4. **The reason: centrality on raw correlations mostly re-measures market exposure.** After removing each stock's NIFTY exposure, the bank cluster disappears and so does the link between centrality and risk (see [Robustness](#robustness-checks-robustnesspy)).
5. **The 2025 holdout looks like a regime change.** Over 4 queries, beta falls to 0.479 (about random), while size (0.753) and the learned models (0.61–0.66) hold up. With 4 overlapping queries this is a warning sign, not a new ranking of methods.

---

## The ranking problem

| | |
|---|---|
| **Query** | A quarter-start date *t*, every quarter from 2012-01 to 2025-10 |
| **Items** | 19 NSE large caps across banking, IT, energy, utilities, consumer staples, pharma, telecom and autos |
| **Features** | 12 per stock, computed only from the 2 years before *t*, then rank-normalised within the query: beta, downside beta, volatility, past MES, max drawdown, correlation with the NIFTY, momentum, size (log traded value), and four PageRank variants (0.5-threshold network, full network, worst-10%-days network, market-adjusted network) |
| **Label** | MES over [*t*, *t* + 12 months): the stock's average return on the NIFTY's worst 5% of days, sign-flipped so higher = riskier. Relevance grade 0–4 = quintile within the query |
| **Metrics** | NDCG@5 (primary), Spearman ρ, precision@5, and top-5 excess loss: realised MES of the predicted top 5 minus the average stock, in % per day |
| **Models** | Every feature alone as a rule-based ranker; Ridge (pointwise, on label percentiles); LambdaMART (LightGBM `lambdarank`, listwise). Each learned model is trained on all features, market features only, and network features only |

### Leakage controls

- **Features look only backward.** `features.build_features` receives only the 2-year window before *t*. `tests/test_ranking.py` overwrites every return on or after *t* with noise and checks that the features don't change. It also checks the reverse for labels.
- **Purged walk-forward.** To score query *t*, a model trains only on queries whose 12-month label window had **ended** by *t*. Quarterly queries with 12-month labels overlap, so training on the previous quarter's query would leak 9 months of the test label.
- **Embargo before the holdout.** The 2024-Q2 to Q4 queries are not evaluated, because their labels run into the holdout period.
- **Fixed design, one holdout run.** Features, models, hyperparameters and metrics were chosen on the development queries only (2015-01 to 2024-01). The 2025 holdout (4 queries, labels running into 2026) is scored only by `python ranking.py --holdout`, and it was run once, after the design was frozen.
- **No look-ahead in size.** Size is average daily traded value, not market cap, because yfinance only has today's share count (HDFC Bank's 2023 merger alone would leak).
- **Same data everywhere.** `market_data.py` downloads prices once into `data/`, and every script reads that cache, so results don't drift with yfinance's re-adjusted prices.

## Results (`ranking.py`)

**Development: 37 quarterly queries, 2015-01 to 2024-01.** Intervals are a moving-block bootstrap over queries (blocks of 4 quarters, because labels overlap). Random ranking: NDCG@5 0.542, precision@5 0.26.

| Ranker | Type | NDCG@5 (95% CI) | Spearman ρ | Precision@5 | Top-5 excess loss | NDCG@5 − beta (95% CI) |
|---|---|---|---|---|---|---|
| **Beta** | Baseline | **0.889** (0.857–0.923) | **0.669** | 0.659 | 0.764 | – |
| Ridge, market features | Learned | 0.881 (0.852–0.915) | 0.653 | 0.659 | 0.757 | −0.008 (−0.019 to +0.006) |
| Downside beta | Baseline | 0.867 (0.820–0.910) | 0.614 | 0.616 | 0.694 | −0.022 (−0.052 to +0.004) |
| LambdaMART, market features | Learned | 0.865 (0.818–0.913) | 0.595 | 0.627 | 0.687 | −0.024 (−0.056 to +0.006) |
| Correlation with NIFTY | Baseline | 0.857 (0.812–0.898) | 0.596 | 0.659 | **0.782** | −0.032 (−0.064 to −0.007) |
| Ridge, all features | Learned | 0.852 (0.826–0.899) | 0.626 | 0.659 | 0.748 | −0.036 (−0.068 to +0.008) |
| Past MES | Baseline | 0.850 (0.828–0.881) | 0.608 | 0.600 | 0.642 | −0.039 (−0.062 to −0.012) |
| LambdaMART, all features | Learned | 0.849 (0.808–0.886) | 0.577 | 0.616 | 0.612 | −0.040 (−0.082 to −0.006) |
| Size (traded value) | Baseline | 0.847 (0.814–0.882) | 0.517 | 0.643 | 0.710 | −0.042 (−0.081 to −0.002) |
| PageRank, full network | Network | 0.796 (0.752–0.849) | 0.478 | 0.524 | 0.538 | −0.093 (−0.123 to −0.060) |
| LambdaMART, network features | Learned | 0.790 (0.752–0.833) | 0.405 | 0.492 | 0.475 | −0.099 (−0.131 to −0.062) |
| Ridge, network features | Learned | 0.770 (0.729–0.821) | 0.408 | 0.486 | 0.446 | −0.119 (−0.154 to −0.074) |
| PageRank, \|ρ\| > 0.5 (original method) | Network | 0.698 (0.646–0.757) | 0.331 | 0.421 | 0.323 | −0.190 (−0.248 to −0.128) |
| PageRank, market-adjusted | Network | 0.624 (0.551–0.709) | 0.155 | 0.330 | 0.244 | −0.265 (−0.344 to −0.183) |

Volatility, max drawdown and PageRank on tail days are in `ranking_results.json` and the dashboard; all score below 0.73.

**Ablation (NDCG@5):**

| Feature set | Ridge | LambdaMART |
|---|---|---|
| Market features only | **0.881** | **0.865** |
| All features | 0.852 | 0.849 |
| Network features only | 0.770 | 0.790 |

**Permutation importance (LambdaMART, drop in NDCG@5 when a feature is shuffled within a query).** Correlation with the NIFTY (0.047) and beta (0.036) carry the model. The best network feature, full-network PageRank, adds 0.003. Market-adjusted PageRank (−0.011) and tail-day PageRank (−0.010) have negative importance: the model does better without them.

Two observations from this table:

- **Ridge beats LambdaMART here.** That is expected with 170–850 training rows (9 to 45 queries of 19 stocks) and a signal that is close to linear in beta. The tree model's extra capacity mostly buys variance. LambdaMART runs fixed, conservative settings (300 trees, learning rate 0.03, 7 leaves, row and column subsampling), which were not tuned on the evaluation queries.
- **Removing the threshold is the best single improvement to PageRank** (0.698 → 0.796). The 0.5-threshold network leaves 9 stocks tied at the minimum score, which a ranking metric punishes.

**Holdout: 4 quarterly queries, 2025-01 to 2025-10, scored once.** The intervals are min–max ranges, not confidence intervals. Random ranking: NDCG@5 0.546.

| Ranker | NDCG@5 (range) | NDCG@5 − beta |
|---|---|---|
| Size (traded value) | 0.753 (0.515–0.901) | +0.274 |
| Ridge, all features | 0.660 (0.646–0.690) | +0.181 |
| LambdaMART, all features | 0.619 (0.555–0.692) | +0.140 |
| PageRank, full network | 0.521 (0.356–0.739) | +0.042 |
| Beta | 0.479 (0.368–0.736) | – |
| PageRank, \|ρ\| > 0.5 | 0.434 (0.210–0.846) | −0.045 |

In 2025–26, the stocks that fell most on bad market days were *not* the high-beta ones, so beta dropped to about random. The learned models, which spread weight across several features, held up better, and size did best. With 4 overlapping queries (about one independent year), none of these differences is reliable. It is evidence of a regime change and an argument for model averaging or monitoring, not a reversal of the development result.

**Leaderboard (dashboard).** The *Ranking evaluation* tab ranks all 19 stocks for the 12 months after 2026-12-01, using features from the previous 2 years. Learned models are trained on all 56 labelled queries. Every rank has a 90% interval from a moving-block bootstrap of trading days (300 resamples of 20-day blocks). The intervals are wide: only the top few and bottom few positions are clearly separated.

## Design decisions and trade-offs

- **Why learning to rank and not regression?** The use case is "which names should a risk desk watch first", so what matters is the order, especially at the top. NDCG@5 rewards getting the riskiest names right, and LambdaMART optimises it directly. Ridge on percentile labels is the pointwise baseline.
- **Why MES as the label?** It measures what systemic risk means in practice: losses on the market's worst days. Beta measures average co-movement on all days.
- **Why rank-normalise features within each query?** Volatility levels and correlations shift between regimes; ranks make queries comparable and remove the scale drift. It also makes Ridge coefficients comparable across features.
- **Why a block bootstrap over queries?** Quarterly queries with 12-month labels overlap, so neighbouring queries are correlated. Resampling single queries would understate the uncertainty.
- **Why compare against simple baselines first?** A learned ranker only adds value if it beats the best single feature under the same splits. Here beta is that bar, and nothing clears it on development.
- **Why so few hyperparameters?** With 19 items per query and about 50 queries, tuning against the evaluation queries would mostly fit noise. Settings were fixed in advance. Nested time-series tuning is listed under next steps.

## Economics perspective

**What "systemic" means here.** A stock's own risk (its volatility) is different from its *systemic* risk: how much it loses when the whole market is in distress, and so how much it adds to market-wide losses. The label, MES (marginal expected shortfall), measures the second. It comes from Acharya, Pedersen, Philippon and Richardson (2017), who showed that a firm's MES predicts its losses in a crisis. ΔCoVaR (Adrian and Brunnermeier, 2016) reverses the question and asks how much the market's tail risk rises when one firm is in distress. SRISK (Brownlees and Engle, 2017) turns MES into a capital shortfall using leverage. This project uses MES because it needs only prices.

**Why beta is so hard to beat.** In a one-factor model, r<sub>i</sub> = β<sub>i</sub> r<sub>m</sub> + ε<sub>i</sub>, where ε<sub>i</sub> is the stock's own (idiosyncratic) return. If ε<sub>i</sub> averages zero on the market's worst days, then MES<sub>i</sub> = β<sub>i</sub> × ES<sub>m</sub>, where ES<sub>m</sub> is the market's average loss on those days. Every stock shares the same ES<sub>m</sub>, so **ranking stocks by MES is the same as ranking them by beta**. Beta wins not by luck: theory predicts it to be the right ranker, and the data agrees. Since β<sub>i</sub> = ρ<sub>i,m</sub> σ<sub>i</sub> / σ<sub>m</sub>, correlation with the market is the other half of beta. That is why it is the model's most important feature. A better ranker would need to find where the one-factor model breaks: stocks whose own returns behave differently in a crash than they do on average.

**Correlation is not contagion.** Two stocks can be highly correlated because both respond to the same factor (interest rates, foreign flows, the index itself) without either one's distress spreading to the other. Forbes and Rigobon (2002) showed that rising correlations in crises are largely mechanical: correlations rise when volatility rises, even if the underlying links don't change ("no contagion, only interdependence"). Contagion in the economic sense runs through **balance-sheet linkages**: interbank lending, common asset holdings, supply chains (Allen and Gale, 2000; Acemoglu, Ozdaglar and Tahbaz-Salehi, 2015). Return correlations can't see those. This explains the robustness result: once the common market factor is removed, little of the network's link to risk is left.

**Why the bank cluster is the market.** Financial services is the largest sector in the NIFTY 50, roughly a third of the index over this period. When banks move, the index moves, so the four banks are correlated with each other partly because each is correlated with an index they make up a large share of. They look central in the raw network for the same reason they have high betas. After market adjustment, the bank links disappear, while IT, pharma and staples (lower-beta, more export- or defensive-driven sectors) keep their own sector co-movement.

**The 2025 holdout.** In the holdout, the stocks that lost most on the market's worst days were not the high-beta ones. One explanation is that beta itself was unstable: betas estimated over a calm two-year window can be stale. Another is that sell-offs were led by sectors outside the high-beta financials, or that flows rotated between sectors. These are hypotheses: the project does not test them, and four overlapping queries can't tell them apart. The practical lesson stands either way. A single-factor ranker is fragile when the factor structure changes, which argues for averaging several rankers and for tracking rank quality over time.

**Practical relevance.** A desk that needs a watch list of names most exposed to a market drawdown gets most of the achievable accuracy from beta and correlation with the index, estimated over a recent window, plus size as a hedge against regime changes. Network centrality on return correlations doesn't add to that. Measuring true interconnectedness requires exposure data (who holds whose debt or assets), which regulators collect but prices don't reveal.

## Network-science perspective

**What PageRank measures on this graph.** On an undirected, weighted, connected graph, a random walk that moves along edges in proportion to their weight settles at a stationary distribution that is exactly proportional to each node's **strength** (the sum of its edge weights). PageRank adds teleportation: with probability 1 − d = 0.15 the walker jumps to a random node, which pulls scores toward uniform. So on an undirected graph, PageRank is roughly a blend of strength and uniform, and it ranks nodes almost the same way strength does. Here, PageRank on the full network ranks stocks *exactly* as strength does (Spearman ρ = 1.00), and the 0.5-threshold network gives 0.93. PageRank was designed for directed graphs (Brin and Page, 1998), where an edge from A to B is a vote that cannot be returned. On a symmetric correlation graph, that extra information doesn't exist.

**The market mode.** The correlation matrix's largest eigenvalue is 6.59 out of 19, so one factor explains 35% of the total variance. Every stock loads positively on it, which makes it the "market mode" (Laloux et al., 1999; Plerou et al., 2002). Random-matrix theory gives the largest eigenvalue that pure noise would produce for 19 stocks and 1,235 days (the Marchenko–Pastur bound, 1.26). Four eigenvalues sit above it: the market plus about three sector modes, which match the three clusters in the network. This links centrality back to economics:

- **Eigenvector centrality** on the full |ρ| network is the leading eigenvector of the correlation matrix (subtracting the diagonal does not change eigenvectors). That vector is the market mode, and it ranks stocks almost exactly as their correlation with the NIFTY does (Spearman ρ = 0.87).
- **Strength**, and therefore full-network PageRank, is each stock's total correlation with the others. That also tracks correlation with the NIFTY closely (ρ = 0.86).

So on a full correlation network, the standard centrality measures are mostly noisy estimates of exposure to the market mode. That is why they rank risk worse than measuring that exposure directly with beta or market correlation. Market adjustment removes the market mode, and what remains is sector structure (the largest residual eigenvalue, 3.16, is a sector mode).

**Filtering the network.** A dense correlation matrix has to be filtered into a graph, and each method trades something off:

| Method | Keeps | Problem here |
|---|---|---|
| Threshold (\|ρ\| > 0.5) | strong links only | arbitrary cut-off; leaves 9 stocks unlinked and tied, which a ranking metric punishes (0.698 vs 0.796 NDCG@5) |
| Full weighted network | all 171 links | dominated by the market mode; centrality ≈ market loading |
| Minimum spanning tree (Mantegna, 1999) | the 18 links that connect every stock at minimum total distance √(2(1−ρ)) | a tree keeps no loops, so cluster density is lost |
| Planar maximally filtered graph (Tumminello et al., 2005) | 3(N − 2) = 51 links, keeping triangles and cliques | not implemented; a natural next step |
| Random-matrix filtering | only the eigenvalues above the noise bound | removes noise rather than links; an alternative way to remove the market mode |

**The sector clusters are expected.** That stocks group by sector in correlation networks is one of the most replicated findings in econophysics (Mantegna, 1999; Onnela et al., 2003). Finding IT, banks and staples clusters confirms the data and code are right; it is not a new result.

**Conditioning on the tail.** The tail-day network uses only the market's worst 10% of days. The average pairwise correlation is 0.30 on all days, 0.29 on tail days and 0.21 on the remaining days. Correlations measured on a subsample selected by the market's own return are biased, because the selection restricts the market's variance (the same mechanism Forbes and Rigobon describe). The tail network therefore doesn't measure "co-crash" links cleanly, which helps explain its weak ranking (0.624). Tail-dependence copulas or exceedance correlations (Longin and Solnik, 2001) handle this properly.

**Direction is what is missing.** Contagion needs a direction: who transmits distress to whom. Directed alternatives exist:

- Granger-causality networks (Billio, Getmansky, Lo and Pelizzon, 2012).
- Variance-decomposition spillover networks (Diebold and Yilmaz, 2014), which give each firm a "to others" score.
- Exposure-based measures such as DebtRank (Battiston et al., 2012).

With these, PageRank-style centrality would have meaning. This project's one-day lead-lag test found almost no directed links in daily returns (1 of 342 pairs after market adjustment), which is consistent with an efficient large-cap market at a daily horizon.

**Other centrality measures** would not change the conclusion. Betweenness and closeness on a 19-node network are dominated by the cluster structure and the threshold choice. Eigenvector centrality is the market mode, as shown above. On networks this small and dense, most centrality measures reduce to "how correlated with everything is this stock".

## Network analysis (2020–2024)

```
data/ (yfinance cache, 2010–2026)  ← market_data.py
        │  scrape_india.py
        ▼
daily returns 2020–2024 → correlation matrix → edges.csv (|ρ| > 0.5) + nodes.csv
        │  Main.java + PageRankEngine.java
        ▼
undirected weighted PageRank (damping 0.85) → pagerank_results.json
        │  analysis.py → beta regression      robustness.py → robustness_results.json
        │  ranking.py (features.py) → learning-to-rank evaluation → ranking_results.json
        ▼
Dashboard.py (Streamlit): network · ranking evaluation · robustness
```

- **The network.** Two stocks are linked when the absolute correlation of their daily returns exceeds 0.5. Of 171 pairs, 12 qualify, all within one sector: IT (TCS, Infosys, Wipro, HCL Tech; strongest link TCS–Infosys, ρ = 0.71), banks (HDFC Bank, ICICI Bank, Kotak, SBI) and consumer staples (Hindustan Unilever–Nestlé). The other 9 stocks have no strong link.
- **The PageRank engine** (`Main.java`, `Graph.java`, `Node.java`, `Edge.java`, `PageRankEngine.java`, `GraphExporter.java`) treats edges as undirected, splits each stock's score among its neighbours in proportion to |ρ|, spreads the score of unlinked stocks evenly, and iterates to an L1 tolerance of 1e-10. Scores sum to 1. The most central stocks are ICICI Bank (0.108), HDFC Bank (0.102), Infosys (0.091), TCS (0.089) and HCL Tech (0.088); the 9 unlinked stocks tie at 0.013.
- **Beta regression** (`analysis.py`): across all 19 stocks there is no evidence that PageRank predicts beta (slope 2.20, R² = 0.11, p = 0.17; Spearman ρ = 0.32, p = 0.18). With 9 tied scores the test has little power.

## Robustness checks (`robustness.py`)

MES is sign-flipped so that higher means riskier. All correlations are Spearman ρ across the 19 stocks, 2020–2024.

1. **The Java PageRank is correct.** It matches `networkx.pagerank` to within 9 × 10⁻¹² (also enforced by `tests/test_pagerank.py`).
2. **On an undirected network, PageRank is close to weighted degree** (ρ = 0.93 with each stock's total link strength).
3. **The threshold, a minimum spanning tree, and market adjustment.** "Market-adjusted" correlates regression residuals after removing each stock's NIFTY exposure. The MST uses Mantegna's distance √(2(1−ρ)).

| Correlation | Network | Links | Cross-sector | Unlinked | ρ with beta (p) | ρ with MES (p) |
|---|---|---|---|---|---|---|
| Raw | \|ρ\| > 0.4 | 26 | 10 | 2 | 0.43 (0.07) | 0.50 (0.03) |
| Raw | \|ρ\| > 0.5 | 12 | 0 | 9 | 0.32 (0.18) | 0.34 (0.15) |
| Raw | \|ρ\| > 0.6 | 9 | 0 | 11 | 0.56 (0.01) | 0.60 (0.007) |
| Raw | MST | 18 | 9 | 0 | 0.30 (0.22) | 0.28 (0.25) |
| Market-adjusted | \|ρ\| > 0.4 | 9 | 0 | 10 | −0.58 (0.01) | −0.56 (0.01) |
| Market-adjusted | \|ρ\| > 0.5 | 2 | 0 | 16 | 0.01 (0.98) | 0.03 (0.90) |
| Market-adjusted | \|ρ\| > 0.6 | 0 | 0 | 19 | – | – |
| Market-adjusted | MST | 18 | 7 | 0 | −0.24 (0.32) | −0.21 (0.38) |

On raw correlations, centrality and risk move together, and whether the result is significant depends on the threshold. After market adjustment, the banks drop out of the network entirely: their links came from all of them moving with the NIFTY. What remains is IT, pharma and staples co-movement, and those are low-beta sectors, so the sign flips. These are about 14 tests, so treat the individual p-values as patterns.

4. **Out of sample** (a network on 2020–2022, risk on 2023–2024): ρ = −0.15 with beta and −0.08 with MES (both p > 0.5).
5. **There is no reliable directed spillover.** Of 342 directed pairs, one-day lead-lag correlation is significant (Bonferroni) for 12 on raw returns, all negative (reversals, not contagion), and for 1 after market adjustment. A directed PageRank would have almost no edges.

## Repository layout

| File | Role |
|---|---|
| `market_data.py` | Universe, sectors, one cached yfinance download (`data/`) used by every script |
| `features.py` | Risk measures and network features from a past window only |
| `ranking.py` | Learning-to-rank evaluation: queries, purged walk-forward, Ridge / LambdaMART, ablation, importance, holdout, leaderboard |
| `scrape_india.py`, `*.java`, `analysis.py` | Correlation network, Java PageRank, beta regression (2020–2024) |
| `robustness.py` | Threshold sweep, MST, market adjustment, out-of-sample and lead-lag checks |
| `Dashboard.py` | Streamlit app with Network, Ranking evaluation and Robustness tabs |
| `tests/` | pytest: Java vs networkx, edge symmetry, feature and label leakage, purging, holdout separation, metrics, tie handling |

## Run it yourself

```bash
pip install -r requirements.txt       # Python 3.11; Java 17+ for the PageRank engine
# macOS: LightGBM needs OpenMP (conda install -c conda-forge llvm-openmp, or brew install libomp)

python market_data.py                 # cache prices 2010-01 to 2026-11 in data/ (--refresh to re-download)
python scrape_india.py                # correlation network → edges.csv, nodes.csv
javac *.java && java Main             # PageRank → pagerank_results.json
python analysis.py                    # beta vs PageRank regression
python robustness.py                  # → robustness_results.json
python ranking.py                     # learning-to-rank, development queries only
python ranking.py --holdout           # ... plus the 2025 holdout (run once, after freezing the design)
pytest                                # leakage, purging, metric and PageRank tests
streamlit run Dashboard.py            # dashboard
```

The price cache and all result files are included, so `pytest` and `streamlit run Dashboard.py` work straight away.

## Limitations and next steps

- **A small universe, with survivorship bias.** There are 19 stocks, all of which survived 2010–2026. Point-in-time NIFTY 50 or NIFTY 100 membership would give larger queries and remove the bias.
- **A short holdout.** 4 overlapping queries are not enough to tell methods apart. Extending it as new data arrives, and monitoring rank quality per quarter, would show whether 2025 was a one-off.
- **No hyperparameter tuning.** Nested time-series cross-validation inside each training window would make tuning possible without leaking.
- **Better network signals.** Diebold–Yilmaz VAR spillover indices or Granger-causality networks give directed links that a directed PageRank could use. Tail-dependence copulas would capture co-crash risk more directly than tail-day correlations.
- **Stronger labels and baselines.** ΔCoVaR or SRISK as alternative labels, and an ensemble of beta and size that would have survived the 2025 regime.

## References

- Acemoglu, D., Ozdaglar, A. and Tahbaz-Salehi, A. (2015). Systemic risk and stability in financial networks. *American Economic Review*, 105(2).
- Acharya, V., Pedersen, L., Philippon, T. and Richardson, M. (2017). Measuring systemic risk. *Review of Financial Studies*, 30(1).
- Adrian, T. and Brunnermeier, M. (2016). CoVaR. *American Economic Review*, 106(7).
- Allen, F. and Gale, D. (2000). Financial contagion. *Journal of Political Economy*, 108(1).
- Battiston, S., Puliga, M., Kaushik, R., Tasca, P. and Caldarelli, G. (2012). DebtRank: too central to fail? *Scientific Reports*, 2, 541.
- Billio, M., Getmansky, M., Lo, A. and Pelizzon, L. (2012). Econometric measures of connectedness and systemic risk in the finance and insurance sectors. *Journal of Financial Economics*, 104(3).
- Brin, S. and Page, L. (1998). The anatomy of a large-scale hypertextual web search engine. *Computer Networks and ISDN Systems*, 30.
- Brownlees, C. and Engle, R. (2017). SRISK: a conditional capital shortfall measure of systemic risk. *Review of Financial Studies*, 30(1).
- Diebold, F. and Yilmaz, K. (2014). On the network topology of variance decompositions: measuring the connectedness of financial firms. *Journal of Econometrics*, 182(1).
- Forbes, K. and Rigobon, R. (2002). No contagion, only interdependence: measuring stock market comovements. *Journal of Finance*, 57(5).
- Laloux, L., Cizeau, P., Bouchaud, J.-P. and Potters, M. (1999). Noise dressing of financial correlation matrices. *Physical Review Letters*, 83.
- Longin, F. and Solnik, B. (2001). Extreme correlation of international equity markets. *Journal of Finance*, 56(2).
- Mantegna, R. (1999). Hierarchical structure in financial markets. *European Physical Journal B*, 11.
- Onnela, J.-P., Chakraborti, A., Kaski, K., Kertész, J. and Kanto, A. (2003). Dynamics of market correlations: taxonomy and portfolio analysis. *Physical Review E*, 68, 056110.
- Plerou, V., Gopikrishnan, P., Rosenow, B., Amaral, L., Guhr, T. and Stanley, H. E. (2002). Random matrix approach to cross correlations in financial data. *Physical Review E*, 65, 066126.
- Tumminello, M., Aste, T., Di Matteo, T. and Mantegna, R. (2005). A tool for filtering information in complex systems. *PNAS*, 102(30).

## Author

**Radiah Khan** · [Portfolio](https://radiah23.github.io) · [LinkedIn](https://www.linkedin.com/in/radiah-khan/)
