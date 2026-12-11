"""
Learning to rank systemic risk: which stocks lose most when the market falls next year?

Problem setup (as a learning-to-rank task)
- Query    : a quarter-start date t, 2012-01 to 2025-10 (quarterly).
- Items    : the 19 stocks.
- Features : computed only from the 2 years before t (features.build_features), then
             rank-normalised within the query so every query is on the same scale.
- Target   : MES over the 12 months after t (average loss on the NIFTY's worst 5% of days).
             Relevance grade 0-4 = target quintile within the query (4 = riskiest).

Evaluation (walk-forward, purged)
- A model scoring query t trains only on queries whose 12-month target window ended by t,
  so no training label overlaps the test period (purging).
- Development queries: 2015-01 to 2024-01 (targets end by 2024-12-31). Every design choice
  (features, models, hyperparameters, metrics) was fixed on these.
- Holdout queries: 2025-01 to 2025-10 (targets in 2025-2026), scored only with --holdout,
  once, after the design was frozen on the development queries:
      python ranking.py            # development only
      python ranking.py --holdout  # development + holdout
- Metrics per query: NDCG@5, Spearman rho, precision@5, and the realised loss of the
  predicted top 5 relative to the average stock. Confidence intervals: moving-block
  bootstrap over queries (blocks of 4 quarters, because 12-month targets overlap).

Rankers
- Rule-based: every single feature on its own (beta, past MES, PageRank, ...).
- Learned: ridge regression (pointwise) and LambdaMART (LightGBM, listwise), each trained
  on all features, on market features only, and on network features only (ablation).

Also: permutation feature importance, and a current leaderboard (as of the last date)
with 90% rank intervals from a moving-block bootstrap of trading days.

Writes ranking_results.json (read by Dashboard.py).
"""
import json
import sys
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.metrics import ndcg_score

import market_data
from features import FEATURES, FEATURE_LABELS, MARKET_FEATURES, NETWORK_FEATURES, build_features, mes

warnings.filterwarnings("ignore", category=UserWarning)

SEED = 7
LOOKBACK = pd.DateOffset(years=2)
HORIZON = pd.DateOffset(years=1)
QUERY_DATES = pd.date_range("2012-01-01", "2025-10-01", freq="QS")
DEV_EVAL = ("2015-01-01", "2024-01-01")
HOLDOUT_EVAL = ("2025-01-01", "2025-10-01")
MIN_TRAIN_QUERIES = 8
TOP_K = 5
N_GRADES = 5
QUERY_BLOCK = 4        # bootstrap block over queries (4 quarters = the target horizon)
N_BOOT_Q = 2000
N_BOOT_DAYS = 300      # leaderboard bootstrap resamples
DAY_BLOCK = 20         # leaderboard bootstrap block length in trading days
N_PERM = 10            # permutation-importance repeats

RIDGE_ALPHA = 1.0
LGBM_PARAMS = dict(objective="lambdarank", n_estimators=300, learning_rate=0.03, num_leaves=7,
                   min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                   reg_lambda=1.0, random_state=SEED, verbose=-1, n_jobs=1)

RULE_FEATURES = [f for f in FEATURES if f != "momentum"]   # momentum has no a-priori direction
FEATURE_SETS = {"all features": FEATURES, "market features only": MARKET_FEATURES,
                "network features only": NETWORK_FEATURES}

returns, traded_value = market_data.load_returns()
TICKERS, MKT = market_data.TICKERS, market_data.MARKET
DATA_END = returns.index.max()


# ---------------- queries ----------------
def window(start, end):
    """Rows with start <= date < end (end exclusive)."""
    idx = returns.index
    return (idx >= start) & (idx < end)


def make_query(t):
    feat_mask = window(t - LOOKBACK, t)
    r, m = returns.loc[feat_mask, TICKERS], returns.loc[feat_mask, MKT]
    X_raw = build_features(r, m, traded_value.loc[feat_mask])
    q = {"date": t, "X_raw": X_raw, "X": X_raw.rank(pct=True), "target_end": t + HORIZON}
    if t + HORIZON <= DATA_END + pd.Timedelta(days=1):
        tgt_mask = window(t, t + HORIZON)
        y = mes(returns.loc[tgt_mask, TICKERS], returns.loc[tgt_mask, MKT])
        q["y"] = y
        q["y_pct"] = y.rank(pct=True)
        q["grade"] = np.minimum((q["y_pct"] * N_GRADES).astype(int), N_GRADES - 1)
    return q


def train_set(queries, t):
    """Purged training set: only queries whose target window has fully ended by t."""
    return [q for q in queries if "y" in q and q["target_end"] <= t]


# ---------------- models ----------------
def fit_ridge(train, cols):
    X = np.vstack([q["X"][cols].values for q in train])
    y = np.concatenate([q["y_pct"].values for q in train])
    return Ridge(alpha=RIDGE_ALPHA).fit(X, y)


def fit_lambdamart(train, cols):
    X = np.vstack([q["X"][cols].values for q in train])
    y = np.concatenate([q["grade"].values for q in train])
    model = lgb.LGBMRanker(**LGBM_PARAMS)
    model.fit(X, y, group=[len(TICKERS)] * len(train))
    return model


MODEL_FITTERS = {"Ridge": fit_ridge, "LambdaMART": fit_lambdamart}


# ---------------- metrics ----------------
def topk_weights(score, k=TOP_K):
    """Weight of each stock in the predicted top k, splitting ties at the cut-off evenly."""
    s = pd.Series(score).round(12)
    w = pd.Series(0.0, index=s.index)
    taken = 0
    for v in sorted(s.unique(), reverse=True):
        members = s.index[s == v]
        if taken + len(members) <= k:
            w[members] = 1.0
            taken += len(members)
        else:
            w[members] = (k - taken) / len(members)
            taken = k
        if taken >= k:
            break
    return w


def query_metrics(score, q):
    score = pd.Series(score, index=TICKERS)
    y, grade = q["y"][TICKERS], q["grade"][TICKERS]
    w = topk_weights(score)
    true_top = set(y.sort_values(ascending=False).index[:TOP_K])
    return {
        "ndcg5": float(ndcg_score([grade.values], [score.values], k=TOP_K)),
        "spearman": float(stats.spearmanr(score, y)[0]) if score.nunique() > 1 else 0.0,
        "precision5": float(sum(w[t] for t in true_top) / TOP_K),
        # realised MES of the predicted top 5 minus the average stock, in % per day
        "top5_excess_loss": float(100 * ((w * y).sum() / TOP_K - y.mean())),
    }


def block_bootstrap_mean(values, block=QUERY_BLOCK, n_boot=N_BOOT_Q, seed=SEED):
    v = np.asarray(values, dtype=float)
    n = len(v)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    means = []
    for _ in range(n_boot):
        starts = rng.integers(0, n - block + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        means.append(v[idx].mean())
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ---------------- walk-forward ----------------
def ranker_names():
    names = [FEATURE_LABELS[f] for f in RULE_FEATURES]
    names += [f"{m} ({fs})" for m in MODEL_FITTERS for fs in FEATURE_SETS]
    return names


def permutation_importance(model, q, cols, n_repeats=N_PERM, seed=SEED):
    rng = np.random.default_rng(seed)
    X = q["X"][cols].values
    grade = [q["grade"][TICKERS].values]
    base = ndcg_score(grade, [model.predict(X)], k=TOP_K)
    out = {}
    for j, c in enumerate(cols):
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            drops.append(base - ndcg_score(grade, [model.predict(Xp)], k=TOP_K))
        out[c] = float(np.mean(drops))
    return out


def run_walk_forward(eval_qs, all_queries):
    rows, perm, coefs = [], [], []
    for q in eval_qs:
        train = train_set(all_queries, q["date"])
        assert len(train) >= MIN_TRAIN_QUERIES, q["date"]
        scores = {FEATURE_LABELS[f]: q["X_raw"][f].values for f in RULE_FEATURES}
        for mname, fit in MODEL_FITTERS.items():
            for fs_name, cols in FEATURE_SETS.items():
                model = fit(train, cols)
                scores[f"{mname} ({fs_name})"] = model.predict(q["X"][cols].values)
                if fs_name == "all features" and mname == "LambdaMART":
                    perm.append(permutation_importance(model, q, cols))
                if fs_name == "all features" and mname == "Ridge":
                    coefs.append(dict(zip(cols, model.coef_)))
        for name, s in scores.items():
            rows.append({"date": q["date"].date().isoformat(), "ranker": name, **query_metrics(s, q)})
    return pd.DataFrame(rows), perm, coefs


def family(name):
    if name.startswith(("Ridge", "LambdaMART")):
        return "Learned"
    return "Network" if name.startswith("PageRank") else "Baseline"


def summarise(df, reference="Beta"):
    out = []
    ref = df[df["ranker"] == reference].set_index("date")
    for name in ranker_names():
        d = df[df["ranker"] == name].set_index("date")
        enough = len(d) >= 2 * QUERY_BLOCK
        row = {"ranker": name, "family": family(name), "queries": len(d),
               # too few queries for a block bootstrap -> report the min-max range instead
               "interval": "bootstrap 95% CI" if enough else "min-max range"}
        for metric in ["ndcg5", "spearman", "precision5", "top5_excess_loss"]:
            row[metric] = float(d[metric].mean())
            row[f"{metric}_ci"] = (block_bootstrap_mean(d[metric].values) if enough
                                   else (float(d[metric].min()), float(d[metric].max())))
        diff = d["ndcg5"] - ref["ndcg5"]
        row["ndcg5_vs_beta"] = float(diff.mean())
        row["ndcg5_vs_beta_ci"] = (block_bootstrap_mean(diff.values) if enough
                                   else (float(diff.min()), float(diff.max())))
        row["win_rate_vs_beta"] = float((diff > 0).mean() + 0.5 * (diff == 0).mean())
        out.append(row)
    return out


def iso(x):
    return pd.Timestamp(x).date().isoformat()


if __name__ == "__main__":
    print("Building queries ...")
    queries = [make_query(t) for t in QUERY_DATES]
    labelled = [q for q in queries if "y" in q]

    def eval_queries(lo, hi):
        return [q for q in labelled if pd.Timestamp(lo) <= q["date"] <= pd.Timestamp(hi)]

    print("Walk-forward on development queries ...")
    dev_qs = eval_queries(*DEV_EVAL)
    dev_df, dev_perm, dev_coef = run_walk_forward(dev_qs, queries)
    dev_summary = summarise(dev_df)

    # The holdout is only scored with --holdout, after the design is frozen on development queries.
    run_holdout = "--holdout" in sys.argv
    hold_qs = eval_queries(*HOLDOUT_EVAL) if run_holdout else []
    if run_holdout:
        print("Holdout queries (evaluated once) ...")
        hold_df, _, _ = run_walk_forward(hold_qs, queries)
        hold_summary = summarise(hold_df)
    else:
        hold_df, hold_summary = pd.DataFrame(), None

    # random-ranking reference (expected value over random permutations)
    def random_reference(qs):
        rng = np.random.default_rng(SEED)
        return pd.DataFrame([query_metrics(rng.permutation(len(TICKERS)).astype(float), q)
                             for q in qs for _ in range(200)]).mean().to_dict()

    rand = random_reference(dev_qs)
    rand_hold = random_reference(hold_qs) if run_holdout else None

    # feature importance, averaged over development queries
    perm = pd.DataFrame(dev_perm).mean()
    coef = pd.DataFrame(dev_coef).mean()
    importance = [{"feature": f, "label": FEATURE_LABELS[f],
                   "group": "Network" if f in NETWORK_FEATURES else "Market",
                   "perm_ndcg_drop": float(perm[f]), "ridge_coef": float(coef[f])} for f in FEATURES]

    # ---------------- leaderboard: rank as of the last date, with bootstrap intervals ----------------
    print("Leaderboard bootstrap ...")
    asof = DATA_END + pd.Timedelta(days=1)
    final_train = train_set(queries, asof)
    final_models = {
        "LambdaMART (all features)": (fit_lambdamart(final_train, FEATURES), FEATURES),
        "Ridge (all features)": (fit_ridge(final_train, FEATURES), FEATURES),
    }
    leaderboard_rules = ["beta", "past_mes", "pagerank_full", "pagerank_t05"]
    lb_mask = window(asof - LOOKBACK, asof)
    lb_r, lb_tv = returns.loc[lb_mask], traded_value.loc[lb_mask]

    def leaderboard_scores(r, tv):
        X_raw = build_features(r[TICKERS], r[MKT], tv)
        X = X_raw.rank(pct=True)
        out = {FEATURE_LABELS[f]: X_raw[f] for f in leaderboard_rules}
        for name, (model, cols) in final_models.items():
            out[name] = pd.Series(model.predict(X[cols].values), index=TICKERS)
        return out

    point = leaderboard_scores(lb_r, lb_tv)
    rng = np.random.default_rng(SEED)
    T = len(lb_r)
    boot = {k: [] for k in point}
    for _ in range(N_BOOT_DAYS):
        starts = rng.integers(0, T - DAY_BLOCK + 1, size=int(np.ceil(T / DAY_BLOCK)))
        idx = np.concatenate([np.arange(s, s + DAY_BLOCK) for s in starts])[:T]
        for k, v in leaderboard_scores(lb_r.iloc[idx], lb_tv.iloc[idx]).items():
            boot[k].append(v[TICKERS].rank(ascending=False, method="average").values)

    leaderboard = {}
    for k, s in point.items():
        arr = np.array(boot[k])
        ranks = s[TICKERS].rank(ascending=False, method="average")
        leaderboard[k] = sorted([
            {"ticker": t, "score": float(s[t]), "rank": float(ranks[t]),
             "rank_lo": float(np.percentile(arr[:, i], 5, method="lower")),
             "rank_hi": float(np.percentile(arr[:, i], 95, method="higher"))}
            for i, t in enumerate(TICKERS)], key=lambda d: d["rank"])

    # ---------------- save ----------------
    results = {
        "config": {
            "query_dates": [iso(QUERY_DATES[0]), iso(QUERY_DATES[-1])], "step": "quarterly",
            "lookback_years": 2, "horizon_months": 12, "mes_tail": 0.05, "top_k": TOP_K,
            "relevance_grades": N_GRADES, "dev_eval": [iso(d) for d in DEV_EVAL],
            "holdout_eval": [iso(d) for d in HOLDOUT_EVAL], "dev_queries": len(dev_qs),
            "holdout_queries": len(hold_qs), "query_block": QUERY_BLOCK, "ridge_alpha": RIDGE_ALPHA,
            "lgbm_params": {k: v for k, v in LGBM_PARAMS.items() if k not in ("verbose", "n_jobs")},
            "leaderboard_asof": iso(asof),
            "leaderboard_window": f"{iso(lb_r.index.min())} to {iso(lb_r.index.max())}",
            "leaderboard_train_queries": len(final_train), "n_boot_days": N_BOOT_DAYS,
            "day_block": DAY_BLOCK, "data_end": iso(DATA_END),
        },
        "dev_summary": dev_summary,
        "holdout_summary": hold_summary,
        "dev_per_query": dev_df.to_dict(orient="records"),
        "holdout_per_query": hold_df.to_dict(orient="records"),
        "random": {k: float(v) for k, v in rand.items()},
        "random_holdout": None if rand_hold is None else {k: float(v) for k, v in rand_hold.items()},
        "importance": importance,
        "leaderboard": leaderboard,
    }
    with open("ranking_results.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # ---------------- print ----------------
    def show(summary, title):
        s = pd.DataFrame(summary).sort_values("ndcg5", ascending=False)
        s["ndcg5 interval"] = s["ndcg5_ci"].map(lambda c: f"[{c[0]:.3f}, {c[1]:.3f}]")
        s["Δ vs beta interval"] = s["ndcg5_vs_beta_ci"].map(lambda c: f"[{c[0]:+.3f}, {c[1]:+.3f}]")
        print(f"\n=== {title}  (intervals: {s['interval'].iloc[0]}) ===")
        print(s[["ranker", "family", "ndcg5", "ndcg5 interval", "spearman", "precision5",
                 "top5_excess_loss", "ndcg5_vs_beta", "Δ vs beta interval", "win_rate_vs_beta"]]
              .round(3).to_string(index=False))

    pd.set_option("display.width", 250)
    show(dev_summary, f"Development: {len(dev_qs)} quarterly queries {DEV_EVAL[0]} .. {DEV_EVAL[1]}")
    print("Random: " + ", ".join(f"{k} = {v:.3f}" for k, v in rand.items()))
    if hold_summary is not None:
        show(hold_summary, f"Holdout: {len(hold_qs)} queries {HOLDOUT_EVAL[0]} .. {HOLDOUT_EVAL[1]}")
        print("Random (holdout): " + ", ".join(f"{k} = {v:.3f}" for k, v in rand_hold.items()))
    print("\nPermutation importance (LambdaMART, drop in NDCG@5):")
    print(pd.DataFrame(importance).sort_values("perm_ndcg_drop", ascending=False)
          [["label", "group", "perm_ndcg_drop", "ridge_coef"]].round(4).to_string(index=False))
    print(f"\nLeaderboard as of {iso(asof)} (features {results['config']['leaderboard_window']}):")
    for k in ["LambdaMART (all features)", "Beta"]:
        print(f"  {k}: " + ", ".join(f"{d['ticker'][:-3]} [{d['rank_lo']:g}-{d['rank_hi']:g}]"
                                     for d in leaderboard[k][:5]))
    print("\nResults written to ranking_results.json")
