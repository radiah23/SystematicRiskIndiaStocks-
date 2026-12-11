"""Leakage, purging and metric checks for the learning-to-rank evaluation."""
import numpy as np
import pandas as pd
import pytest

import ranking
from features import mes


@pytest.fixture(scope="module")
def queries():
    return [ranking.make_query(t) for t in ranking.QUERY_DATES]


def test_features_use_only_past_data(monkeypatch):
    """Changing every return on or after t must not change the features of query t."""
    t = pd.Timestamp("2019-01-01")
    before = ranking.make_query(t)["X_raw"]
    corrupted = ranking.returns.copy()
    corrupted.loc[corrupted.index >= t] = np.random.default_rng(0).normal(0, 0.05, corrupted.loc[corrupted.index >= t].shape)
    monkeypatch.setattr(ranking, "returns", corrupted)
    after = ranking.make_query(t)["X_raw"]
    pd.testing.assert_frame_equal(before, after)


def test_target_uses_only_future_data(monkeypatch):
    """Changing returns before t must not change the target of query t."""
    t = pd.Timestamp("2019-01-01")
    before = ranking.make_query(t)["y"]
    corrupted = ranking.returns.copy()
    past = corrupted.index < t
    corrupted.loc[past] = np.random.default_rng(1).normal(0, 0.02, corrupted.loc[past].shape)
    monkeypatch.setattr(ranking, "returns", corrupted)
    after = ranking.make_query(t)["y"]
    pd.testing.assert_series_equal(before, after)


def test_training_set_is_purged(queries):
    """Every training label must be fully observed before the query it is used to score."""
    for q in queries:
        if q["date"] < pd.Timestamp(ranking.DEV_EVAL[0]):
            continue
        train = ranking.train_set(queries, q["date"])
        assert len(train) >= ranking.MIN_TRAIN_QUERIES
        assert all(tq["target_end"] <= q["date"] for tq in train)
        assert q not in train


def test_holdout_targets_are_after_development_targets(queries):
    dev_end = max(q["target_end"] for q in queries
                  if "y" in q and q["date"] <= pd.Timestamp(ranking.DEV_EVAL[1]))
    hold_start = min(q["date"] for q in queries if q["date"] >= pd.Timestamp(ranking.HOLDOUT_EVAL[0]))
    assert dev_end <= hold_start


def test_relevance_grades(queries):
    q = next(q for q in queries if "y" in q)
    assert set(q["grade"].unique()) <= set(range(ranking.N_GRADES))
    top = q["y"].idxmax()
    assert q["grade"][top] == ranking.N_GRADES - 1


def test_metrics_perfect_and_reversed_ranking(queries):
    q = next(q for q in queries if "y" in q)
    perfect = ranking.query_metrics(q["y"][ranking.TICKERS].values, q)
    assert perfect["ndcg5"] == pytest.approx(1.0)
    assert perfect["precision5"] == pytest.approx(1.0)
    assert perfect["spearman"] == pytest.approx(1.0)
    worst = ranking.query_metrics(-q["y"][ranking.TICKERS].values, q)
    assert worst["spearman"] == pytest.approx(-1.0)
    assert worst["precision5"] == 0.0
    assert worst["top5_excess_loss"] < 0 < perfect["top5_excess_loss"]


def test_topk_weights_split_ties():
    score = pd.Series([5, 4, 3, 3, 3, 3, 1], index=list("abcdefg"))
    w = ranking.topk_weights(score, k=4)
    assert w.sum() == pytest.approx(4)
    assert w["a"] == w["b"] == 1
    assert w[list("cdef")].tolist() == [0.5] * 4
    assert w["g"] == 0


def test_mes_sign():
    m = pd.Series([-0.05, 0.01, 0.02, -0.04, 0.0] * 20)
    r = pd.DataFrame({"risky": 2 * m, "safe": 0.1 * m})
    v = mes(r, m)
    assert v["risky"] > v["safe"] > 0
