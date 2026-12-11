"""The Java PageRank engine must agree with networkx and behave like a probability distribution."""
import json
import shutil
import subprocess
from pathlib import Path

import networkx as nx
import pandas as pd
import pytest

from features import correlation_graph, pagerank

ROOT = Path(__file__).resolve().parents[1]
JAVA_SOURCES = ["Main.java", "Graph.java", "Node.java", "Edge.java", "PageRankEngine.java", "GraphExporter.java"]


def run_java(tmp_path, edges, nodes):
    if not shutil.which("javac"):
        pytest.skip("javac not available")
    build = tmp_path / "build"
    build.mkdir()
    subprocess.run(["javac", "-d", str(build), *[str(ROOT / f) for f in JAVA_SOURCES]], check=True)
    (tmp_path / "edges.csv").write_text("stock_a,stock_b,weight\n" +
                                        "".join(f"{a},{b},{w}\n" for a, b, w in edges))
    (tmp_path / "nodes.csv").write_text("ticker\n" + "".join(f"{n}\n" for n in nodes))
    out = tmp_path / "out.json"
    subprocess.run(["java", "-cp", str(build), "Main", str(tmp_path / "edges.csv"),
                    str(tmp_path / "nodes.csv"), str(out)], check=True, capture_output=True)
    return {d["ticker"]: d["pagerank"] for d in json.loads(out.read_text())}


def nx_pagerank(edges, nodes):
    G = nx.Graph()
    G.add_nodes_from(nodes)
    for a, b, w in edges:
        G.add_edge(a, b, weight=abs(w))
    return pagerank(G)


def test_java_matches_networkx_on_project_data(tmp_path):
    edges_df = pd.read_csv(ROOT / "edges.csv")
    edges = list(edges_df.itertuples(index=False, name=None))
    nodes = pd.read_csv(ROOT / "nodes.csv")["ticker"].tolist()
    java = run_java(tmp_path, edges, nodes)
    ref = nx_pagerank(edges, nodes)
    assert set(java) == set(nodes)
    for n in nodes:
        assert java[n] == pytest.approx(ref[n], abs=1e-9)


def test_java_handles_isolated_nodes_and_negative_weights(tmp_path):
    edges = [("A", "B", 0.9), ("B", "C", -0.6)]   # negative correlation counts as a strong link
    nodes = ["A", "B", "C", "D"]                   # D has no edges
    java = run_java(tmp_path, edges, nodes)
    ref = nx_pagerank(edges, nodes)
    assert sum(java.values()) == pytest.approx(1.0, abs=1e-9)
    for n in nodes:
        assert java[n] == pytest.approx(ref[n], abs=1e-9)
    assert java["B"] > java["A"] > java["D"]


def test_edge_direction_does_not_matter():
    """Correlation is symmetric: listing A-B or B-A must give the same scores."""
    corr = pd.DataFrame([[1, .8, .1], [.8, 1, .6], [.1, .6, 1]], index=list("XYZ"), columns=list("XYZ"))
    pr1 = pagerank(correlation_graph(corr))
    pr2 = pagerank(correlation_graph(corr.loc[list("ZYX"), list("ZYX")]))
    for n in "XYZ":
        assert pr1[n] == pytest.approx(pr2[n], abs=1e-12)
    assert pr1.sum() == pytest.approx(1.0)
