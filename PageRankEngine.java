import java.util.HashMap;
import java.util.Map;

/**
 * Weighted PageRank on an undirected graph.
 *
 * Each undirected edge (u, v, w) is used in both directions. A node passes its score
 * to its neighbours in proportion to edge weight, normalised by its total edge weight
 * (strength), so every column of the transition matrix sums to 1. Weights are |rho|,
 * so a strong negative correlation still counts as a strong link. Nodes with no edges
 * (dangling) spread their score evenly over all nodes. Scores always sum to 1.
 */
public class PageRankEngine {
    private Graph graph;
    private double dampingFactor;
    private int maxIterations;
    private double tolerance;

    public PageRankEngine(Graph graph) {
        this(graph, 0.85, 1000, 1e-10);
    }

    public PageRankEngine(Graph graph, double dampingFactor, int maxIterations, double tolerance) {
        this.graph = graph;
        this.dampingFactor = dampingFactor;
        this.maxIterations = maxIterations;
        this.tolerance = tolerance;
    }

    public void run() {
        Map<String, Node> nodes = graph.getNodes();
        int n = nodes.size();
        if (n == 0) return;

        // strength = sum of |weight| over a node's edges
        HashMap<Node, Double> strength = new HashMap<>();
        for (Node node : nodes.values()) strength.put(node, 0.0);
        for (Edge e : graph.getEdges()) {
            double w = Math.abs(e.getWeight());
            strength.merge(e.getSource(), w, Double::sum);
            strength.merge(e.getTarget(), w, Double::sum);
        }

        for (Node node : nodes.values()) {
            node.setPageRankScore(1.0 / n);
        }

        for (int i = 0; i < maxIterations; i++) {
            // score held by nodes with no links, redistributed uniformly
            double danglingMass = 0;
            for (Node node : nodes.values()) {
                if (strength.get(node) == 0) danglingMass += node.getPageRankScore();
            }
            double base = (1.0 - dampingFactor) / n + dampingFactor * danglingMass / n;

            HashMap<Node, Double> newScores = new HashMap<>();
            for (Node node : nodes.values()) newScores.put(node, base);

            for (Edge e : graph.getEdges()) {
                Node u = e.getSource();
                Node v = e.getTarget();
                double w = Math.abs(e.getWeight());
                newScores.merge(v, dampingFactor * u.getPageRankScore() * w / strength.get(u), Double::sum);
                newScores.merge(u, dampingFactor * v.getPageRankScore() * w / strength.get(v), Double::sum);
            }

            double diff = 0;
            for (Node node : nodes.values()) {
                double s = newScores.get(node);
                diff += Math.abs(s - node.getPageRankScore());
                node.setPageRankScore(s);
            }

            if (diff < tolerance) {
                System.out.println("Converged after " + (i + 1) + " iterations");
                return;
            }
        }
        System.out.println("Warning: did not converge within " + maxIterations + " iterations");
    }
}
