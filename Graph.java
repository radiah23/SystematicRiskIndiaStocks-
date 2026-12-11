import java.util.ArrayList;
import java.util.LinkedHashMap;

/**
 * Undirected, weighted graph. Each Edge is stored once; correlation is symmetric,
 * so an edge between A and B links both ways.
 */
public class Graph {
    private LinkedHashMap<String, Node> nodes;
    private ArrayList<Edge> edges;

    public Graph() {
        this.nodes = new LinkedHashMap<>();
        this.edges = new ArrayList<>();
    }

    public void addNode(String ticker) {
        nodes.putIfAbsent(ticker, new Node(ticker));
    }

    public void addEdge(String tickerA, String tickerB, double weight) {
        Node a = nodes.get(tickerA);
        Node b = nodes.get(tickerB);
        if (a != null && b != null && a != b) {
            edges.add(new Edge(a, b, weight));
        }
    }

    public LinkedHashMap<String, Node> getNodes() {
        return nodes;
    }

    public ArrayList<Edge> getEdges() {
        return edges;
    }

    public void printGraph() {
        System.out.println("Nodes (" + nodes.size() + "): " + nodes.keySet());
        System.out.println("Edges (" + edges.size() + "):");
        for (Edge e : edges) {
            System.out.println("  " + e);
        }
    }
}
