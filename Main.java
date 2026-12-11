import java.io.BufferedReader;
import java.io.File;
import java.io.FileReader;

/**
 * Usage: java Main [edges.csv] [nodes.csv] [pagerank_results.json]
 * Defaults to those three file names in the current directory.
 */
public class Main {
    public static void main(String[] args) throws Exception {
        String edgesPath = args.length > 0 ? args[0] : "edges.csv";
        String nodesPath = args.length > 1 ? args[1] : "nodes.csv";
        String outputPath = args.length > 2 ? args[2] : "pagerank_results.json";

        Graph graph = new Graph();

        // load every stock first, so stocks with no edges are still part of the network
        if (new File(nodesPath).exists()) {
            try (BufferedReader reader = new BufferedReader(new FileReader(nodesPath))) {
                reader.readLine(); // header
                String line;
                while ((line = reader.readLine()) != null) {
                    String ticker = line.trim();
                    if (!ticker.isEmpty()) graph.addNode(ticker);
                }
            }
        } else {
            System.out.println("Warning: " + nodesPath + " not found; using only stocks that appear in edges");
        }

        try (BufferedReader reader = new BufferedReader(new FileReader(edgesPath))) {
            reader.readLine(); // header
            String line;
            while ((line = reader.readLine()) != null) {
                if (line.isBlank()) continue;
                String[] parts = line.split(",");
                String stockA = parts[0].trim();
                String stockB = parts[1].trim();
                double weight = Double.parseDouble(parts[2].trim());

                graph.addNode(stockA);
                graph.addNode(stockB);
                graph.addEdge(stockA, stockB, weight);
            }
        }

        graph.printGraph();

        PageRankEngine engine = new PageRankEngine(graph);
        engine.run();

        System.out.println("\n--- Systemic Risk Rankings ---");
        graph.getNodes().values().stream()
            .sorted((a, b) -> Double.compare(b.getPageRankScore(), a.getPageRankScore()))
            .forEach(System.out::println);

        GraphExporter exporter = new GraphExporter(graph);
        exporter.exportToJSON(outputPath);
    }
}
