import com.sun.net.httpserver.*;
import java.io.*;
import java.net.*;
import java.net.http.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.time.Duration;
import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.locks.*;
import java.util.function.*;
import java.util.stream.*;

/**
 * VectorDB — Java port of the C++ VectorDB project.
 * Implements HNSW, KD-Tree, and Brute Force vector search.
 * RAG pipeline via local Ollama (https://ollama.com).
 *
 * Requirements: Java 11+, Ollama (optional for RAG features)
 * Compile:  javac -d out src/Main.java
 * Run:      java -cp out Main
 */
public class Main {

    static final int DIMS = 16; // demo vector dimensions

    // =====================================================================
    // DATA TYPES
    // =====================================================================
    static class VectorItem {
        int id;
        String metadata, category;
        float[] emb;

        VectorItem(int id, String metadata, String category, float[] emb) {
            this.id = id;
            this.metadata = metadata;
            this.category = category;
            this.emb = emb;
        }
    }

    @FunctionalInterface
    interface DistFn {
        float dist(float[] a, float[] b);
    }

    // =====================================================================
    // DISTANCE METRICS
    // =====================================================================
    static float euclidean(float[] a, float[] b) {
        float s = 0;
        for (int i = 0; i < a.length; i++) {
            float d = a[i] - b[i];
            s += d * d;
        }
        return (float) Math.sqrt(s);
    }

    static float cosine(float[] a, float[] b) {
        float dot = 0, na = 0, nb = 0;
        for (int i = 0; i < a.length; i++) {
            dot += a[i] * b[i];
            na  += a[i] * a[i];
            nb  += b[i] * b[i];
        }
        if (na < 1e-9f || nb < 1e-9f) return 1.0f;
        return 1.0f - dot / (float)(Math.sqrt(na) * Math.sqrt(nb));
    }

    static float manhattan(float[] a, float[] b) {
        float s = 0;
        for (int i = 0; i < a.length; i++) s += Math.abs(a[i] - b[i]);
        return s;
    }

    static DistFn getDistFn(String m) {
        if ("cosine".equals(m))    return Main::cosine;
        if ("manhattan".equals(m)) return Main::manhattan;
        return Main::euclidean;
    }

    // =====================================================================
    // BRUTE FORCE  O(N·d)
    // =====================================================================
    static class BruteForce {
        final List<VectorItem> items = new ArrayList<>();

        void insert(VectorItem v) { items.add(v); }

        /** Returns list of {distance, id} pairs sorted ascending. */
        List<float[]> knn(float[] q, int k, DistFn dist) {
            List<float[]> r = new ArrayList<>();
            for (VectorItem v : items) r.add(new float[]{dist.dist(q, v.emb), v.id});
            r.sort(Comparator.comparingDouble(x -> x[0]));
            return r.size() > k ? new ArrayList<>(r.subList(0, k)) : r;
        }

        void remove(int id) { items.removeIf(v -> v.id == id); }
    }

    // =====================================================================
    // KD-TREE  O(log N) for low dimensions
    // =====================================================================
    static class KDNode {
        VectorItem item;
        KDNode left, right;
        KDNode(VectorItem v) { this.item = v; }
    }

    static class KDTree {
        KDNode root;
        final int dims;

        KDTree(int dims) { this.dims = dims; }

        private KDNode ins(KDNode n, VectorItem v, int d) {
            if (n == null) return new KDNode(v);
            int ax = d % dims;
            if (v.emb[ax] < n.item.emb[ax]) n.left  = ins(n.left,  v, d + 1);
            else                             n.right = ins(n.right, v, d + 1);
            return n;
        }

        void insert(VectorItem v) { root = ins(root, v, 0); }

        private void search(KDNode n, float[] q, int k, int d, DistFn dist,
                            PriorityQueue<float[]> heap) {
            if (n == null) return;
            float dn = dist.dist(q, n.item.emb);
            // max-heap: if smaller than worst, replace
            if (heap.size() < k || dn < heap.peek()[0]) {
                heap.offer(new float[]{dn, n.item.id});
                if (heap.size() > k) heap.poll();
            }
            int ax = d % dims;
            float diff = q[ax] - n.item.emb[ax];
            KDNode closer  = diff < 0 ? n.left  : n.right;
            KDNode farther = diff < 0 ? n.right : n.left;
            search(closer,  q, k, d + 1, dist, heap);
            if (heap.size() < k || Math.abs(diff) < heap.peek()[0])
                search(farther, q, k, d + 1, dist, heap);
        }

        /** Returns list of {distance, id} pairs sorted ascending. */
        List<float[]> knn(float[] q, int k, DistFn dist) {
            // max-heap by distance so we can prune efficiently
            PriorityQueue<float[]> heap = new PriorityQueue<>(
                    Comparator.comparingDouble((float[] x) -> x[0]).reversed());
            search(root, q, k, 0, dist, heap);
            List<float[]> r = new ArrayList<>(heap);
            r.sort(Comparator.comparingDouble(x -> x[0]));
            return r;
        }

        void rebuild(List<VectorItem> items) {
            root = null;
            for (VectorItem v : items) insert(v);
        }
    }

    // =====================================================================
    // HNSW — Hierarchical Navigable Small World  O(log N)
    // =====================================================================
    static class HNSW {

        static class Node {
            VectorItem item;
            int maxLyr;
            List<List<Integer>> nbrs; // adjacency lists per layer

            Node(VectorItem item, int maxLyr) {
                this.item   = item;
                this.maxLyr = maxLyr;
                this.nbrs   = new ArrayList<>();
                for (int i = 0; i <= maxLyr; i++) nbrs.add(new ArrayList<>());
            }
        }

        final Map<Integer, Node> G = new HashMap<>();
        final int M, M0, efBuild;
        final float mL;
        int topLayer = -1, entryPt = -1;
        final Random rng = new Random(42);

        HNSW(int m, int efBuild) {
            this.M       = m;
            this.M0      = 2 * m;
            this.efBuild = efBuild;
            this.mL      = (float)(1.0 / Math.log(m));
        }

        private int randLevel() {
            return (int) Math.floor(-Math.log(rng.nextFloat()) * mL);
        }

        /** Beam search on one layer. Returns candidates sorted by distance asc. */
        private List<float[]> searchLayer(float[] q, int ep, int ef, int lyr, DistFn dist) {
            Set<Integer> vis = new HashSet<>();
            // min-heap for candidates
            PriorityQueue<float[]> cands = new PriorityQueue<>(Comparator.comparingDouble(x -> x[0]));
            // max-heap for result set (bounded by ef)
            PriorityQueue<float[]> found = new PriorityQueue<>(
                    Comparator.comparingDouble((float[] x) -> x[0]).reversed());

            float d0 = dist.dist(q, G.get(ep).item.emb);
            vis.add(ep);
            cands.offer(new float[]{d0, ep});
            found.offer(new float[]{d0, ep});

            while (!cands.isEmpty()) {
                float[] top = cands.poll();
                float cd = top[0]; int cid = (int) top[1];
                if (found.size() >= ef && cd > found.peek()[0]) break;

                Node cn = G.get(cid);
                if (cn == null || lyr >= cn.nbrs.size()) continue;

                for (int nid : cn.nbrs.get(lyr)) {
                    if (vis.contains(nid) || !G.containsKey(nid)) continue;
                    vis.add(nid);
                    float nd = dist.dist(q, G.get(nid).item.emb);
                    if (found.size() < ef || nd < found.peek()[0]) {
                        cands.offer(new float[]{nd, nid});
                        found.offer(new float[]{nd, nid});
                        if (found.size() > ef) found.poll();
                    }
                }
            }

            List<float[]> res = new ArrayList<>(found);
            res.sort(Comparator.comparingDouble(x -> x[0]));
            return res;
        }

        void insert(VectorItem item, DistFn dist) {
            int id  = item.id;
            int lvl = randLevel();
            G.put(id, new Node(item, lvl));

            if (entryPt == -1) { entryPt = id; topLayer = lvl; return; }

            int ep = entryPt;

            // Greedy descent from topLayer down to lvl+1 (skip insert layers)
            for (int lc = topLayer; lc > lvl; lc--) {
                if (G.containsKey(ep) && lc < G.get(ep).nbrs.size()) {
                    List<float[]> W = searchLayer(item.emb, ep, 1, lc, dist);
                    if (!W.isEmpty()) ep = (int) W.get(0)[1];
                }
            }

            // Insert into layers lvl..0
            for (int lc = Math.min(topLayer, lvl); lc >= 0; lc--) {
                List<float[]> W = searchLayer(item.emb, ep, efBuild, lc, dist);
                int maxM = (lc == 0) ? M0 : M;

                // Select M nearest as neighbours
                List<Integer> sel = new ArrayList<>();
                for (int i = 0; i < Math.min(W.size(), maxM); i++) sel.add((int) W.get(i)[1]);
                G.get(id).nbrs.set(lc, new ArrayList<>(sel));

                // Bidirectional connect & prune
                for (int nid : sel) {
                    if (!G.containsKey(nid)) continue;
                    Node nn = G.get(nid);
                    while (nn.nbrs.size() <= lc) nn.nbrs.add(new ArrayList<>());
                    nn.nbrs.get(lc).add(id);

                    if (nn.nbrs.get(lc).size() > maxM) {
                        List<float[]> ds = new ArrayList<>();
                        for (int c : nn.nbrs.get(lc))
                            if (G.containsKey(c))
                                ds.add(new float[]{dist.dist(G.get(nid).item.emb, G.get(c).item.emb), c});
                        ds.sort(Comparator.comparingDouble(x -> x[0]));
                        List<Integer> pruned = new ArrayList<>();
                        for (int i = 0; i < maxM && i < ds.size(); i++) pruned.add((int) ds.get(i)[1]);
                        nn.nbrs.set(lc, pruned);
                    }
                }

                if (!W.isEmpty()) ep = (int) W.get(0)[1];
            }

            if (lvl > topLayer) { topLayer = lvl; entryPt = id; }
        }

        /** Returns up to k nearest {distance, id} pairs. */
        List<float[]> knn(float[] q, int k, int ef, DistFn dist) {
            if (entryPt == -1) return new ArrayList<>();
            int ep = entryPt;
            for (int lc = topLayer; lc > 0; lc--) {
                if (G.containsKey(ep) && lc < G.get(ep).nbrs.size()) {
                    List<float[]> W = searchLayer(q, ep, 1, lc, dist);
                    if (!W.isEmpty()) ep = (int) W.get(0)[1];
                }
            }
            List<float[]> W = searchLayer(q, ep, Math.max(ef, k), 0, dist);
            return W.size() > k ? new ArrayList<>(W.subList(0, k)) : W;
        }

        void remove(int id) {
            if (!G.containsKey(id)) return;
            for (Node nd : G.values())
                for (List<Integer> layer : nd.nbrs)
                    layer.removeIf(n -> n == id);
            if (entryPt == id) {
                entryPt = -1;
                for (int nid : G.keySet()) { if (nid != id) { entryPt = nid; break; } }
            }
            G.remove(id);
        }

        // ── Graph info for /hnsw-info endpoint ────────────────────────
        static class GraphInfo {
            int topLayer, nodeCount;
            int[] nodesPerLayer, edgesPerLayer;
            List<int[]>    nodes = new ArrayList<>(); // {id, maxLyr}
            List<String>   nodeMeta = new ArrayList<>(), nodeCat = new ArrayList<>();
            List<int[]>    edges = new ArrayList<>(); // {src, dst, lyr}
        }

        GraphInfo getInfo() {
            GraphInfo gi    = new GraphInfo();
            gi.topLayer     = topLayer;
            gi.nodeCount    = G.size();
            int maxL        = Math.max(topLayer + 1, 1);
            gi.nodesPerLayer = new int[maxL];
            gi.edgesPerLayer = new int[maxL];

            for (Map.Entry<Integer, Node> e : G.entrySet()) {
                int id = e.getKey(); Node nd = e.getValue();
                gi.nodes.add(new int[]{id, nd.maxLyr});
                gi.nodeMeta.add(nd.item.metadata);
                gi.nodeCat.add(nd.item.category);
                for (int lc = 0; lc <= nd.maxLyr && lc < maxL; lc++) {
                    gi.nodesPerLayer[lc]++;
                    if (lc < nd.nbrs.size())
                        for (int nid : nd.nbrs.get(lc))
                            if (id < nid) {
                                gi.edgesPerLayer[lc]++;
                                gi.edges.add(new int[]{id, nid, lc});
                            }
                }
            }
            return gi;
        }

        int size() { return G.size(); }
    }

    // =====================================================================
    // VECTOR DATABASE — unified demo 16D index
    // =====================================================================
    static class VectorDB {
        final Map<Integer, VectorItem> store = new HashMap<>();
        final BruteForce bf  = new BruteForce();
        final KDTree     kdt;
        final HNSW       hnsw = new HNSW(16, 200);
        final ReentrantLock mu = new ReentrantLock();
        int nextId = 1;
        final int dims;

        VectorDB(int dims) { this.dims = dims; this.kdt = new KDTree(dims); }

        int insert(String meta, String cat, float[] emb, DistFn dist) {
            mu.lock();
            try {
                VectorItem v = new VectorItem(nextId++, meta, cat, emb);
                store.put(v.id, v);
                bf.insert(v); kdt.insert(v); hnsw.insert(v, dist);
                return v.id;
            } finally { mu.unlock(); }
        }

        boolean remove(int id) {
            mu.lock();
            try {
                if (!store.containsKey(id)) return false;
                store.remove(id); bf.remove(id); hnsw.remove(id);
                kdt.rebuild(new ArrayList<>(store.values()));
                return true;
            } finally { mu.unlock(); }
        }

        // ── Result types ───────────────────────────────────────────────
        static class Hit {
            int id; String meta, cat; float[] emb; float dist;
        }
        static class SearchOut {
            List<Hit> hits = new ArrayList<>();
            long us; String algo, metric;
        }
        static class BenchOut {
            long bfUs, kdUs, hnswUs; int n;
        }

        SearchOut search(float[] q, int k, String metric, String algo) {
            mu.lock();
            try {
                DistFn dfn = getDistFn(metric);
                long t0 = System.nanoTime();
                List<float[]> raw;
                switch (algo) {
                    case "bruteforce": raw = bf.knn(q, k, dfn);          break;
                    case "kdtree":     raw = kdt.knn(q, k, dfn);         break;
                    default:           raw = hnsw.knn(q, k, 50, dfn);    break;
                }
                long us = (System.nanoTime() - t0) / 1000;
                SearchOut out = new SearchOut();
                out.us = us; out.algo = algo; out.metric = metric;
                for (float[] r : raw) {
                    int rid = (int) r[1];
                    if (store.containsKey(rid)) {
                        Hit h = new Hit();
                        h.id = rid; h.dist = r[0];
                        h.meta = store.get(rid).metadata;
                        h.cat  = store.get(rid).category;
                        h.emb  = store.get(rid).emb;
                        out.hits.add(h);
                    }
                }
                return out;
            } finally { mu.unlock(); }
        }

        BenchOut benchmark(float[] q, int k, String metric) {
            mu.lock();
            try {
                DistFn dfn = getDistFn(metric);
                BenchOut b = new BenchOut(); b.n = store.size();
                long t;
                t = System.nanoTime(); bf.knn(q, k, dfn);       b.bfUs   = (System.nanoTime()-t)/1000;
                t = System.nanoTime(); kdt.knn(q, k, dfn);      b.kdUs   = (System.nanoTime()-t)/1000;
                t = System.nanoTime(); hnsw.knn(q, k, 50, dfn); b.hnswUs = (System.nanoTime()-t)/1000;
                return b;
            } finally { mu.unlock(); }
        }

        List<VectorItem> all() {
            mu.lock();
            try { return new ArrayList<>(store.values()); }
            finally { mu.unlock(); }
        }

        HNSW.GraphInfo hnswInfo() {
            mu.lock();
            try { return hnsw.getInfo(); }
            finally { mu.unlock(); }
        }

        int size() { mu.lock(); try { return store.size(); } finally { mu.unlock(); } }
    }

    // =====================================================================
    // DOCUMENT DATABASE — HNSW over real Ollama embeddings
    // =====================================================================
    static class DocItem {
        int id; String title, text; float[] emb;
        DocItem(int id, String title, String text, float[] emb) {
            this.id = id; this.title = title; this.text = text; this.emb = emb;
        }
    }

    static class DocumentDB {
        final Map<Integer, DocItem> store = new HashMap<>();
        final HNSW      hnsw = new HNSW(16, 200);
        final BruteForce bf  = new BruteForce();
        final ReentrantLock mu = new ReentrantLock();
        int nextId = 1, dims = 0;

        int insert(String title, String text, float[] emb) {
            mu.lock();
            try {
                if (dims == 0) dims = emb.length;
                DocItem item = new DocItem(nextId++, title, text, emb);
                store.put(item.id, item);
                VectorItem vi = new VectorItem(item.id, title, "doc", emb);
                hnsw.insert(vi, Main::cosine);
                bf.insert(vi);
                return item.id;
            } finally { mu.unlock(); }
        }

        /** Returns {distance, id} pairs for top-k matches. */
        List<float[]> search(float[] q, int k) {
            mu.lock();
            try {
                if (store.isEmpty()) return new ArrayList<>();
                List<float[]> raw = store.size() < 10
                        ? bf.knn(q, k, Main::cosine)
                        : hnsw.knn(q, k, 50, Main::cosine);
                return raw.stream().filter(r -> r[0] <= 0.7f).collect(Collectors.toList());
            } finally { mu.unlock(); }
        }

        boolean remove(int id) {
            mu.lock();
            try {
                if (!store.containsKey(id)) return false;
                store.remove(id); hnsw.remove(id); bf.remove(id);
                return true;
            } finally { mu.unlock(); }
        }

        List<DocItem> all() {
            mu.lock();
            try { return new ArrayList<>(store.values()); }
            finally { mu.unlock(); }
        }

        int size()    { mu.lock(); try { return store.size(); } finally { mu.unlock(); } }
        int getDims() { return dims; }
    }

    // =====================================================================
    // OLLAMA CLIENT — wraps local Ollama REST API
    // =====================================================================
    static class OllamaClient {
        final String host;
        final int    port;
        String embedModel = "nomic-embed-text";
        String genModel   = "llama3.2";

        final HttpClient http = HttpClient.newBuilder()
                .connectTimeout(Duration.ofSeconds(3))
                .build();

        OllamaClient(String host, int port) { this.host = host; this.port = port; }

        boolean isAvailable() {
            try {
                HttpRequest req = HttpRequest.newBuilder()
                        .uri(URI.create("http://" + host + ":" + port + "/api/tags"))
                        .timeout(Duration.ofSeconds(2)).GET().build();
                return http.send(req, HttpResponse.BodyHandlers.ofString()).statusCode() == 200;
            } catch (Exception e) { return false; }
        }

        float[] embed(String text) {
            try {
                String body = "{\"model\":\"" + embedModel + "\",\"prompt\":\"" + escJson(text) + "\"}";
                HttpRequest req = HttpRequest.newBuilder()
                        .uri(URI.create("http://" + host + ":" + port + "/api/embeddings"))
                        .timeout(Duration.ofSeconds(30))
                        .header("Content-Type", "application/json")
                        .POST(HttpRequest.BodyPublishers.ofString(body)).build();
                HttpResponse<String> res = http.send(req, HttpResponse.BodyHandlers.ofString());
                if (res.statusCode() != 200) return null;
                return parseEmbedding(res.body());
            } catch (Exception e) { return null; }
        }

        String generate(String prompt) {
            try {
                String body = "{\"model\":\"" + genModel + "\",\"prompt\":\"" + escJson(prompt) + "\",\"stream\":false}";
                HttpRequest req = HttpRequest.newBuilder()
                        .uri(URI.create("http://" + host + ":" + port + "/api/generate"))
                        .timeout(Duration.ofSeconds(180))
                        .header("Content-Type", "application/json")
                        .POST(HttpRequest.BodyPublishers.ofString(body)).build();
                HttpResponse<String> res = http.send(req, HttpResponse.BodyHandlers.ofString());
                if (res.statusCode() != 200) return "ERROR: Ollama unavailable. Run: ollama serve";
                return extractStr(res.body(), "response");
            } catch (Exception e) { return "ERROR: " + e.getMessage(); }
        }

        private float[] parseEmbedding(String body) {
            int p = body.indexOf("\"embedding\"");
            if (p < 0) return null;
            int start = body.indexOf('[', p);
            if (start < 0) return null;
            int end = start + 1, depth = 1;
            while (end < body.length() && depth > 0) {
                char c = body.charAt(end);
                if (c == '[') depth++; else if (c == ']') depth--;
                end++;
            }
            return parseVec(body.substring(start + 1, end - 1));
        }
    }

    // =====================================================================
    // TEXT CHUNKER
    // =====================================================================
    static List<String> chunkText(String text, int chunkWords, int overlapWords) {
        String[] words = text.trim().split("\\s+");
        if (words.length == 0)           return Collections.emptyList();
        if (words.length <= chunkWords)  return Collections.singletonList(text);
        List<String> chunks = new ArrayList<>();
        int step = chunkWords - overlapWords;
        for (int i = 0; i < words.length; i += step) {
            int end = Math.min(i + chunkWords, words.length);
            chunks.add(String.join(" ", Arrays.copyOfRange(words, i, end)));
            if (end == words.length) break;
        }
        return chunks;
    }

    // =====================================================================
    // JSON HELPERS
    // =====================================================================
    static String jS(String s) {
        if (s == null) return "\"\"";
        StringBuilder o = new StringBuilder("\"");
        for (char c : s.toCharArray()) {
            switch (c) {
                case '"':  o.append("\\\""); break;
                case '\\': o.append("\\\\"); break;
                case '\n': o.append("\\n");  break;
                case '\r': o.append("\\r");  break;
                case '\t': o.append("\\t");  break;
                default:   o.append(c);
            }
        }
        return o.append('"').toString();
    }

    static String jVec(float[] v) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < v.length; i++) {
            if (i > 0) sb.append(',');
            sb.append(String.format("%.4f", v[i]));
        }
        return sb.append(']').toString();
    }

    static float[] parseVec(String s) {
        if (s == null || s.isBlank()) return new float[0];
        String[] parts = s.split(",");
        List<Float> vals = new ArrayList<>();
        for (String p : parts) {
            try { vals.add(Float.parseFloat(p.trim())); } catch (Exception ignored) {}
        }
        float[] r = new float[vals.size()];
        for (int i = 0; i < vals.size(); i++) r[i] = vals.get(i);
        return r;
    }

    static String extractStr(String body, String key) {
        if (body == null) return "";
        int p = body.indexOf('"' + key + '"');
        if (p < 0) return "";
        p = body.indexOf(':', p) + 1;
        while (p < body.length() && (body.charAt(p) == ' ' || body.charAt(p) == '\t')) p++;
        if (p >= body.length() || body.charAt(p) != '"') return "";
        p++;
        StringBuilder result = new StringBuilder();
        while (p < body.length()) {
            char c = body.charAt(p);
            if (c == '"') break;
            if (c == '\\' && p + 1 < body.length()) {
                p++;
                switch (body.charAt(p)) {
                    case '"':  result.append('"');  break;
                    case '\\': result.append('\\'); break;
                    case 'n':  result.append('\n'); break;
                    case 'r':  result.append('\r'); break;
                    case 't':  result.append('\t'); break;
                    default:   result.append(body.charAt(p));
                }
            } else result.append(c);
            p++;
        }
        return result.toString();
    }

    static int extractInt(String body, String key, int def) {
        int p = body.indexOf('"' + key + '"');
        if (p < 0) return def;
        p = body.indexOf(':', p) + 1;
        while (p < body.length() && (body.charAt(p) == ' ' || body.charAt(p) == '\t')) p++;
        try {
            int end = p;
            while (end < body.length() &&
                   (Character.isDigit(body.charAt(end)) || body.charAt(end) == '-')) end++;
            return Integer.parseInt(body.substring(p, end));
        } catch (Exception e) { return def; }
    }

    static String extractArrayStr(String body, String key) {
        int p = body.indexOf('"' + key + '"');
        if (p < 0) return "";
        int start = body.indexOf('[', p);
        if (start < 0) return "";
        int end = body.indexOf(']', start);
        if (end < 0) return "";
        return body.substring(start + 1, end);
    }

    static String escJson(String s) {
        if (s == null) return "";
        StringBuilder o = new StringBuilder();
        for (char c : s.toCharArray()) {
            switch (c) {
                case '"':  o.append("\\\""); break;
                case '\\': o.append("\\\\"); break;
                case '\n': o.append("\\n");  break;
                case '\r': o.append("\\r");  break;
                case '\t': o.append("\\t");  break;
                default:   o.append(c);
            }
        }
        return o.toString();
    }

    // =====================================================================
    // HTTP HELPERS
    // =====================================================================
    static String readBody(InputStream is) throws IOException {
        return new String(is.readAllBytes(), StandardCharsets.UTF_8);
    }

    static void sendJson(HttpExchange ex, int status, String body) throws IOException {
        ex.getResponseHeaders().set("Content-Type",                  "application/json");
        ex.getResponseHeaders().set("Access-Control-Allow-Origin",   "*");
        ex.getResponseHeaders().set("Access-Control-Allow-Methods",  "GET, POST, DELETE, OPTIONS");
        ex.getResponseHeaders().set("Access-Control-Allow-Headers",  "Content-Type");
        byte[] bytes = body.getBytes(StandardCharsets.UTF_8);
        ex.sendResponseHeaders(status, bytes.length);
        try (OutputStream os = ex.getResponseBody()) { os.write(bytes); }
    }

    static Map<String, String> parseQuery(String query) {
        Map<String, String> map = new LinkedHashMap<>();
        if (query == null || query.isBlank()) return map;
        for (String part : query.split("&")) {
            String[] kv = part.split("=", 2);
            if (kv.length == 2) {
                try {
                    map.put(URLDecoder.decode(kv[0], StandardCharsets.UTF_8),
                            URLDecoder.decode(kv[1], StandardCharsets.UTF_8));
                } catch (Exception ignored) {}
            }
        }
        return map;
    }

    // =====================================================================
    // DEMO DATA (16D categorical vectors)
    // Dims 0-3: CS | Dims 4-7: Math | Dims 8-11: Food | Dims 12-15: Sports
    // =====================================================================
    static void loadDemo(VectorDB db) {
        DistFn d = Main::cosine;
        db.insert("Linked List: nodes connected by pointers", "cs",
            new float[]{0.90f,0.85f,0.72f,0.68f,0.12f,0.08f,0.15f,0.10f,0.05f,0.08f,0.06f,0.09f,0.07f,0.11f,0.08f,0.06f}, d);
        db.insert("Binary Search Tree: O(log n) search and insert", "cs",
            new float[]{0.88f,0.82f,0.78f,0.74f,0.15f,0.10f,0.08f,0.12f,0.06f,0.07f,0.08f,0.05f,0.09f,0.06f,0.07f,0.10f}, d);
        db.insert("Dynamic Programming: memoization overlapping subproblems", "cs",
            new float[]{0.82f,0.76f,0.88f,0.80f,0.20f,0.18f,0.12f,0.09f,0.07f,0.06f,0.08f,0.07f,0.08f,0.09f,0.06f,0.07f}, d);
        db.insert("Graph BFS and DFS: breadth and depth first traversal", "cs",
            new float[]{0.85f,0.80f,0.75f,0.82f,0.18f,0.14f,0.10f,0.08f,0.06f,0.09f,0.07f,0.06f,0.10f,0.08f,0.09f,0.07f}, d);
        db.insert("Hash Table: O(1) lookup with collision chaining", "cs",
            new float[]{0.87f,0.78f,0.70f,0.76f,0.13f,0.11f,0.09f,0.14f,0.08f,0.07f,0.06f,0.08f,0.07f,0.10f,0.08f,0.09f}, d);
        db.insert("Calculus: derivatives integrals and limits", "math",
            new float[]{0.12f,0.15f,0.18f,0.10f,0.91f,0.86f,0.78f,0.72f,0.08f,0.06f,0.07f,0.09f,0.07f,0.08f,0.06f,0.10f}, d);
        db.insert("Linear Algebra: matrices eigenvalues eigenvectors", "math",
            new float[]{0.20f,0.18f,0.15f,0.12f,0.88f,0.90f,0.82f,0.76f,0.09f,0.07f,0.08f,0.06f,0.10f,0.07f,0.08f,0.09f}, d);
        db.insert("Probability: distributions random variables Bayes theorem", "math",
            new float[]{0.15f,0.12f,0.20f,0.18f,0.84f,0.80f,0.88f,0.82f,0.07f,0.08f,0.06f,0.10f,0.09f,0.06f,0.09f,0.08f}, d);
        db.insert("Number Theory: primes modular arithmetic RSA cryptography", "math",
            new float[]{0.22f,0.16f,0.14f,0.20f,0.80f,0.85f,0.76f,0.90f,0.08f,0.09f,0.07f,0.06f,0.08f,0.10f,0.07f,0.06f}, d);
        db.insert("Combinatorics: permutations combinations generating functions", "math",
            new float[]{0.18f,0.20f,0.16f,0.14f,0.86f,0.78f,0.84f,0.80f,0.06f,0.07f,0.09f,0.08f,0.06f,0.09f,0.10f,0.07f}, d);
        db.insert("Neapolitan Pizza: wood-fired dough San Marzano tomatoes", "food",
            new float[]{0.08f,0.06f,0.09f,0.07f,0.07f,0.08f,0.06f,0.09f,0.90f,0.86f,0.78f,0.72f,0.08f,0.06f,0.09f,0.07f}, d);
        db.insert("Sushi: vinegared rice raw fish and nori rolls", "food",
            new float[]{0.06f,0.08f,0.07f,0.09f,0.09f,0.06f,0.08f,0.07f,0.86f,0.90f,0.82f,0.76f,0.07f,0.09f,0.06f,0.08f}, d);
        db.insert("Ramen: noodle soup with chashu pork and soft-boiled eggs", "food",
            new float[]{0.09f,0.07f,0.06f,0.08f,0.08f,0.09f,0.07f,0.06f,0.82f,0.78f,0.90f,0.84f,0.09f,0.07f,0.08f,0.06f}, d);
        db.insert("Tacos: corn tortillas with carnitas salsa and cilantro", "food",
            new float[]{0.07f,0.09f,0.08f,0.06f,0.06f,0.07f,0.09f,0.08f,0.78f,0.82f,0.86f,0.90f,0.06f,0.08f,0.07f,0.09f}, d);
        db.insert("Croissant: laminated pastry with buttery flaky layers", "food",
            new float[]{0.06f,0.07f,0.10f,0.09f,0.10f,0.06f,0.07f,0.10f,0.85f,0.80f,0.76f,0.82f,0.09f,0.07f,0.10f,0.06f}, d);
        db.insert("Basketball: fast-paced shooting dribbling slam dunks", "sports",
            new float[]{0.09f,0.07f,0.08f,0.10f,0.08f,0.09f,0.07f,0.06f,0.08f,0.07f,0.09f,0.06f,0.91f,0.85f,0.78f,0.72f}, d);
        db.insert("Football: tackles touchdowns field goals and strategy", "sports",
            new float[]{0.07f,0.09f,0.06f,0.08f,0.09f,0.07f,0.10f,0.08f,0.07f,0.09f,0.08f,0.07f,0.87f,0.89f,0.82f,0.76f}, d);
        db.insert("Tennis: racket volleys groundstrokes and Wimbledon serves", "sports",
            new float[]{0.08f,0.06f,0.09f,0.07f,0.07f,0.08f,0.06f,0.09f,0.09f,0.06f,0.07f,0.08f,0.83f,0.80f,0.88f,0.82f}, d);
        db.insert("Chess: openings endgames tactics strategic board game", "sports",
            new float[]{0.25f,0.20f,0.22f,0.18f,0.22f,0.18f,0.20f,0.15f,0.06f,0.08f,0.07f,0.09f,0.80f,0.84f,0.78f,0.90f}, d);
        db.insert("Swimming: butterfly freestyle backstroke Olympic competition", "sports",
            new float[]{0.06f,0.08f,0.07f,0.09f,0.08f,0.06f,0.09f,0.07f,0.10f,0.08f,0.06f,0.07f,0.85f,0.82f,0.86f,0.80f}, d);
    }

    // =====================================================================
    // MAIN — HTTP SERVER
    // =====================================================================
    public static void main(String[] args) throws Exception {
        VectorDB    db     = new VectorDB(DIMS);
        DocumentDB  docDB  = new DocumentDB();
        OllamaClient ollama = new OllamaClient("127.0.0.1", 11434);

        loadDemo(db);

        boolean ollamaUp = ollama.isAvailable();
        System.out.println("=== VectorDB Engine (Java) ===");
        System.out.println("http://localhost:8080");
        System.out.println(db.size() + " demo vectors | " + DIMS + " dims | HNSW+KD-Tree+BruteForce");
        System.out.println("Ollama: " + (ollamaUp ? "ONLINE" : "OFFLINE (install from ollama.com)"));
        if (ollamaUp)
            System.out.println("  embed: " + ollama.embedModel + "  gen: " + ollama.genModel);

        HttpServer server = HttpServer.create(new InetSocketAddress(8080), 0);
        server.setExecutor(Executors.newCachedThreadPool());

        // ── Serve index.html ──────────────────────────────────────────
        server.createContext("/", ex -> {
            String path = ex.getRequestURI().getPath();
            if ("OPTIONS".equals(ex.getRequestMethod())) { sendJson(ex, 204, ""); return; }
            // Only serve root path as index.html
            if (!"/".equals(path) && !"/index.html".equals(path)) {
                sendJson(ex, 404, "{\"error\":\"not found\"}"); return;
            }
            File f = new File("index.html");
            if (!f.exists()) { sendJson(ex, 404, "{\"error\":\"index.html not found in current directory\"}"); return; }
            byte[] data = Files.readAllBytes(f.toPath());
            ex.getResponseHeaders().set("Content-Type", "text/html");
            ex.sendResponseHeaders(200, data.length);
            try (OutputStream os = ex.getResponseBody()) { os.write(data); }
        });

        // ── GET /search ───────────────────────────────────────────────
        server.createContext("/search", ex -> {
            if ("OPTIONS".equals(ex.getRequestMethod())) { sendJson(ex, 204, ""); return; }
            Map<String,String> p = parseQuery(ex.getRequestURI().getRawQuery());
            float[] q = parseVec(p.get("v"));
            if (q.length != DIMS) { sendJson(ex, 400, "{\"error\":\"need "+DIMS+"D vector\"}"); return; }
            int k = 5; try { k = Integer.parseInt(p.getOrDefault("k","5")); } catch (Exception ignored) {}
            String metric = p.getOrDefault("metric", "cosine");
            String algo   = p.getOrDefault("algo",   "hnsw");
            VectorDB.SearchOut out = db.search(q, k, metric, algo);
            StringBuilder sb = new StringBuilder("{\"results\":[");
            for (int i = 0; i < out.hits.size(); i++) {
                if (i > 0) sb.append(',');
                VectorDB.Hit h = out.hits.get(i);
                sb.append("{\"id\":").append(h.id)
                  .append(",\"metadata\":").append(jS(h.meta))
                  .append(",\"category\":").append(jS(h.cat))
                  .append(",\"distance\":").append(String.format("%.6f", h.dist))
                  .append(",\"embedding\":").append(jVec(h.emb)).append('}');
            }
            sb.append("],\"latencyUs\":").append(out.us)
              .append(",\"algo\":").append(jS(out.algo))
              .append(",\"metric\":").append(jS(out.metric)).append('}');
            sendJson(ex, 200, sb.toString());
        });

        // ── POST /insert ──────────────────────────────────────────────
        server.createContext("/insert", ex -> {
            if ("OPTIONS".equals(ex.getRequestMethod())) { sendJson(ex, 204, ""); return; }
            String body = readBody(ex.getRequestBody());
            String meta = extractStr(body, "metadata");
            String cat  = extractStr(body, "category");
            float[] emb = parseVec(extractArrayStr(body, "embedding"));
            if (meta.isEmpty() || emb.length != DIMS) {
                sendJson(ex, 400, "{\"error\":\"invalid body\"}"); return;
            }
            int id = db.insert(meta, cat, emb, Main::cosine);
            sendJson(ex, 200, "{\"id\":" + id + "}");
        });

        // ── DELETE /delete/{id} ───────────────────────────────────────
        server.createContext("/delete/", ex -> {
            if ("OPTIONS".equals(ex.getRequestMethod())) { sendJson(ex, 204, ""); return; }
            if (!"DELETE".equals(ex.getRequestMethod())) { sendJson(ex, 405, "{}"); return; }
            try {
                String uriPath = ex.getRequestURI().getPath();
                int id = Integer.parseInt(uriPath.substring(uriPath.lastIndexOf('/') + 1));
                sendJson(ex, 200, "{\"ok\":" + db.remove(id) + "}");
            } catch (Exception e) { sendJson(ex, 400, "{\"error\":\"invalid id\"}"); }
        });

        // ── GET /items ────────────────────────────────────────────────
        server.createContext("/items", ex -> {
            if ("OPTIONS".equals(ex.getRequestMethod())) { sendJson(ex, 204, ""); return; }
            List<VectorItem> items = db.all();
            StringBuilder sb = new StringBuilder("[");
            for (int i = 0; i < items.size(); i++) {
                if (i > 0) sb.append(',');
                VectorItem v = items.get(i);
                sb.append("{\"id\":").append(v.id)
                  .append(",\"metadata\":").append(jS(v.metadata))
                  .append(",\"category\":").append(jS(v.category))
                  .append(",\"embedding\":").append(jVec(v.emb)).append('}');
            }
            sendJson(ex, 200, sb.append(']').toString());
        });

        // ── GET /benchmark ────────────────────────────────────────────
        server.createContext("/benchmark", ex -> {
            if ("OPTIONS".equals(ex.getRequestMethod())) { sendJson(ex, 204, ""); return; }
            Map<String,String> p = parseQuery(ex.getRequestURI().getRawQuery());
            float[] q = parseVec(p.get("v"));
            if (q.length != DIMS) { sendJson(ex, 400, "{\"error\":\"need "+DIMS+"D vector\"}"); return; }
            int k = 5; try { k = Integer.parseInt(p.getOrDefault("k","5")); } catch (Exception ignored) {}
            VectorDB.BenchOut b = db.benchmark(q, k, p.getOrDefault("metric","cosine"));
            sendJson(ex, 200, "{\"bruteforceUs\":" + b.bfUs + ",\"kdtreeUs\":" + b.kdUs +
                    ",\"hnswUs\":" + b.hnswUs + ",\"itemCount\":" + b.n + "}");
        });

        // ── GET /hnsw-info ────────────────────────────────────────────
        server.createContext("/hnsw-info", ex -> {
            if ("OPTIONS".equals(ex.getRequestMethod())) { sendJson(ex, 204, ""); return; }
            HNSW.GraphInfo gi = db.hnswInfo();
            StringBuilder sb = new StringBuilder();
            sb.append("{\"topLayer\":").append(gi.topLayer)
              .append(",\"nodeCount\":").append(gi.nodeCount)
              .append(",\"nodesPerLayer\":[");
            for (int i = 0; i < gi.nodesPerLayer.length; i++) { if(i>0)sb.append(','); sb.append(gi.nodesPerLayer[i]); }
            sb.append("],\"edgesPerLayer\":[");
            for (int i = 0; i < gi.edgesPerLayer.length; i++) { if(i>0)sb.append(','); sb.append(gi.edgesPerLayer[i]); }
            sb.append("],\"nodes\":[");
            for (int i = 0; i < gi.nodes.size(); i++) {
                if (i > 0) sb.append(',');
                int[] n = gi.nodes.get(i);
                sb.append("{\"id\":").append(n[0])
                  .append(",\"metadata\":").append(jS(gi.nodeMeta.get(i)))
                  .append(",\"category\":").append(jS(gi.nodeCat.get(i)))
                  .append(",\"maxLyr\":").append(n[1]).append('}');
            }
            sb.append("],\"edges\":[");
            for (int i = 0; i < gi.edges.size(); i++) {
                if (i > 0) sb.append(',');
                int[] e = gi.edges.get(i);
                sb.append("{\"src\":").append(e[0]).append(",\"dst\":").append(e[1]).append(",\"lyr\":").append(e[2]).append('}');
            }
            sb.append("]}");
            sendJson(ex, 200, sb.toString());
        });

        // ── GET /stats ────────────────────────────────────────────────
        server.createContext("/stats", ex -> {
            if ("OPTIONS".equals(ex.getRequestMethod())) { sendJson(ex, 204, ""); return; }
            sendJson(ex, 200, "{\"demoVectors\":" + db.size() + ",\"docChunks\":" + docDB.size() +
                    ",\"dims\":" + DIMS + ",\"docDims\":" + docDB.getDims() + "}");
        });

        // ── GET /status ───────────────────────────────────────────────
        server.createContext("/status", ex -> {
            if ("OPTIONS".equals(ex.getRequestMethod())) { sendJson(ex, 204, ""); return; }
            boolean up = ollama.isAvailable();
            sendJson(ex, 200, "{\"ollama\":" + up + ",\"embedModel\":" + jS(ollama.embedModel) +
                    ",\"genModel\":" + jS(ollama.genModel) + "}");
        });

        // ── POST /doc/insert ──────────────────────────────────────────
        server.createContext("/doc/insert", ex -> {
            if ("OPTIONS".equals(ex.getRequestMethod())) { sendJson(ex, 204, ""); return; }
            String body  = readBody(ex.getRequestBody());
            String title = extractStr(body, "title");
            String text  = extractStr(body, "text");
            if (title.isEmpty() || text.isEmpty()) {
                sendJson(ex, 400, "{\"error\":\"need title and text\"}"); return;
            }
            List<String> chunks = chunkText(text, 250, 30);
            List<Integer> ids   = new ArrayList<>();
            for (int i = 0; i < chunks.size(); i++) {
                float[] emb = ollama.embed(chunks.get(i));
                if (emb == null) {
                    sendJson(ex, 500, "{\"error\":\"Ollama unavailable. " +
                        "Install from https://ollama.com then run: " +
                        "ollama pull nomic-embed-text && ollama pull llama3.2\"}");
                    return;
                }
                String chunkTitle = chunks.size() > 1
                        ? title + " [" + (i+1) + "/" + chunks.size() + "]"
                        : title;
                ids.add(docDB.insert(chunkTitle, chunks.get(i), emb));
            }
            StringBuilder sb = new StringBuilder("{\"ids\":[");
            for (int i = 0; i < ids.size(); i++) { if(i>0) sb.append(','); sb.append(ids.get(i)); }
            sb.append("],\"chunks\":").append(chunks.size()).append(",\"dims\":").append(docDB.getDims()).append('}');
            sendJson(ex, 200, sb.toString());
        });

        // ── DELETE /doc/delete/{id} ───────────────────────────────────
        server.createContext("/doc/delete/", ex -> {
            if ("OPTIONS".equals(ex.getRequestMethod())) { sendJson(ex, 204, ""); return; }
            try {
                String uriPath = ex.getRequestURI().getPath();
                int id = Integer.parseInt(uriPath.substring(uriPath.lastIndexOf('/') + 1));
                sendJson(ex, 200, "{\"ok\":" + docDB.remove(id) + "}");
            } catch (Exception e) { sendJson(ex, 400, "{\"error\":\"invalid id\"}"); }
        });

        // ── GET /doc/list ─────────────────────────────────────────────
        server.createContext("/doc/list", ex -> {
            if ("OPTIONS".equals(ex.getRequestMethod())) { sendJson(ex, 204, ""); return; }
            List<DocItem> docs = docDB.all();
            StringBuilder sb = new StringBuilder("[");
            for (int i = 0; i < docs.size(); i++) {
                if (i > 0) sb.append(',');
                DocItem d = docs.get(i);
                String preview = d.text.length() > 120 ? d.text.substring(0, 120) + "…" : d.text;
                int wordCount  = d.text.trim().split("\\s+").length;
                sb.append("{\"id\":").append(d.id)
                  .append(",\"title\":").append(jS(d.title))
                  .append(",\"preview\":").append(jS(preview))
                  .append(",\"words\":").append(wordCount).append('}');
            }
            sendJson(ex, 200, sb.append(']').toString());
        });

        // ── POST /doc/search ──────────────────────────────────────────
        server.createContext("/doc/search", ex -> {
            if ("OPTIONS".equals(ex.getRequestMethod())) { sendJson(ex, 204, ""); return; }
            String body     = readBody(ex.getRequestBody());
            String question = extractStr(body, "question");
            int k           = extractInt(body, "k", 3);
            if (question.isEmpty()) { sendJson(ex, 400, "{\"error\":\"need question\"}"); return; }
            float[] qEmb = ollama.embed(question);
            if (qEmb == null) { sendJson(ex, 500, "{\"error\":\"Ollama unavailable\"}"); return; }
            List<float[]>  hits    = docDB.search(qEmb, k);
            List<DocItem>  allDocs = docDB.all();
            StringBuilder  sb      = new StringBuilder("{\"contexts\":[");
            boolean first = true;
            for (float[] h : hits) {
                int id = (int) h[1];
                for (DocItem dd : allDocs) {
                    if (dd.id == id) {
                        if (!first) sb.append(','); first = false;
                        sb.append("{\"id\":").append(dd.id)
                          .append(",\"title\":").append(jS(dd.title))
                          .append(",\"distance\":").append(String.format("%.4f", h[0])).append('}');
                        break;
                    }
                }
            }
            sb.append("]}");
            sendJson(ex, 200, sb.toString());
        });

        // ── POST /doc/ask  (full RAG pipeline) ───────────────────────
        server.createContext("/doc/ask", ex -> {
            if ("OPTIONS".equals(ex.getRequestMethod())) { sendJson(ex, 204, ""); return; }
            String body     = readBody(ex.getRequestBody());
            String question = extractStr(body, "question");
            int k           = extractInt(body, "k", 3);
            if (question.isEmpty()) { sendJson(ex, 400, "{\"error\":\"need question\"}"); return; }

            float[] qEmb = ollama.embed(question);
            if (qEmb == null) { sendJson(ex, 500, "{\"error\":\"Ollama unavailable\"}"); return; }

            List<float[]> hits = docDB.search(qEmb, k);
            if (hits.isEmpty()) {
                sendJson(ex, 200, "{\"answer\":\"No relevant documents found. " +
                        "Please insert some documents first.\",\"contexts\":[]}");
                return;
            }

            // Retrieve matching chunks
            List<DocItem> allDocs = docDB.all();
            List<DocItem> ctxDocs = new ArrayList<>();
            for (float[] h : hits) {
                int id = (int) h[1];
                for (DocItem dd : allDocs) { if (dd.id == id) { ctxDocs.add(dd); break; } }
            }

            // Build RAG prompt
            StringBuilder ctx = new StringBuilder();
            for (DocItem dd : ctxDocs)
                ctx.append("Title: ").append(dd.title).append("\nContent: ").append(dd.text).append("\n\n");

            String prompt = "You are a helpful assistant. Answer the question based ONLY on the provided context.\n\n"
                    + "Context:\n" + ctx + "\nQuestion: " + question + "\n\nAnswer:";
            String answer = ollama.generate(prompt);

            StringBuilder sb = new StringBuilder("{\"answer\":").append(jS(answer)).append(",\"contexts\":[");
            for (int i = 0; i < ctxDocs.size(); i++) {
                if (i > 0) sb.append(',');
                DocItem dd = ctxDocs.get(i);
                sb.append("{\"id\":").append(dd.id)
                  .append(",\"title\":").append(jS(dd.title))
                  .append(",\"distance\":").append(String.format("%.4f", hits.get(i)[0])).append('}');
            }
            sb.append("]}");
            sendJson(ex, 200, sb.toString());
        });

        server.start();
        System.out.println("Server running → open http://localhost:8080 in your browser");
        System.out.println("Press Ctrl+C to stop.");
    }
}
