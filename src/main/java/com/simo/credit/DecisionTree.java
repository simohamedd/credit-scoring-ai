package com.simo.credit;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.Writer;
import java.math.BigDecimal;
import java.math.RoundingMode;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * A CART decision tree classifier using Gini impurity, built from scratch.
 * Unlike a black-box model, every prediction comes with the exact rules that led to it.
 */
public class DecisionTree {

    private final int maxDepth;
    private final int minSamplesLeaf;
    private String[] featureNames;
    private Node root;
    /** Impurity removed by the splits on each feature, weighted by the number of rows reaching each split. */
    private double[] impurityDecrease;

    /** A node is either a split ("feature <= threshold") or a leaf holding the share of positive examples. */
    private static final class Node {
        int feature = -1;
        double threshold;
        Node left, right;
        double positiveRate;
        int samples;

        boolean isLeaf() { return feature < 0; }
    }

    public record Decision(boolean positive, double confidence, List<String> reasons) { }

    public DecisionTree(int maxDepth, int minSamplesLeaf) {
        if (maxDepth < 1 || minSamplesLeaf < 1) throw new IllegalArgumentException("Depth and leaf size must be at least 1");
        this.maxDepth = maxDepth;
        this.minSamplesLeaf = minSamplesLeaf;
    }

    public DecisionTree fit(double[][] x, boolean[] y, String[] featureNames) {
        validate(x, y, featureNames);
        this.featureNames = featureNames;
        this.impurityDecrease = new double[featureNames.length];
        int[] all = new int[x.length];
        for (int i = 0; i < all.length; i++) all[i] = i;
        root = build(x, y, all, 0);
        return this;
    }

    private static void validate(double[][] x, boolean[] y, String[] featureNames) {
        if (x == null || y == null || featureNames == null) throw new IllegalArgumentException("Data, labels and feature names are required");
        if (x.length == 0) throw new IllegalArgumentException("Cannot train on an empty dataset");
        if (x.length != y.length)
            throw new IllegalArgumentException("Got " + x.length + " rows but " + y.length + " labels");
        int width = featureNames.length;
        if (width == 0) throw new IllegalArgumentException("At least one feature is required");
        for (int i = 0; i < x.length; i++) {
            if (x[i] == null || x[i].length != width)
                throw new IllegalArgumentException("Row " + i + " has " + (x[i] == null ? 0 : x[i].length)
                        + " values but there are " + width + " feature names");
            for (int f = 0; f < width; f++)
                if (!Double.isFinite(x[i][f]))
                    throw new IllegalArgumentException("Row " + i + " has a missing or infinite " + featureNames[f]);
        }
    }

    private Node build(double[][] x, boolean[] y, int[] rows, int depth) {
        Node node = new Node();
        node.samples = rows.length;
        int pos = 0;
        for (int i : rows) if (y[i]) pos++;
        node.positiveRate = (double) pos / rows.length;
        if (depth >= maxDepth || pos == 0 || pos == rows.length || rows.length < 2 * minSamplesLeaf) return node;

        double parentGini = gini(pos, rows.length);
        double bestScore = parentGini;
        int bestFeature = -1;
        double bestThreshold = 0;
        for (int f = 0; f < x[0].length; f++) {
            final int feat = f;
            Integer[] sorted = Arrays.stream(rows).boxed().toArray(Integer[]::new);
            Arrays.sort(sorted, (a, b) -> Double.compare(x[a][feat], x[b][feat]));
            int leftPos = 0;
            for (int k = 0; k < sorted.length - 1; k++) {
                if (y[sorted[k]]) leftPos++;
                int leftN = k + 1, rightN = sorted.length - leftN;
                double here = x[sorted[k]][f], next = x[sorted[k + 1]][f];
                if (here == next || leftN < minSamplesLeaf || rightN < minSamplesLeaf) continue;
                double score = (leftN * gini(leftPos, leftN) + rightN * gini(pos - leftPos, rightN)) / sorted.length;
                if (score < bestScore - 1e-12) {
                    bestScore = score;
                    bestFeature = f;
                    bestThreshold = splitPoint(here, next);
                }
            }
        }
        if (bestFeature < 0) return node;

        final int bf = bestFeature;
        final double bt = bestThreshold;
        node.feature = bf;
        node.threshold = bt;
        impurityDecrease[bf] += rows.length * (parentGini - bestScore);
        node.left = build(x, y, Arrays.stream(rows).filter(i -> x[i][bf] <= bt).toArray(), depth + 1);
        node.right = build(x, y, Arrays.stream(rows).filter(i -> x[i][bf] > bt).toArray(), depth + 1);
        return node;
    }

    /**
     * A row to predict must have one finite value per training feature. A missing (NaN) value would
     * otherwise fail every "<=" test and be sent down the right branch without any warning.
     */
    private void checkRow(double[] row) {
        if (row == null || row.length != featureNames.length)
            throw new IllegalArgumentException("Expected " + featureNames.length + " values, one per feature "
                    + Arrays.toString(featureNames) + ", got " + (row == null ? "none" : String.valueOf(row.length)));
        for (int f = 0; f < row.length; f++)
            if (!Double.isFinite(row[f]))
                throw new IllegalArgumentException("Missing or infinite " + featureNames[f] + ": " + row[f]);
    }

    /**
     * A cut-off that sends {@code here} left and {@code next} right: halfway between them when there
     * is room. Halving each value first keeps the sum from overflowing to Infinity for huge values.
     * Neighbouring doubles have nothing in between, and their midpoint can round up to {@code next},
     * which would send every row left and leave an empty leaf; {@code here} itself is used then.
     */
    static double splitPoint(double here, double next) {
        double mid = here / 2 + next / 2;
        return mid >= here && mid < next ? mid : here;
    }

    static double gini(int pos, int n) {
        if (n == 0) return 0;
        double p = (double) pos / n;
        return 2 * p * (1 - p);
    }

    public double predictProbability(double[] row) {
        Node n = root();
        checkRow(row);
        while (!n.isLeaf()) n = row[n.feature] <= n.threshold ? n.left : n.right;
        return n.positiveRate;
    }

    /**
     * The prediction plus the human-readable rules followed to reach it. When the path splits on the same
     * feature more than once, those splits are merged into one rule with the tightest bounds, so each feature
     * appears once, in the order the tree first looked at it.
     */
    public Decision explain(double[] row) {
        Node n = root();
        checkRow(row);
        Map<Integer, double[]> bounds = new LinkedHashMap<>();
        while (!n.isLeaf()) {
            boolean left = row[n.feature] <= n.threshold;
            double[] b = bounds.computeIfAbsent(n.feature,
                    f -> new double[] {Double.NEGATIVE_INFINITY, Double.POSITIVE_INFINITY});
            if (left) b[1] = Math.min(b[1], n.threshold);
            else b[0] = Math.max(b[0], n.threshold);
            n = left ? n.left : n.right;
        }
        List<String> reasons = new ArrayList<>();
        bounds.forEach((f, b) -> reasons.add(rule(featureNames[f], b[0], b[1], row[f])));
        boolean positive = n.positiveRate >= 0.5;
        return new Decision(positive, positive ? n.positiveRate : 1 - n.positiveRate, reasons);
    }

    /**
     * One merged rule. Cut-offs are shown exactly where that takes at most four decimals, and the applicant's
     * value keeps its usual format unless more decimals are needed to land on the right side of the printed
     * cut-offs, so a rule never reads "above 0.27 (applicant: 0.27)" for a cut-off of 0.265.
     */
    static String rule(String feature, double above, double atMost, double value) {
        BigDecimal low = Double.isInfinite(above) ? null : printedCutOff(above, value, true);
        BigDecimal high = Double.isInfinite(atMost) ? null : printedCutOff(atMost, value, false);
        String range;
        if (low == null) range = "at most " + fmt(high);
        else if (high == null) range = "above " + fmt(low);
        else range = "above " + fmt(low) + " and at most " + fmt(high);
        BigDecimal shown = round(value, decimals(value));
        for (int d = decimals(value) + 1; d <= MAX_DECIMALS && !fits(shown, low, high); d++) shown = round(value, d);
        return String.format("%s is %s (applicant: %s)", feature, range, fmt(shown));
    }

    /**
     * The cut-off rounded to the fewest decimals (from its usual format) that is exact to four decimals and still
     * leaves room to print {@code value} on the side it is really on.
     */
    private static BigDecimal printedCutOff(double t, double value, boolean valueAbove) {
        for (int d = cutOffDecimals(t); ; d++) {
            BigDecimal c = round(t, d);
            if (d >= MAX_DECIMALS) return c;
            BigDecimal v = round(value, MAX_DECIMALS);
            if (valueAbove ? v.compareTo(c) > 0 : v.compareTo(c) <= 0) return c;
        }
    }

    private static boolean fits(BigDecimal v, BigDecimal above, BigDecimal atMost) {
        return (above == null || v.compareTo(above) > 0) && (atMost == null || v.compareTo(atMost) <= 0);
    }

    /** A cut-off as {@link #describe} prints it: the usual format, plus decimals up to four until it is exact. */
    static String cutOff(double t) {
        return fmt(round(t, cutOffDecimals(t)));
    }

    private static int cutOffDecimals(double t) {
        int d = decimals(t);
        while (d < 4 && round(t, d).subtract(BigDecimal.valueOf(t)).abs().doubleValue() > 1e-9 * Math.max(1, Math.abs(t))) d++;
        return d;
    }

    private static final int MAX_DECIMALS = 8;

    /** The decimals {@link #fmt(double)} uses: none from 1,000 or for whole numbers, two otherwise. */
    private static int decimals(double v) {
        return Math.abs(v) >= 1000 || v == Math.rint(v) ? 0 : 2;
    }

    private static BigDecimal round(double v, int decimals) {
        return BigDecimal.valueOf(v).setScale(decimals, RoundingMode.HALF_UP);
    }

    private static String fmt(BigDecimal v) {
        return String.format(v.abs().compareTo(BigDecimal.valueOf(1000)) >= 0 ? "%,." + v.scale() + "f" : "%." + v.scale() + "f", v);
    }

    /** The distinct cut-offs the tree uses for one feature, smallest first; empty if it never splits on it. */
    public double[] thresholds(int feature) {
        if (feature < 0 || feature >= featureNames().length)
            throw new IllegalArgumentException("No feature " + feature + " in " + Arrays.toString(featureNames));
        List<Double> found = new ArrayList<>();
        collectThresholds(root, feature, found);
        return found.stream().mapToDouble(Double::doubleValue).distinct().sorted().toArray();
    }

    private static void collectThresholds(Node n, int feature, List<Double> out) {
        if (n.isLeaf()) return;
        if (n.feature == feature) out.add(n.threshold);
        collectThresholds(n.left, feature, out);
        collectThresholds(n.right, feature, out);
    }

    /**
     * Gini importance: each feature's share of the total impurity reduction across all splits,
     * most important first. Shares sum to 1, or are all zero if the tree never split.
     */
    public Map<String, Double> featureImportances() {
        root();
        double total = Arrays.stream(impurityDecrease).sum();
        Integer[] order = new Integer[featureNames.length];
        for (int i = 0; i < order.length; i++) order[i] = i;
        Arrays.sort(order, Comparator.comparingDouble((Integer i) -> -impurityDecrease[i]));
        Map<String, Double> out = new LinkedHashMap<>();
        for (int i : order) out.put(featureNames[i], total > 0 ? impurityDecrease[i] / total : 0.0);
        return out;
    }

    /**
     * A copy of this tree after minimal cost-complexity pruning, the pruning step of CART. Each split is
     * charged {@code alpha} per extra leaf it creates, against the Gini impurity it removes on the training
     * data (each node's impurity weighted by its share of the training rows). The weakest split, the one
     * removing the least impurity per extra leaf, is turned back into a leaf, again and again, while that
     * cost is at most {@code alpha}. 0 only removes splits that remove no impurity at all; the values from
     * {@link #pruningAlphas()} are where the tree gets smaller. Feature importances are worked out again from
     * the splits that are left. This tree is not changed.
     */
    public DecisionTree pruned(double alpha) {
        if (!(alpha >= 0) || Double.isInfinite(alpha))
            throw new IllegalArgumentException("Pruning strength must be a finite number of at least 0, got " + alpha);
        DecisionTree copy = new DecisionTree(maxDepth, minSamplesLeaf);
        copy.featureNames = featureNames().clone();
        copy.root = copy(root);
        for (Node weakest = weakestLink(copy.root); weakest != null && linkCost(weakest, copy.root.samples) <= alpha + 1e-15;
                weakest = weakestLink(copy.root)) {
            collapse(weakest);
        }
        copy.impurityDecrease = new double[featureNames.length];
        copy.addImpurityDecrease(copy.root);
        return copy;
    }

    /**
     * The pruning strengths at which {@link #pruned} removes another split, smallest first, ending with the one
     * that leaves only the root. Pruning with a value between two of them gives the same tree as the lower one,
     * so these are the only strengths worth trying, for instance with cross-validation. Empty for a single leaf.
     */
    public double[] pruningAlphas() {
        Node n = copy(root());
        List<Double> alphas = new ArrayList<>();
        double last = 0;
        for (Node weakest = weakestLink(n); weakest != null; weakest = weakestLink(n)) {
            double cost = Math.max(last, linkCost(weakest, n.samples));
            if (alphas.isEmpty() || cost > last + 1e-15) alphas.add(cost);
            last = cost;
            collapse(weakest);
        }
        return alphas.stream().mapToDouble(Double::doubleValue).toArray();
    }

    private static Node copy(Node n) {
        Node c = new Node();
        c.feature = n.feature;
        c.threshold = n.threshold;
        c.positiveRate = n.positiveRate;
        c.samples = n.samples;
        if (!n.isLeaf()) {
            c.left = copy(n.left);
            c.right = copy(n.right);
        }
        return c;
    }

    private static void collapse(Node n) {
        n.feature = -1;
        n.threshold = 0;
        n.left = n.right = null;
    }

    /** The split whose subtree removes the least impurity per extra leaf, the shallowest first on a tie; null for a leaf. */
    private static Node weakestLink(Node root) {
        if (root.isLeaf()) return null;
        Node best = null;
        double bestCost = Double.POSITIVE_INFINITY;
        List<Node> level = List.of(root);
        while (!level.isEmpty()) {
            List<Node> next = new ArrayList<>();
            for (Node n : level) {
                if (n.isLeaf()) continue;
                double cost = linkCost(n, root.samples);
                if (cost < bestCost - 1e-15) {
                    bestCost = cost;
                    best = n;
                }
                next.add(n.left);
                next.add(n.right);
            }
            level = next;
        }
        return best;
    }

    /** (impurity as a leaf - impurity of its leaves) / (leaves - 1), with impurities weighted by share of all rows. */
    private static double linkCost(Node n, int total) {
        return (weightedGini(n, total) - leafImpurity(n, total)) / (leaves(n) - 1);
    }

    private static double leafImpurity(Node n, int total) {
        return n.isLeaf() ? weightedGini(n, total) : leafImpurity(n.left, total) + leafImpurity(n.right, total);
    }

    private static double weightedGini(Node n, int total) {
        return (double) n.samples / total * 2 * n.positiveRate * (1 - n.positiveRate);
    }

    /** The same impurity decrease {@link #build} records for each split, rebuilt from the stored nodes. */
    private void addImpurityDecrease(Node n) {
        if (n.isLeaf()) return;
        impurityDecrease[n.feature] += n.samples * gini(n) - n.left.samples * gini(n.left) - n.right.samples * gini(n.right);
        addImpurityDecrease(n.left);
        addImpurityDecrease(n.right);
    }

    private static double gini(Node n) {
        return 2 * n.positiveRate * (1 - n.positiveRate);
    }

    /**
     * Writes the fitted tree as plain text: settings, feature names, importances, then the nodes in
     * pre-order. Numbers are written in full so {@link #read} rebuilds exactly the same tree.
     */
    public void write(Writer out) throws IOException {
        root();
        out.write(FORMAT + "\n");
        out.write("settings " + maxDepth + " " + minSamplesLeaf + "\n");
        out.write("features\t" + String.join("\t", featureNames) + "\n");
        StringBuilder imp = new StringBuilder("importance");
        for (double d : impurityDecrease) imp.append(' ').append(d);
        out.write(imp.append('\n').toString());
        write(root, out);
    }

    private static void write(Node n, Writer out) throws IOException {
        if (n.isLeaf()) {
            out.write("leaf " + n.samples + " " + n.positiveRate + "\n");
            return;
        }
        out.write("split " + n.feature + " " + n.threshold + " " + n.samples + " " + n.positiveRate + "\n");
        write(n.left, out);
        write(n.right, out);
    }

    /** Reads a tree written by {@link #write}. A corrupt or truncated model is refused with the line at fault. */
    public static DecisionTree read(BufferedReader in) throws IOException {
        return read(new LineReader(in));
    }

    static DecisionTree read(LineReader lines) throws IOException {
        if (!FORMAT.equals(lines.next())) throw lines.error("not a decision tree file (expected \"" + FORMAT + "\")");
        String[] settings = lines.fields("settings", 2);
        DecisionTree tree;
        try {
            tree = new DecisionTree(lines.integer(settings[1]), lines.integer(settings[2]));
        } catch (IllegalArgumentException e) {
            throw lines.error(e.getMessage());
        }
        String features = lines.next();
        if (features == null || !features.startsWith("features\t")) throw lines.error("expected the feature names");
        tree.featureNames = features.substring("features\t".length()).split("\t", -1);
        String[] imp = lines.fields("importance", tree.featureNames.length);
        tree.impurityDecrease = new double[tree.featureNames.length];
        for (int f = 0; f < imp.length - 1; f++) tree.impurityDecrease[f] = lines.number(imp[f + 1], 0, Double.MAX_VALUE);
        tree.root = tree.readNode(lines, 0);
        if (lines.next() != null) throw lines.error("unexpected content after the last node");
        return tree;
    }

    private Node readNode(LineReader lines, int depth) throws IOException {
        String line = lines.next();
        if (line == null) throw lines.error("file ends before the tree is complete");
        Node n = new Node();
        String[] p = line.split(" ");
        if (p[0].equals("leaf") && p.length == 3) {
            n.samples = lines.integer(p[1]);
            n.positiveRate = lines.number(p[2], 0, 1);
            return n;
        }
        if (!p[0].equals("split") || p.length != 5) throw lines.error("expected a leaf or split node");
        if (depth >= maxDepth) throw lines.error("tree is deeper than its maximum depth of " + maxDepth);
        n.feature = lines.integer(p[1]);
        if (n.feature >= featureNames.length) throw lines.error("feature " + n.feature + " does not exist");
        n.threshold = lines.number(p[2], -Double.MAX_VALUE, Double.MAX_VALUE);
        n.samples = lines.integer(p[3]);
        n.positiveRate = lines.number(p[4], 0, 1);
        n.left = readNode(lines, depth + 1);
        n.right = readNode(lines, depth + 1);
        return n;
    }

    private static final String FORMAT = "decision-tree v1";

    /** Reads lines while counting them, so errors can say where the file went wrong. */
    static final class LineReader {
        private final BufferedReader in;
        private int line;

        LineReader(BufferedReader in) {
            this.in = in;
        }

        String next() throws IOException {
            String s = in.readLine();
            if (s != null) line++;
            return s;
        }

        /** Reads a line of the form "{@code key v1 v2 ...}" with exactly {@code count} values. */
        String[] fields(String key, int count) throws IOException {
            String s = next();
            String[] p = s == null ? new String[0] : s.split(" ");
            if (p.length != count + 1 || !p[0].equals(key)) throw error("expected \"" + key + "\" with " + count + " values");
            return p;
        }

        int integer(String s) throws IOException {
            try {
                int v = Integer.parseInt(s);
                if (v >= 0) return v;
            } catch (NumberFormatException ignored) {
                // reported below
            }
            throw error("\"" + s + "\" is not a valid count");
        }

        double number(String s, double min, double max) throws IOException {
            try {
                double v = Double.parseDouble(s);
                if (v >= min && v <= max) return v;
            } catch (NumberFormatException ignored) {
                // reported below
            }
            throw error("\"" + s + "\" is not a number between " + min + " and " + max);
        }

        IOException error(String message) {
            return new IOException("Invalid model at line " + Math.max(line, 1) + ": " + message);
        }
    }

    /** The feature names the tree was trained with, in column order. */
    public String[] featureNames() {
        root();
        return featureNames.clone();
    }

    public int depth() {
        return depth(root());
    }

    public int leaves() {
        return leaves(root());
    }

    /** Prints the tree as indented rules. */
    public String describe() {
        return describe(Integer.MAX_VALUE);
    }

    /** Prints the top levels of the tree; deeper branches are summarised. */
    public String describe(int maxLevels) {
        StringBuilder sb = new StringBuilder();
        describe(root(), "", sb, maxLevels);
        return sb.toString();
    }

    private void describe(Node n, String indent, StringBuilder sb, int levelsLeft) {
        if (!n.isLeaf() && levelsLeft == 0) {
            sb.append(indent).append(String.format("-> repay chance %.0f%% (%d applicants, %d more rules below)%n",
                    100 * n.positiveRate, n.samples, leaves(n) - 1));
            return;
        }
        if (n.isLeaf()) {
            sb.append(indent).append(String.format("-> repay chance %.0f%% (%d applicants)%n", 100 * n.positiveRate, n.samples));
            return;
        }
        sb.append(indent).append("if ").append(featureNames[n.feature]).append(" <= ").append(cutOff(n.threshold)).append(":\n");
        describe(n.left, indent + "    ", sb, levelsLeft - 1);
        sb.append(indent).append("else:\n");
        describe(n.right, indent + "    ", sb, levelsLeft - 1);
    }

    private Node root() {
        if (root == null) throw new IllegalStateException("Call fit() first");
        return root;
    }

    private static int depth(Node n) { return n.isLeaf() ? 0 : 1 + Math.max(depth(n.left), depth(n.right)); }
    private static int leaves(Node n) { return n.isLeaf() ? 1 : leaves(n.left) + leaves(n.right); }

    static String fmt(double v) {
        if (Math.abs(v) >= 1000) return String.format("%,.0f", v);
        if (v == Math.rint(v)) return String.valueOf((long) v);
        return String.format("%.2f", v);
    }
}
