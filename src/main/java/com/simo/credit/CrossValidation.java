package com.simo.credit;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * k-fold cross-validation: splits the data into k parts, trains on k-1 and tests on the last, k times.
 * Used to choose the tree depth from the data instead of guessing it.
 */
public final class CrossValidation {

    /** What a depth is judged on in each held-out fold. */
    public enum Criterion {
        /** Share of correct repay / default calls at a 50% repay chance. Higher is better. */
        ACCURACY(true),
        /** How well the repay chances rank repaid above defaulted loans, whatever the cut-off. Higher is better. */
        ROC_AUC(true),
        /** Mean squared gap between repay chance and outcome. Lower is better. */
        BRIER_SCORE(false);

        private final boolean higherIsBetter;

        Criterion(boolean higherIsBetter) {
            this.higherIsBetter = higherIsBetter;
        }

        public boolean higherIsBetter() {
            return higherIsBetter;
        }

        double score(CreditScorer scorer, List<Applicant> test) {
            return switch (this) {
                case ACCURACY -> scorer.accuracy(test);
                case ROC_AUC -> scorer.rocAuc(test);
                case BRIER_SCORE -> scorer.brierScore(test);
            };
        }

        boolean beats(double candidate, double best) {
            return higherIsBetter ? candidate > best + 1e-9 : candidate < best - 1e-9;
        }
    }

    /**
     * @param bestDepth            the depth with the best mean score
     * @param criterion            what the depths were compared on
     * @param meanScoreByDepth     the criterion averaged over the folds, for each depth tried
     * @param standardErrorByDepth how much that mean could move with a different split into folds: the standard
     *                             deviation of the fold scores divided by the square root of the number of folds
     */
    public record Result(int bestDepth, Criterion criterion, Map<Integer, Double> meanScoreByDepth,
                         Map<Integer, Double> standardErrorByDepth) {

        /**
         * The one-standard-error rule from CART: the shallowest depth whose mean score is within one standard
         * error of the best depth's. Deeper trees often win by less than the noise between folds, and a
         * shallower tree is easier to explain and less likely to overfit, so this is a safer pick than
         * {@link #bestDepth} when the difference is that small. Never deeper than {@link #bestDepth}.
         */
        public int simplestWithinOneStandardError() {
            double best = meanScoreByDepth.get(bestDepth);
            double margin = standardErrorByDepth.get(bestDepth);
            for (Map.Entry<Integer, Double> e : meanScoreByDepth.entrySet()) {
                double gap = criterion.higherIsBetter() ? best - e.getValue() : e.getValue() - best;
                if (gap <= margin + 1e-12) return e.getKey();
            }
            return bestDepth;
        }
    }

    private CrossValidation() {
    }

    public static double meanAccuracy(List<Applicant> data, int folds, int depth) {
        return meanScore(data, folds, depth, Criterion.ACCURACY);
    }

    /** The criterion averaged over {@code folds} held-out folds, training a tree of the given depth on the rest each time. */
    public static double meanScore(List<Applicant> data, int folds, int depth, Criterion criterion) {
        return mean(foldScores(data, folds, depth, criterion));
    }

    /**
     * The criterion on each held-out fold in turn, training a tree of the given depth on the other folds.
     * Folds are stratified: repaid and defaulted applicants are dealt out separately, so every fold gets
     * the same mix of outcomes as the whole set (give or take one) and fold sizes differ by at most one.
     */
    public static double[] foldScores(List<Applicant> data, int folds, int depth, Criterion criterion) {
        Objects.requireNonNull(criterion, "criterion");
        if (data == null || data.isEmpty()) throw new IllegalArgumentException("Need applicants to cross-validate on");
        if (folds < 2 || folds > data.size())
            throw new IllegalArgumentException("Folds must be between 2 and the number of applicants (" + data.size() + "), got " + folds);
        if (depth < 1) throw new IllegalArgumentException("Tree depth must be at least 1, got " + depth);
        int[] fold = stratifiedFolds(data, folds);
        double[] scores = new double[folds];
        for (int f = 0; f < folds; f++) {
            List<Applicant> train = new ArrayList<>(), test = new ArrayList<>();
            for (int i = 0; i < data.size(); i++) (fold[i] == f ? test : train).add(data.get(i));
            try {
                scores[f] = criterion.score(CreditScorer.train(train, depth), test);
            } catch (IllegalArgumentException e) {
                if (criterion != Criterion.ROC_AUC) throw e;
                throw new IllegalArgumentException("Fold " + (f + 1) + " of " + folds
                        + " cannot be scored by ROC AUC (" + e.getMessage() + "); try fewer folds", e);
            }
        }
        return scores;
    }

    /**
     * The fold of each applicant: the defaulted ones are dealt round the folds in order, then the repaid
     * ones carry on from where they stopped. Plain round-robin over the file can put every default in
     * a few folds (a file alternating repaid and defaulted, split two ways, gives each fold only one
     * outcome), which skews the fold scores and leaves ROC AUC unable to score a fold.
     */
    static int[] stratifiedFolds(List<Applicant> data, int folds) {
        int[] fold = new int[data.size()];
        int next = 0;
        for (boolean repaid : new boolean[] {false, true}) {
            for (int i = 0; i < fold.length; i++) {
                if (data.get(i).repaid() == repaid) fold[i] = next++ % folds;
            }
        }
        return fold;
    }

    private static double mean(double[] v) {
        double total = 0;
        for (double x : v) total += x;
        return total / v.length;
    }

    /** Sample standard deviation over the square root of the count. */
    static double standardError(double[] v) {
        double m = mean(v), squares = 0;
        for (double x : v) squares += (x - m) * (x - m);
        return Math.sqrt(squares / (v.length - 1)) / Math.sqrt(v.length);
    }

    /** Tries each depth and returns the one with the best average accuracy (the shallowest on a tie). */
    public static Result chooseDepth(List<Applicant> data, int folds, int minDepth, int maxDepth) {
        return chooseDepth(data, folds, minDepth, maxDepth, Criterion.ACCURACY);
    }

    /** Tries each depth and returns the one with the best average score on the criterion (the shallowest on a tie). */
    public static Result chooseDepth(List<Applicant> data, int folds, int minDepth, int maxDepth, Criterion criterion) {
        Objects.requireNonNull(criterion, "criterion");
        if (minDepth < 1 || maxDepth < minDepth)
            throw new IllegalArgumentException("Depth range must satisfy 1 <= min <= max, got " + minDepth + " to " + maxDepth);
        Map<Integer, Double> scores = new LinkedHashMap<>(), errors = new LinkedHashMap<>();
        int best = minDepth;
        for (int d = minDepth; d <= maxDepth; d++) {
            double[] byFold = foldScores(data, folds, d, criterion);
            double score = mean(byFold);
            scores.put(d, score);
            errors.put(d, standardError(byFold));
            if (criterion.beats(score, scores.get(best))) best = d;
        }
        return new Result(best, criterion, scores, errors);
    }
}
