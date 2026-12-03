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
     * @param bestDepth        the chosen depth
     * @param criterion        what the depths were compared on
     * @param meanScoreByDepth the criterion averaged over the folds, for each depth tried
     */
    public record Result(int bestDepth, Criterion criterion, Map<Integer, Double> meanScoreByDepth) { }

    private CrossValidation() {
    }

    public static double meanAccuracy(List<Applicant> data, int folds, int depth) {
        return meanScore(data, folds, depth, Criterion.ACCURACY);
    }

    /** The criterion averaged over {@code folds} held-out folds, training a tree of the given depth on the rest each time. */
    public static double meanScore(List<Applicant> data, int folds, int depth, Criterion criterion) {
        Objects.requireNonNull(criterion, "criterion");
        if (data == null || data.isEmpty()) throw new IllegalArgumentException("Need applicants to cross-validate on");
        if (folds < 2 || folds > data.size())
            throw new IllegalArgumentException("Folds must be between 2 and the number of applicants (" + data.size() + "), got " + folds);
        if (depth < 1) throw new IllegalArgumentException("Tree depth must be at least 1, got " + depth);
        double total = 0;
        for (int f = 0; f < folds; f++) {
            List<Applicant> train = new ArrayList<>(), test = new ArrayList<>();
            for (int i = 0; i < data.size(); i++) (i % folds == f ? test : train).add(data.get(i));
            try {
                total += criterion.score(CreditScorer.train(train, depth), test);
            } catch (IllegalArgumentException e) {
                if (criterion != Criterion.ROC_AUC) throw e;
                throw new IllegalArgumentException("Fold " + (f + 1) + " of " + folds
                        + " cannot be scored by ROC AUC (" + e.getMessage() + "); try fewer folds", e);
            }
        }
        return total / folds;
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
        Map<Integer, Double> scores = new LinkedHashMap<>();
        int best = minDepth;
        for (int d = minDepth; d <= maxDepth; d++) {
            double score = meanScore(data, folds, d, criterion);
            scores.put(d, score);
            if (criterion.beats(score, scores.get(best))) best = d;
        }
        return new Result(best, criterion, scores);
    }
}
