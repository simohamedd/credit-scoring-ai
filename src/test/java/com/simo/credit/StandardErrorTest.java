package com.simo.credit;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

class StandardErrorTest {

    @Test
    void standardErrorByHand() {
        // Mean 4, squared deviations 4 + 0 + 4 = 8, sample variance 4, sd 2, over sqrt(3).
        assertEquals(2 / Math.sqrt(3), CrossValidation.standardError(new double[] {2, 4, 6}), 1e-12);
        assertEquals(0.0, CrossValidation.standardError(new double[] {0.8, 0.8}), 1e-12);
    }

    @Test
    void foldScoresAverageToTheMeanScore() {
        List<Applicant> data = SyntheticApplicants.generate(2_000, 8);
        double[] byFold = CrossValidation.foldScores(data, 4, 3, CrossValidation.Criterion.BRIER_SCORE);
        assertEquals(4, byFold.length);
        double total = 0;
        for (double s : byFold) total += s;
        assertEquals(total / 4, CrossValidation.meanScore(data, 4, 3, CrossValidation.Criterion.BRIER_SCORE), 1e-12);
        assertThrows(IllegalArgumentException.class,
                () -> CrossValidation.foldScores(data, 1, 3, CrossValidation.Criterion.BRIER_SCORE));
    }

    @Test
    void chooseDepthReportsAStandardErrorForEveryDepth() {
        List<Applicant> data = SyntheticApplicants.generate(3_000, 9);
        CrossValidation.Result r = CrossValidation.chooseDepth(data, 5, 1, 4, CrossValidation.Criterion.ROC_AUC);
        assertEquals(r.meanScoreByDepth().keySet(), r.standardErrorByDepth().keySet());
        for (int d = 1; d <= 4; d++) {
            double expected = CrossValidation.standardError(
                    CrossValidation.foldScores(data, 5, d, CrossValidation.Criterion.ROC_AUC));
            assertEquals(expected, r.standardErrorByDepth().get(d), 1e-12);
            assertTrue(expected > 0);
        }
        int simple = r.simplestWithinOneStandardError();
        assertTrue(simple <= r.bestDepth(), simple + " vs " + r.bestDepth());
    }

    @Test
    void oneStandardErrorRulePicksTheShallowestCloseEnoughDepth() {
        Map<Integer, Double> means = new LinkedHashMap<>(), errors = new LinkedHashMap<>();
        // Higher is better: best is depth 4 (0.90 +/- 0.02), so anything from 0.88 counts.
        means.put(1, 0.70); means.put(2, 0.87); means.put(3, 0.885); means.put(4, 0.90);
        for (int d = 1; d <= 4; d++) errors.put(d, 0.02);
        CrossValidation.Result auc = new CrossValidation.Result(4, CrossValidation.Criterion.ROC_AUC, means, errors);
        assertEquals(3, auc.simplestWithinOneStandardError());

        // Lower is better: best is depth 3 (0.10 +/- 0.01), so anything up to 0.11 counts, including exactly 0.11.
        Map<Integer, Double> brier = new LinkedHashMap<>();
        brier.put(1, 0.20); brier.put(2, 0.11); brier.put(3, 0.10);
        Map<Integer, Double> brierErrors = new LinkedHashMap<>();
        for (int d = 1; d <= 3; d++) brierErrors.put(d, 0.01);
        assertEquals(2, new CrossValidation.Result(3, CrossValidation.Criterion.BRIER_SCORE, brier, brierErrors)
                .simplestWithinOneStandardError());

        // With no spread between folds, only the best depth itself qualifies.
        for (int d = 1; d <= 4; d++) errors.put(d, 0.0);
        assertEquals(4, auc.simplestWithinOneStandardError());
    }
}
