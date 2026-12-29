package com.simo.credit;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.BufferedReader;
import java.io.StringReader;
import java.io.StringWriter;
import java.util.List;
import org.junit.jupiter.api.Test;

class PruningTest {

    private static final List<Applicant> DATA = SyntheticApplicants.generate(3_000, 5);
    private static final CreditScorer SCORER = CreditScorer.train(DATA, 6);

    @Test
    void zeroKeepsEveryUsefulSplit() {
        CreditScorer same = SCORER.pruned(0);
        assertEquals(SCORER.tree().leaves(), same.tree().leaves());
        for (Applicant a : DATA.subList(0, 300))
            assertEquals(SCORER.assess(a).repayChance(), same.assess(a).repayChance());
        SCORER.tree().featureImportances().forEach((name, share) ->
                assertEquals(share, same.tree().featureImportances().get(name), 1e-9, name));
    }

    @Test
    void eachAlphaOnThePathRemovesMoreSplitsDownToTheRoot() {
        double[] alphas = SCORER.tree().pruningAlphas();
        assertTrue(alphas.length > 1);
        int previous = SCORER.tree().leaves();
        double last = 0;
        for (double alpha : alphas) {
            assertTrue(alpha > last, "alphas should increase");
            int leaves = SCORER.tree().pruned(alpha).leaves();
            assertTrue(leaves < previous, "alpha " + alpha + " left " + leaves + " leaves");
            // anywhere between two steps gives the same tree as the lower one
            assertEquals(previous, SCORER.tree().pruned((last + alpha) / 2).leaves());
            previous = leaves;
            last = alpha;
        }
        assertEquals(1, previous);
    }

    @Test
    void prunedTreeOnlyKeepsPathsOfTheOriginal() {
        DecisionTree small = SCORER.tree().pruned(SCORER.tree().pruningAlphas()[5]);
        assertTrue(small.depth() <= SCORER.tree().depth());
        for (int f = 0; f < Applicant.FEATURES.length; f++) {
            List<Double> all = java.util.Arrays.stream(SCORER.tree().thresholds(f)).boxed().toList();
            for (double t : small.thresholds(f)) assertTrue(all.contains(t), "new cut-off " + t);
        }
        double total = small.featureImportances().values().stream().mapToDouble(Double::doubleValue).sum();
        assertEquals(1.0, total, 1e-9);
    }

    @Test
    void originalTreeIsLeftAlone() {
        int leaves = SCORER.tree().leaves();
        SCORER.pruned(1);
        assertEquals(leaves, SCORER.tree().leaves());
        assertEquals(1, SCORER.pruned(1).tree().leaves());
    }

    @Test
    void prunedTreeSurvivesSaving() throws Exception {
        DecisionTree small = SCORER.tree().pruned(0.001);
        StringWriter out = new StringWriter();
        small.write(out);
        DecisionTree back = DecisionTree.read(new BufferedReader(new StringReader(out.toString())));
        assertEquals(small.leaves(), back.leaves());
        for (Applicant a : DATA.subList(0, 200))
            assertEquals(small.predictProbability(a.features()), back.predictProbability(a.features()));
    }

    @Test
    void singleLeafHasNothingToPrune() {
        DecisionTree leaf = new DecisionTree(3, 1).fit(new double[][] {{1}, {2}}, new boolean[] {true, true}, new String[] {"v"});
        assertArrayEquals(new double[0], leaf.pruningAlphas());
        assertEquals(1, leaf.pruned(0.5).leaves());
    }

    @Test
    void refusesNegativeOrMissingStrength() {
        assertThrows(IllegalArgumentException.class, () -> SCORER.pruned(-0.01));
        assertThrows(IllegalArgumentException.class, () -> SCORER.pruned(Double.NaN));
        assertThrows(IllegalArgumentException.class, () -> SCORER.pruned(Double.POSITIVE_INFINITY));
        assertThrows(IllegalStateException.class, () -> new DecisionTree(2, 1).pruned(0));
    }
}
