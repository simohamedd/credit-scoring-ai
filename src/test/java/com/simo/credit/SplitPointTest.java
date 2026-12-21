package com.simo.credit;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.BufferedReader;
import java.io.StringReader;
import java.io.StringWriter;
import org.junit.jupiter.api.Test;

class SplitPointTest {

    private static final boolean[] Y = {false, false, true, true};
    private static final String[] NAMES = {"value"};

    @Test
    void cutOffIsHalfwayWhenThereIsRoom() {
        assertEquals(1.5, DecisionTree.splitPoint(1, 2));
        assertEquals(-0.5, DecisionTree.splitPoint(-1, 0));
    }

    @Test
    void cutOffNeverReachesTheHigherValue() {
        double lo = Math.nextUp(1.0), hi = Math.nextUp(lo);
        // (lo + hi) / 2 rounds up to hi here, which is the case that used to break the split.
        assertEquals(hi, (lo + hi) / 2);
        double t = DecisionTree.splitPoint(lo, hi);
        assertTrue(lo <= t && t < hi, "cut-off " + t);
    }

    @Test
    void neighbouringValuesAreSplitIntoTwoRealLeaves() {
        double lo = Math.nextUp(1.0), hi = Math.nextUp(lo);
        DecisionTree tree = new DecisionTree(3, 1).fit(new double[][] {{lo}, {lo}, {hi}, {hi}}, Y, NAMES);
        assertEquals(1, tree.depth());
        assertEquals(2, tree.leaves());
        assertEquals(0.0, tree.predictProbability(new double[] {lo}));
        assertEquals(1.0, tree.predictProbability(new double[] {hi}));
        assertEquals(1.0, tree.predictProbability(new double[] {2}));
        assertTrue(!tree.describe().contains("NaN"), tree.describe());
    }

    @Test
    void hugeValuesKeepAFiniteCutOffThatSurvivesSaving() throws Exception {
        DecisionTree tree = new DecisionTree(3, 1).fit(new double[][] {{1e308}, {1e308}, {1.5e308}, {1.5e308}}, Y, NAMES);
        double[] cuts = tree.thresholds(0);
        assertEquals(1, cuts.length);
        assertEquals(1.25e308, cuts[0], 1e294);
        assertDoesNotThrow(() -> tree.describe());

        StringWriter out = new StringWriter();
        tree.write(out);
        DecisionTree back = DecisionTree.read(new BufferedReader(new StringReader(out.toString())));
        assertEquals(1.0, back.predictProbability(new double[] {1.5e308}));
        assertEquals(0.0, back.predictProbability(new double[] {1e308}));
    }
}
