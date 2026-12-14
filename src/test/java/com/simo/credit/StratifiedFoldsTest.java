package com.simo.credit;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;

class StratifiedFoldsTest {

    @Test
    void everyFoldGetsTheSameMixOfOutcomes() {
        List<Applicant> data = SyntheticApplicants.generate(1_003, 8);
        int folds = 5;
        int[] fold = CrossValidation.stratifiedFolds(data, folds);
        int[] size = new int[folds], defaulted = new int[folds];
        int totalDefaulted = 0;
        for (int i = 0; i < fold.length; i++) {
            size[fold[i]]++;
            if (!data.get(i).repaid()) {
                defaulted[fold[i]]++;
                totalDefaulted++;
            }
        }
        for (int f = 0; f < folds; f++) {
            assertTrue(Math.abs(size[f] - data.size() / (double) folds) < 1, "fold " + f + " has " + size[f]);
            assertTrue(Math.abs(defaulted[f] - totalDefaulted / (double) folds) < 1, "fold " + f + " has " + defaulted[f] + " defaults");
        }
    }

    @Test
    void alternatingOutcomesNoLongerLeaveAFoldWithOneKind() {
        // Round-robin over this file used to give one fold only repaid loans and the other only defaults.
        List<Applicant> data = new ArrayList<>();
        for (int i = 0; i < 40; i++) data.add(new Applicant(30_000, 0.2, 5, i % 2 == 0 ? 0 : 3, 5_000, i % 2 == 0));
        double[] byFold = CrossValidation.foldScores(data, 2, 2, CrossValidation.Criterion.ROC_AUC);
        assertEquals(2, byFold.length);
        for (double auc : byFold) assertEquals(1.0, auc, 1e-12);
    }

    @Test
    void fiveDefaultsAreSpreadOneToAFold() {
        // The defaults sit at rows 99, 199, ... 499, so round-robin put all five in the last fold.
        List<Applicant> data = new ArrayList<>();
        for (int i = 0; i < 500; i++) data.add(new Applicant(30_000, 0.2, 5, i % 100 == 99 ? 3 : 0, 5_000, i % 100 != 99));
        int[] fold = CrossValidation.stratifiedFolds(data, 5);
        boolean[] hasDefault = new boolean[5];
        for (int i = 0; i < fold.length; i++) if (!data.get(i).repaid()) hasDefault[fold[i]] = true;
        for (boolean b : hasDefault) assertTrue(b);
        double[] byFold = CrossValidation.foldScores(data, 5, 1, CrossValidation.Criterion.ROC_AUC);
        assertEquals(5, byFold.length);
        for (double auc : byFold) assertTrue(auc >= 0 && auc <= 1, "AUC " + auc);
    }
}
