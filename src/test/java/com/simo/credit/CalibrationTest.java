package com.simo.credit;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import org.junit.jupiter.api.Test;

class CalibrationTest {

    private static final List<Applicant> ALL = SyntheticApplicants.generate(6_000, 21);
    private static final List<Applicant> TRAIN = ALL.subList(0, 4_000);
    private static final List<Applicant> TEST = ALL.subList(4_000, 6_000);
    private static final CreditScorer SCORER = CreditScorer.train(TRAIN, 4);

    @Test
    void binsCoverTheScaleAndEveryApplicant() {
        List<CreditScorer.CalibrationBin> bins = SCORER.calibration(TEST, 5);
        assertEquals(5, bins.size());
        int total = 0;
        for (int b = 0; b < bins.size(); b++) {
            CreditScorer.CalibrationBin bin = bins.get(b);
            assertEquals(b / 5.0, bin.from(), 1e-12);
            assertEquals((b + 1) / 5.0, bin.to(), 1e-12);
            total += bin.applicants();
            if (bin.applicants() == 0) {
                assertTrue(Double.isNaN(bin.meanRepayChance()) && Double.isNaN(bin.repaidRate()) && Double.isNaN(bin.gap()));
                continue;
            }
            assertTrue(bin.meanRepayChance() >= bin.from() && bin.meanRepayChance() <= bin.to(), bin.toString());
            assertEquals(bin.meanRepayChance() - bin.repaidRate(), bin.gap(), 1e-12);
        }
        assertEquals(TEST.size(), total);
    }

    @Test
    void matchesCountingByHand() {
        List<CreditScorer.CalibrationBin> bins = SCORER.calibration(TEST, 4);
        for (CreditScorer.CalibrationBin bin : bins) {
            int n = 0, repaid = 0;
            double chance = 0;
            for (Applicant a : TEST) {
                double p = SCORER.assess(a).repayChance();
                boolean inBin = p >= bin.from() && (p < bin.to() || bin.to() == 1.0);
                if (!inBin) continue;
                n++;
                chance += p;
                if (a.repaid()) repaid++;
            }
            assertEquals(n, bin.applicants());
            if (n > 0) {
                assertEquals(chance / n, bin.meanRepayChance(), 1e-12);
                assertEquals((double) repaid / n, bin.repaidRate(), 1e-12);
            }
        }
    }

    @Test
    void perfectlyCalibratedOnItsOwnTrainingData() {
        // Each leaf predicts exactly the repayment rate of the training applicants in it, so on the
        // training data every range's average prediction equals its real repayment rate.
        for (CreditScorer.CalibrationBin bin : SCORER.calibration(TRAIN, 10))
            if (bin.applicants() > 0) assertEquals(bin.repaidRate(), bin.meanRepayChance(), 1e-9, bin.toString());
    }

    @Test
    void chancesOfZeroAndOneLandInTheEndRanges() {
        // Repayment depends only on missed payments, so the tree's leaves predict exactly 0 and 1.
        List<Applicant> data = new java.util.ArrayList<>();
        for (int i = 0; i < 40; i++) {
            int missed = i % 2 == 0 ? 0 : 3;
            data.add(new Applicant(30_000 + 100 * i, 0.3, 5, missed, 5_000, missed == 0));
        }
        List<CreditScorer.CalibrationBin> bins = CreditScorer.train(data, 2).calibration(data, 4);
        assertEquals(20, bins.get(0).applicants());
        assertEquals(0.0, bins.get(0).repaidRate(), 0);
        assertEquals(20, bins.get(3).applicants());
        assertEquals(1.0, bins.get(3).meanRepayChance(), 0);
        assertEquals(1.0, bins.get(3).repaidRate(), 0);
        assertEquals(0, bins.get(1).applicants() + bins.get(2).applicants());

        List<CreditScorer.CalibrationBin> one = SCORER.calibration(TEST, 1);
        assertEquals(1, one.size());
        assertEquals(TEST.size(), one.get(0).applicants());
    }

    @Test
    void refusesBadArguments() {
        assertThrows(IllegalArgumentException.class, () -> SCORER.calibration(List.of(), 5));
        assertThrows(IllegalArgumentException.class, () -> SCORER.calibration(null, 5));
        assertThrows(IllegalArgumentException.class, () -> SCORER.calibration(TEST, 0));
        assertThrows(IllegalArgumentException.class, () -> SCORER.calibration(TEST, 101));
    }
}
