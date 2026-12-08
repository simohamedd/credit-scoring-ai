package com.simo.credit;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import org.junit.jupiter.api.Test;

class SeparationTest {

    @Test
    void perfectAndUselessScores() {
        boolean[] y = {false, false, true, true};
        CreditScorer.Separation perfect = CreditScorer.separation(new double[] {0.1, 0.2, 0.8, 0.9}, y);
        assertEquals(1.0, perfect.ks(), 1e-12);
        assertEquals(0.2, perfect.splitAt(), 1e-12);
        assertEquals(0.0, CreditScorer.separation(new double[] {0.6, 0.6, 0.6, 0.6}, y).ks(), 1e-12);
    }

    @Test
    void handWorkedExample() {
        // Defaulted: 0.2, 0.4, 0.6; repaid: 0.4, 0.8, 0.9.
        // At or below 0.2: 1/3 vs 0; 0.4: 2/3 vs 1/3; 0.6: 3/3 vs 1/3 -> widest gap 2/3 at 0.6.
        double[] s = {0.2, 0.4, 0.6, 0.4, 0.8, 0.9};
        boolean[] y = {false, false, false, true, true, true};
        CreditScorer.Separation sep = CreditScorer.separation(s, y);
        assertEquals(2.0 / 3, sep.ks(), 1e-12);
        assertEquals(0.6, sep.splitAt(), 1e-12);
    }

    @Test
    void tiedScoresStayTogether() {
        // One repaid and one defaulted share 0.5: a cut can't separate them, so the best gap is 1/2, not 1.
        double[] s = {0.5, 0.5, 0.1, 0.9};
        boolean[] y = {true, false, false, true};
        assertEquals(0.5, CreditScorer.separation(s, y).ks(), 1e-12);
    }

    @Test
    void matchesTryingEveryCutOffOnRealPredictions() {
        List<Applicant> all = SyntheticApplicants.generate(3_000, 6);
        CreditScorer scorer = CreditScorer.train(all.subList(0, 2_000), 4);
        List<Applicant> test = all.subList(2_000, 3_000);
        long good = test.stream().filter(Applicant::repaid).count(), bad = test.size() - good;

        double best = 0;
        for (Applicant cut : test) {
            double t = scorer.assess(cut).repayChance();
            long goodBelow = test.stream().filter(a -> a.repaid() && scorer.assess(a).repayChance() <= t).count();
            long badBelow = test.stream().filter(a -> !a.repaid() && scorer.assess(a).repayChance() <= t).count();
            best = Math.max(best, Math.abs((double) badBelow / bad - (double) goodBelow / good));
        }
        CreditScorer.Separation sep = scorer.separation(test);
        assertEquals(best, sep.ks(), 1e-12);
        assertTrue(sep.ks() > 0.3, "the model should separate the groups clearly, got " + sep.ks());
    }

    @Test
    void needsBothOutcomes() {
        List<Applicant> all = SyntheticApplicants.generate(1_000, 6);
        CreditScorer scorer = CreditScorer.train(all, 3);
        List<Applicant> defaultedOnly = all.stream().filter(a -> !a.repaid()).toList();
        IllegalArgumentException e = assertThrows(IllegalArgumentException.class, () -> scorer.separation(defaultedOnly));
        assertTrue(e.getMessage().contains("0 repaid"), e.getMessage());
        assertThrows(IllegalArgumentException.class, () -> scorer.separation(List.of()));
    }
}
