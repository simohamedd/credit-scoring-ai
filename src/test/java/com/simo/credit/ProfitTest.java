package com.simo.credit;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Collections;
import java.util.List;
import org.junit.jupiter.api.Test;

class ProfitTest {

    private static final List<Applicant> ALL = SyntheticApplicants.generate(4_000, 21);
    private static final CreditScorer SCORER = CreditScorer.train(ALL.subList(0, 3_000), 4);
    private static final List<Applicant> TEST = ALL.subList(3_000, 4_000);

    /** Profit from approving everyone at or above the cut-off, computed the slow way. */
    private static double profitAt(double cutOff, double margin, double lgd) {
        double total = 0;
        for (Applicant a : TEST)
            if (SCORER.assess(a).repayChance() >= cutOff)
                total += a.repaid() ? margin * a.loanAmount() : -lgd * a.loanAmount();
        return total;
    }

    @Test
    void beatsEveryOtherCutOff() {
        CreditScorer.ProfitCutOff best = SCORER.profitableCutOff(TEST, 0.2, 0.6);
        assertEquals(profitAt(best.approveAt(), 0.2, 0.6), best.profit(), 1e-6);
        for (Applicant a : TEST) {
            double t = SCORER.assess(a).repayChance();
            assertTrue(profitAt(t, 0.2, 0.6) <= best.profit() + 1e-6, "cut-off " + t + " makes more");
        }
        long approved = TEST.stream().filter(a -> SCORER.assess(a).repayChance() >= best.approveAt()).count();
        assertEquals(approved, best.approved());
        assertEquals(approved / (double) TEST.size(), best.approvedShare(), 1e-12);
        assertEquals(0.75, best.breakEven(), 1e-12);
        assertTrue(best.profit() > 0);
    }

    @Test
    void harsherLossesNeverLowerTheCutOff() {
        double gentle = SCORER.profitableCutOff(TEST, 0.2, 0.2).approveAt();
        double harsh = SCORER.profitableCutOff(TEST, 0.2, 1.0).approveAt();
        assertTrue(harsh >= gentle, "harsh " + harsh + " vs gentle " + gentle);
    }

    @Test
    void largeLoansCountForMore() {
        // Same repay chance for both; the default is on a loan four times the size of the repaid one.
        Applicant good = new Applicant(40_000, 0.2, 5, 0, 5_000, true);
        Applicant bad = new Applicant(40_000, 0.2, 5, 0, 20_000, false);
        CreditScorer s = CreditScorer.train(Collections.nCopies(20, good), 1);
        // Every applicant scores 100%, so the only cut-off approves both: 0.2 * 5,000 - 0.6 * 20,000.
        CreditScorer.ProfitCutOff r = s.profitableCutOff(List.of(good, bad), 0.2, 0.6);
        assertEquals(1.0, r.approveAt(), 1e-12);
        assertEquals(1_000 - 12_000, r.profit(), 1e-9);
        assertEquals(2, r.approved());
    }

    @Test
    void refusesBadTerms() {
        assertThrows(IllegalArgumentException.class, () -> SCORER.profitableCutOff(List.of(), 0.2, 0.6));
        assertThrows(IllegalArgumentException.class, () -> SCORER.profitableCutOff(TEST, 0, 0.6));
        assertThrows(IllegalArgumentException.class, () -> SCORER.profitableCutOff(TEST, Double.NaN, 0.6));
        assertThrows(IllegalArgumentException.class, () -> SCORER.profitableCutOff(TEST, 0.2, 0));
        assertThrows(IllegalArgumentException.class, () -> SCORER.profitableCutOff(TEST, 0.2, 1.5));
        IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
                () -> SCORER.profitableCutOff(TEST, 0.2, Double.NaN));
        assertTrue(e.getMessage().contains("Loss given default"), e.getMessage());
    }
}
