package com.simo.credit;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import org.junit.jupiter.api.Test;

class ImprovementsTest {

    private static final List<Applicant> ALL = SyntheticApplicants.generate(6_000, 8);
    private static final CreditScorer SCORER = CreditScorer.train(ALL.subList(0, 4_000), 5);
    private static final List<Applicant> TEST = ALL.subList(4_000, 6_000);

    @Test
    void thresholdsAreTheTreesCutOffsForOneFeature() {
        double[][] x = {{1, 0}, {2, 0}, {3, 0}, {4, 0}, {5, 0}, {6, 0}, {7, 0}, {8, 0}, {9, 0}};
        boolean[] y = {false, false, false, true, true, true, false, false, false};
        DecisionTree t = new DecisionTree(3, 1).fit(x, y, new String[] {"x", "y"});
        assertArrayEquals(new double[] {3.5, 6.5}, t.thresholds(0), 1e-12);
        assertEquals(0, t.thresholds(1).length);
        assertThrows(IllegalArgumentException.class, () -> t.thresholds(2));
    }

    @Test
    void eachChangeReallyGetsTheApplicantApproved() {
        int notApproved = 0, helped = 0;
        for (Applicant a : TEST) {
            if (SCORER.assess(a).outcome() == CreditScorer.Outcome.APPROVE) continue;
            notApproved++;
            List<CreditScorer.Change> changes = SCORER.improvements(a);
            if (!changes.isEmpty()) helped++;
            for (CreditScorer.Change c : changes) {
                assertEquals(CreditScorer.Outcome.APPROVE, c.outcome());
                assertTrue(c.to() != c.from());
                CreditScorer.Result r = SCORER.assess(apply(a, c));
                assertEquals(CreditScorer.Outcome.APPROVE, r.outcome(), c.describe());
                assertEquals(r.repayChance(), c.repayChance(), 1e-12);
            }
        }
        assertTrue(notApproved > 0 && helped > notApproved / 2,
                "most applicants who miss approval should have something they could change, got " + helped + " of " + notApproved);
    }

    @Test
    void suggestedLoanIsTheLargestThatWouldBeApproved() {
        int checked = 0;
        for (Applicant a : TEST) {
            for (CreditScorer.Change c : SCORER.improvements(a)) {
                if (!c.detail().equals("loan amount") || c.to() > c.from()) continue;
                // Every whole-pound loan between the suggestion and the request would still miss approval.
                for (double loan = c.to() + 1; loan < c.from(); loan++) {
                    Applicant closer = new Applicant(a.annualIncome(), a.debtToIncome(), a.creditHistoryYears(),
                            a.missedPayments(), loan, a.repaid());
                    assertFalse(SCORER.assess(closer).outcome() == CreditScorer.Outcome.APPROVE, "loan " + loan);
                }
                if (++checked == 30) return;
            }
        }
        assertTrue(checked > 0, "expected some applicants to be told to borrow less");
    }

    @Test
    void approvedApplicantsNeedNothingAndTargetsAreRespected() {
        for (Applicant a : TEST) {
            CreditScorer.Outcome now = SCORER.assess(a).outcome();
            if (now == CreditScorer.Outcome.APPROVE) assertTrue(SCORER.improvements(a).isEmpty());
            if (now != CreditScorer.Outcome.DECLINE) assertTrue(SCORER.improvements(a, CreditScorer.Outcome.REFER).isEmpty());
            assertTrue(SCORER.improvements(a, CreditScorer.Outcome.DECLINE).isEmpty());
            for (CreditScorer.Change c : SCORER.improvements(a, CreditScorer.Outcome.REFER))
                assertTrue(c.outcome() != CreditScorer.Outcome.DECLINE);
        }
        assertThrows(NullPointerException.class, () -> SCORER.improvements(TEST.get(0), null));
    }

    @Test
    void describesTheChange() {
        CreditScorer.Change c = new CreditScorer.Change("loan amount", 15_000, 9_400, 0.784, CreditScorer.Outcome.APPROVE);
        assertEquals("loan amount of 9,400 instead of 15,000 (repay chance 78%, APPROVE)", c.describe());
    }

    private static Applicant apply(Applicant a, CreditScorer.Change c) {
        double v = c.to();
        return switch (c.detail()) {
            case "annual income" -> new Applicant(v, a.debtToIncome(), a.creditHistoryYears(), a.missedPayments(), a.loanAmount(), a.repaid());
            case "debt-to-income" -> new Applicant(a.annualIncome(), v, a.creditHistoryYears(), a.missedPayments(), a.loanAmount(), a.repaid());
            case "credit history (years)" -> new Applicant(a.annualIncome(), a.debtToIncome(), v, a.missedPayments(), a.loanAmount(), a.repaid());
            case "missed payments" -> new Applicant(a.annualIncome(), a.debtToIncome(), a.creditHistoryYears(), (int) v, a.loanAmount(), a.repaid());
            case "loan amount" -> new Applicant(a.annualIncome(), a.debtToIncome(), a.creditHistoryYears(), a.missedPayments(), v, a.repaid());
            default -> throw new AssertionError(c.detail());
        };
    }
}
