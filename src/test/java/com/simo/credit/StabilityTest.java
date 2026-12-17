package com.simo.credit;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import java.util.stream.Collectors;
import org.junit.jupiter.api.Test;

class StabilityTest {

    private static final List<Applicant> ALL = SyntheticApplicants.generate(6_000, 21);
    private static final List<Applicant> TRAIN = ALL.subList(0, 4_000);
    private static final List<Applicant> TEST = ALL.subList(4_000, 6_000);
    private static final CreditScorer SCORER = CreditScorer.train(TRAIN, 4);

    @Test
    void sameGroupIsPerfectlyStable() {
        CreditScorer.Stability s = SCORER.stability(TEST, TEST, 10);
        assertEquals(0.0, s.psi(), 1e-12);
        assertEquals("stable", s.verdict());
    }

    @Test
    void freshApplicantsFromTheSamePopulationAreStable() {
        CreditScorer.Stability s = SCORER.stability(TRAIN, TEST, 10);
        assertTrue(s.psi() < 0.1, "PSI " + s.psi());
        assertEquals("stable", s.verdict());
    }

    @Test
    void riskierApplicantsShowAShift() {
        // The same people, each with three more missed payments and a stretched budget.
        List<Applicant> riskier = TEST.stream()
                .map(a -> new Applicant(a.annualIncome(), Math.min(1, a.debtToIncome() + 0.25), a.creditHistoryYears(),
                        a.missedPayments() + 3, a.loanAmount(), a.repaid()))
                .collect(Collectors.toList());
        CreditScorer.Stability s = SCORER.stability(TRAIN, riskier, 10);
        assertTrue(s.psi() >= 0.25, "PSI " + s.psi());
        assertEquals("major shift", s.verdict());
    }

    @Test
    void binsAddUpToTheIndexAndMatchCountingByHand() {
        CreditScorer.Stability s = SCORER.stability(TRAIN, TEST, 5);
        assertEquals(5, s.bins().size());
        double sum = 0, baseline = 0, current = 0;
        for (int b = 0; b < 5; b++) {
            CreditScorer.StabilityBin bin = s.bins().get(b);
            assertEquals(b / 5.0, bin.from(), 1e-12);
            assertEquals((b + 1) / 5.0, bin.to(), 1e-12);
            assertEquals(shareIn(TRAIN, bin), bin.baselineShare(), 1e-12);
            assertEquals(shareIn(TEST, bin), bin.currentShare(), 1e-12);
            assertTrue(bin.contribution() >= 0, bin.toString());
            sum += bin.contribution();
            baseline += bin.baselineShare();
            current += bin.currentShare();
        }
        assertEquals(s.psi(), sum, 1e-12);
        assertEquals(1.0, baseline, 1e-9);
        assertEquals(1.0, current, 1e-9);
    }

    @Test
    void rangeEmptyOnOneSideStaysFinite() {
        Applicant safe = new Applicant(90_000, 0.05, 20, 0, 2_000, true);
        Applicant risky = new Applicant(15_000, 0.9, 0, 8, 20_000, false);
        CreditScorer.Stability s = SCORER.stability(List.of(safe), List.of(risky), 10);
        assertTrue(Double.isFinite(s.psi()) && s.psi() > 0.25, "PSI " + s.psi());
        // Swapping the groups gives the same index: the formula is symmetric.
        assertEquals(s.psi(), SCORER.stability(List.of(risky), List.of(safe), 10).psi(), 1e-12);
    }

    @Test
    void verdictUsesTheUsualCutOffs() {
        assertEquals("stable", new CreditScorer.Stability(0.099, List.of()).verdict());
        assertEquals("moderate shift", new CreditScorer.Stability(0.1, List.of()).verdict());
        assertEquals("moderate shift", new CreditScorer.Stability(0.249, List.of()).verdict());
        assertEquals("major shift", new CreditScorer.Stability(0.25, List.of()).verdict());
    }

    @Test
    void refusesBadArguments() {
        assertThrows(IllegalArgumentException.class, () -> SCORER.stability(List.of(), TEST, 10));
        assertThrows(IllegalArgumentException.class, () -> SCORER.stability(TEST, List.of(), 10));
        assertThrows(IllegalArgumentException.class, () -> SCORER.stability(null, TEST, 10));
        assertThrows(IllegalArgumentException.class, () -> SCORER.stability(TRAIN, TEST, 0));
        assertThrows(IllegalArgumentException.class, () -> SCORER.stability(TRAIN, TEST, 101));
    }

    private static double shareIn(List<Applicant> data, CreditScorer.StabilityBin bin) {
        long n = data.stream().map(a -> SCORER.assess(a).repayChance())
                .filter(p -> p >= bin.from() && (p < bin.to() || bin.to() == 1.0)).count();
        return (double) n / data.size();
    }
}
