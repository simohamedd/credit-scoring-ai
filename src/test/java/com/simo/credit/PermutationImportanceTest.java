package com.simo.credit;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

class PermutationImportanceTest {

    private final List<Applicant> all = SyntheticApplicants.generate(4_000, 21);
    private final List<Applicant> train = all.subList(0, 3_000);
    private final List<Applicant> test = all.subList(3_000, 4_000);

    @Test
    void listsEveryDetailWithTheBiggestDropFirst() {
        Map<String, Double> imp = CreditScorer.train(train, 4).permutationImportance(test, 3, 1);
        assertEquals(List.of(Applicant.FEATURES).stream().sorted().toList(), imp.keySet().stream().sorted().toList());
        List<Double> drops = new ArrayList<>(imp.values());
        for (int i = 1; i < drops.size(); i++) assertTrue(drops.get(i - 1) >= drops.get(i), drops.toString());
        assertTrue(drops.get(0) > 0.01, "shuffling the most used detail should hurt the ranking: " + imp);
    }

    @Test
    void detailsTheTreeNeverSplitsOnScoreExactlyZero() {
        CreditScorer stump = CreditScorer.train(train, 1);
        Map<String, Double> imp = stump.permutationImportance(test, 2, 5);
        int used = 0;
        for (int f = 0; f < Applicant.FEATURES.length; f++) {
            double drop = imp.get(Applicant.FEATURES[f]);
            if (stump.tree().thresholds(f).length == 0) assertEquals(0.0, drop, 0.0);
            else {
                used++;
                assertTrue(drop > 0, Applicant.FEATURES[f] + " " + drop);
            }
        }
        assertEquals(1, used);
    }

    @Test
    void sameSeedSameResultAndDataIsLeftAlone() {
        CreditScorer scorer = CreditScorer.train(train, 3);
        double auc = scorer.rocAuc(test);
        assertEquals(scorer.permutationImportance(test, 2, 9), scorer.permutationImportance(test, 2, 9));
        assertEquals(auc, scorer.rocAuc(test), 0.0);
    }

    @Test
    void refusesBadInput() {
        CreditScorer scorer = CreditScorer.train(train, 2);
        assertThrows(IllegalArgumentException.class, () -> scorer.permutationImportance(List.of(), 1, 1));
        assertThrows(IllegalArgumentException.class, () -> scorer.permutationImportance(test, 0, 1));
        assertThrows(IllegalArgumentException.class, () -> scorer.permutationImportance(test, 1001, 1));
        List<Applicant> onlyRepaid = test.stream().filter(Applicant::repaid).toList();
        assertThrows(IllegalArgumentException.class, () -> scorer.permutationImportance(onlyRepaid, 1, 1));
    }
}
