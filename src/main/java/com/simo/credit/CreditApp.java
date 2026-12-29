package com.simo.credit;

import java.util.List;

/** Trains the credit model and assesses example applicants. Run with: mvn -q compile exec:java */
public class CreditApp {

    public static void main(String[] args) {
        List<Applicant> all = SyntheticApplicants.generate(12_000, 11);
        List<Applicant> train = all.subList(0, 9_000);
        List<Applicant> test = all.subList(9_000, 12_000);

        long repaid = test.stream().filter(Applicant::repaid).count();
        double baseline = Math.max(repaid, test.size() - repaid) / (double) test.size();

        // The policy compares repay chances with its cut-offs, so tune on how close they are to what happened.
        CrossValidation.Result cv = CrossValidation.chooseDepth(train, 5, 1, 7, CrossValidation.Criterion.BRIER_SCORE);
        System.out.println("Choosing tree depth with 5-fold cross-validation (Brier score, lower is better):");
        cv.meanScoreByDepth().forEach((d, brier) -> System.out.printf("  depth %d  %.4f +/- %.4f%s%n",
                d, brier, cv.standardErrorByDepth().get(d), d == cv.bestDepth() ? "  <- chosen" : ""));
        System.out.printf("  (simplest depth within one standard error of the best: %d)%n", cv.simplestWithinOneStandardError());
        System.out.println();

        CreditScorer scorer = CreditScorer.train(train, cv.bestDepth());
        System.out.printf("Trained on %,d past loans, tested on %,d unseen applicants%n", train.size(), test.size());
        System.out.printf("Accuracy %.1f%%  (always guessing the most common outcome: %.1f%%)%n",
                100 * scorer.accuracy(test), 100 * baseline);
        System.out.printf("ROC AUC %.3f, Gini %.3f  (how well repay chances rank good borrowers above bad ones; random: 0.5 and 0)%n",
                scorer.rocAuc(test), scorer.gini(test));
        CreditScorer.Separation sep = scorer.separation(test);
        System.out.printf("KS %.3f  (widest gap between defaulters and good borrowers, at a repay chance of %.1f%% or below)%n",
                sep.ks(), 100 * sep.splitAt());
        System.out.printf("Brier score %.3f, skill %.3f  (how close repay chances are to what happened; base rate only: skill 0)%n",
                scorer.brierScore(test), scorer.brierSkillScore(test));
        System.out.println("Calibration (predicted repay chance vs how many really repaid):");
        for (CreditScorer.CalibrationBin bin : scorer.calibration(test, 5)) {
            if (bin.applicants() == 0) continue;
            System.out.printf("  %3.0f-%3.0f%%  %5d applicants  predicted %5.1f%%  repaid %5.1f%%%n",
                    100 * bin.from(), 100 * bin.to(), bin.applicants(), 100 * bin.meanRepayChance(), 100 * bin.repaidRate());
        }
        CreditScorer.Stability stability = scorer.stability(train, test, 10);
        System.out.printf("Population stability index, training vs unseen applicants: %.4f (%s; 0.1 or more is worth a look, 0.25 or more is a major shift)%n",
                stability.psi(), stability.verdict());
        System.out.println();
        System.out.printf("The model learned %d rules. The top three levels:%n", scorer.tree().leaves());
        System.out.println(scorer.tree().describe(3));

        CreditScorer pruned = scorer.pruned(0.0002);
        System.out.printf("Pruned with cost-complexity 0.0002: %d rules, Brier score %.4f on unseen applicants (unpruned %.4f)%n%n",
                pruned.tree().leaves(), pruned.brierScore(test), scorer.brierScore(test));

        System.out.println("What the model relies on most (share of impurity removed by its splits):");
        scorer.tree().featureImportances().forEach((name, share) ->
                System.out.printf("  %-24s %5.1f%%%n", name, 100 * share));
        System.out.println("Drop in ROC AUC on the unseen applicants when each detail is shuffled (permutation importance):");
        scorer.permutationImportance(test, 5, 1).forEach((name, drop) ->
                System.out.printf("  %-24s %6.3f%n", name, drop));
        System.out.println();

        System.out.println("How the policy splits the unseen applicants:");
        printPolicy("default (approve 75%, refer 50%)", scorer, test);
        printPolicy("cautious (approve 85%, refer 60%)", scorer.withThresholds(0.85, 0.6), test);
        CreditScorer.ProfitCutOff best = scorer.profitableCutOff(test, 0.2, 0.6);
        System.out.println("Most profitable approve cut-off, earning 20% on a repaid loan and losing 60% of a defaulted one:");
        System.out.printf("  approve from %.1f%%: profit %,.0f, %.1f%% of applicants approved (break-even repay chance %.0f%%)%n",
                100 * best.approveAt(), best.profit(), 100 * best.approvedShare(), 100 * best.breakEven());
        System.out.println();

        assess(scorer, "Steady earner", new Applicant(52_000, 0.18, 9, 0, 8_000, false));
        assess(scorer, "Stretched borrower", new Applicant(24_000, 0.55, 2, 3, 15_000, false));
        assess(scorer, "Just short", new Applicant(30_000, 0.30, 4, 0, 14_000, false));
    }

    private static void printPolicy(String label, CreditScorer scorer, List<Applicant> data) {
        System.out.println("  " + label);
        scorer.policyReport(data).forEach((outcome, band) -> System.out.printf("    %-8s %5.1f%% of applicants, %s repaid%n",
                outcome, 100 * band.share(),
                band.applicants() == 0 ? "-" : String.format("%.1f%%", 100 * band.repaidRate())));
    }

    private static void assess(CreditScorer scorer, String label, Applicant a) {
        CreditScorer.Result r = scorer.assess(a);
        System.out.printf("%s: %s (repay chance %.0f%%)%n", label, r.outcome(), 100 * r.repayChance());
        r.reasons().forEach(reason -> System.out.println("   because " + reason));
        if (r.outcome() != CreditScorer.Outcome.APPROVE) {
            List<CreditScorer.Change> changes = scorer.improvements(a);
            if (changes.isEmpty()) System.out.println("   no single change would get this approved");
            changes.forEach(c -> System.out.println("   would be approved with " + c.describe()));
        }
        System.out.println();
    }
}
