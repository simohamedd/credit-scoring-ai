package com.simo.credit;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.EnumMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Random;

/** Wraps the decision tree as a lending decision: approve, refer to a human, or decline. */
public class CreditScorer {

    public enum Outcome { APPROVE, REFER, DECLINE }

    public record Result(Outcome outcome, double repayChance, List<String> reasons) { }

    /**
     * How one outcome band of a policy looks on a labelled set of applicants.
     *
     * @param applicants how many applicants got this outcome
     * @param repaid     how many of them actually repaid
     * @param share      their share of all applicants assessed
     */
    public record Band(int applicants, int repaid, double share) {
        /** Share of this band that repaid, or NaN when nobody landed in it. */
        public double repaidRate() {
            return applicants == 0 ? Double.NaN : (double) repaid / applicants;
        }
    }

    /**
     * One range of repay chances in a calibration table.
     *
     * @param from            lowest repay chance in the range (inclusive)
     * @param to              highest repay chance in the range (exclusive, except 1 for the last range)
     * @param applicants      how many applicants were given a repay chance in this range
     * @param meanRepayChance their average predicted repay chance, or NaN when the range is empty
     * @param repaidRate      the share of them that actually repaid, or NaN when the range is empty
     */
    public record CalibrationBin(double from, double to, int applicants, double meanRepayChance, double repaidRate) {
        /** Predicted minus actual repayment rate: positive when the model is too optimistic here. NaN when empty. */
        public double gap() {
            return meanRepayChance - repaidRate;
        }
    }

    /**
     * A change to one applicant detail that would lead to a better outcome, everything else staying the same.
     *
     * @param detail      the applicant detail to change, e.g. "loan amount"
     * @param from        the applicant's current value
     * @param to          the closest value that reaches the outcome
     * @param repayChance the repay chance with the change
     * @param outcome     the outcome with the change
     */
    public record Change(String detail, double from, double to, double repayChance, Outcome outcome) {
        /** For example "loan amount of 9,400 instead of 15,000 (repay chance 78%, APPROVE)". */
        public String describe() {
            return String.format("%s of %s instead of %s (repay chance %.0f%%, %s)",
                    detail, DecisionTree.fmt(to), DecisionTree.fmt(from), 100 * repayChance, outcome);
        }
    }

    /** The applicant details an improvement can change, in the order they are reported. */
    static final String[] DETAILS = {
        "annual income", "debt-to-income", "credit history (years)", "missed payments", "loan amount"
    };

    /** Default policy: approve from a 75% repay chance, refer to a human from 50%, decline below. */
    public static final double DEFAULT_APPROVE_AT = 0.75;
    public static final double DEFAULT_REFER_AT = 0.5;

    private final DecisionTree tree;
    private final double approveAt;
    private final double referAt;

    private CreditScorer(DecisionTree tree, double approveAt, double referAt) {
        if (!(referAt >= 0 && approveAt <= 1 && referAt <= approveAt))
            throw new IllegalArgumentException("Cut-offs must satisfy 0 <= refer <= approve <= 1, got approve "
                    + approveAt + " and refer " + referAt);
        this.tree = tree;
        this.approveAt = approveAt;
        this.referAt = referAt;
    }

    public static CreditScorer train(List<Applicant> history, int maxDepth) {
        double[][] x = history.stream().map(Applicant::features).toArray(double[][]::new);
        boolean[] y = new boolean[history.size()];
        for (int i = 0; i < y.length; i++) y[i] = history.get(i).repaid();
        int minLeaf = Math.max(10, history.size() / 200);
        return new CreditScorer(new DecisionTree(maxDepth, minLeaf).fit(x, y, Applicant.FEATURES),
                DEFAULT_APPROVE_AT, DEFAULT_REFER_AT);
    }

    /**
     * The same trained model with a different lending policy: approve when the repay chance is at least
     * {@code approveAt}, refer to a human when it is at least {@code referAt}, otherwise decline.
     * Setting both to the same value removes the referral band. This scorer is left unchanged.
     */
    public CreditScorer withThresholds(double approveAt, double referAt) {
        return new CreditScorer(tree, approveAt, referAt);
    }

    /**
     * The same lending policy on a smaller tree: {@link DecisionTree#pruned} with the given strength. Fewer rules
     * are easier to explain and often generalise as well; check the result on applicants the model hasn't seen.
     */
    public CreditScorer pruned(double alpha) {
        return new CreditScorer(tree.pruned(alpha), approveAt, referAt);
    }

    /** Saves the trained model and this scorer's cut-offs to a text file, so it can be loaded without retraining. */
    public void save(Path file) throws IOException {
        try (BufferedWriter out = Files.newBufferedWriter(file, StandardCharsets.UTF_8)) {
            out.write(FORMAT + "\n");
            out.write("policy " + approveAt + " " + referAt + "\n");
            tree.write(out);
        }
    }

    /**
     * Loads a scorer saved with {@link #save}. It makes the same decisions, with the same explanations,
     * as the scorer that was saved. Files that are corrupt, truncated or built for different applicant
     * details are refused with an {@link IOException}.
     */
    public static CreditScorer load(Path file) throws IOException {
        try (BufferedReader in = Files.newBufferedReader(file, StandardCharsets.UTF_8)) {
            DecisionTree.LineReader lines = new DecisionTree.LineReader(in);
            if (!FORMAT.equals(lines.next())) throw lines.error("not a credit scorer file (expected \"" + FORMAT + "\")");
            String[] policy = lines.fields("policy", 2);
            double approve = lines.number(policy[1], 0, 1);
            double refer = lines.number(policy[2], 0, 1);
            DecisionTree tree = DecisionTree.read(lines);
            if (!Arrays.equals(tree.featureNames(), Applicant.FEATURES))
                throw new IOException("Model was trained on different applicant details: "
                        + Arrays.toString(tree.featureNames()));
            try {
                return new CreditScorer(tree, approve, refer);
            } catch (IllegalArgumentException e) {
                throw new IOException("Invalid model: " + e.getMessage(), e);
            }
        }
    }

    private static final String FORMAT = "credit-scorer v1";

    public double approveAt() {
        return approveAt;
    }

    public double referAt() {
        return referAt;
    }

    public Result assess(Applicant a) {
        DecisionTree.Decision d = tree.explain(a.features());
        double p = tree.predictProbability(a.features());
        Outcome o = p >= approveAt ? Outcome.APPROVE : p >= referAt ? Outcome.REFER : Outcome.DECLINE;
        return new Result(o, p, d.reasons());
    }

    /** {@link #improvements(Applicant, Outcome)} aiming for approval. */
    public List<Change> improvements(Applicant a) {
        return improvements(a, Outcome.APPROVE);
    }

    /**
     * What would get this applicant to at least {@code target}: for each detail, the closest value that
     * reaches it when only that detail changes. Candidate values sit just either side of the cut-offs the
     * tree uses, rounded to whole pounds, whole missed payments, tenths of a year and hundredths of
     * debt-to-income. Details that cannot reach the target on their own are left out, and the list is empty
     * when the applicant already gets the target or better.
     */
    public List<Change> improvements(Applicant a, Outcome target) {
        Objects.requireNonNull(target, "target outcome");
        if (assess(a).outcome().compareTo(target) <= 0) return List.of();
        double[] current = {a.annualIncome(), a.debtToIncome(), a.creditHistoryYears(), a.missedPayments(), a.loanAmount()};
        List<Change> changes = new ArrayList<>();
        for (int d = 0; d < DETAILS.length; d++) {
            Change best = null;
            for (double v : candidates(d, a)) {
                if (v == current[d]) continue;
                Applicant changed = withDetail(a, d, v);
                if (changed == null) continue;
                Result r = assess(changed);
                if (r.outcome().compareTo(target) > 0) continue;
                double distance = Math.abs(v - current[d]);
                double bestDistance = best == null ? Double.POSITIVE_INFINITY : Math.abs(best.to() - current[d]);
                if (distance < bestDistance || distance == bestDistance && r.repayChance() > best.repayChance())
                    best = new Change(DETAILS[d], current[d], v, r.repayChance(), r.outcome());
            }
            if (best != null) changes.add(best);
        }
        return changes;
    }

    /** Values of one detail just either side of every cut-off that can move this applicant down another branch. */
    private List<Double> candidates(int detail, Applicant a) {
        List<Double> out = new ArrayList<>();
        switch (detail) {
            case 0 -> {
                for (double t : tree.thresholds(0)) around(t, 1, out);
                if (a.loanAmount() > 0)
                    for (double r : tree.thresholds(4)) if (r > 0) around(a.loanAmount() / r, 1, out);
            }
            case 1 -> { for (double t : tree.thresholds(1)) around(t, 100, out); }
            case 2 -> { for (double t : tree.thresholds(2)) around(t, 10, out); }
            case 3 -> { for (double t : tree.thresholds(3)) around(t, 1, out); }
            default -> { for (double r : tree.thresholds(4)) around(r * a.annualIncome(), 1, out); }
        }
        return out;
    }

    /** Adds the closest values on a grid of 1/perUnit at or below {@code t} and above it. */
    private static void around(double t, double perUnit, List<Double> out) {
        double k = Math.floor(t * perUnit);
        while (k / perUnit > t) k--;
        while ((k + 1) / perUnit <= t) k++;
        out.add(k / perUnit);
        out.add((k + 1) / perUnit);
    }

    /** The applicant with one detail replaced, or null if that would not be a valid application. */
    private static Applicant withDetail(Applicant a, int detail, double v) {
        try {
            return switch (detail) {
                case 0 -> new Applicant(v, a.debtToIncome(), a.creditHistoryYears(), a.missedPayments(), a.loanAmount(), a.repaid());
                case 1 -> new Applicant(a.annualIncome(), v, a.creditHistoryYears(), a.missedPayments(), a.loanAmount(), a.repaid());
                case 2 -> new Applicant(a.annualIncome(), a.debtToIncome(), v, a.missedPayments(), a.loanAmount(), a.repaid());
                case 3 -> new Applicant(a.annualIncome(), a.debtToIncome(), a.creditHistoryYears(), (int) v, a.loanAmount(), a.repaid());
                default -> new Applicant(a.annualIncome(), a.debtToIncome(), a.creditHistoryYears(), a.missedPayments(), v, a.repaid());
            };
        } catch (IllegalArgumentException invalid) {
            return null;
        }
    }

    /**
     * Applies this scorer's policy to applicants whose outcome is known and summarises each band:
     * how many were approved, referred and declined, and how often each group really repaid.
     * Every outcome is present in the result, in APPROVE, REFER, DECLINE order.
     */
    public Map<Outcome, Band> policyReport(List<Applicant> data) {
        requireData(data);
        int[] count = new int[Outcome.values().length];
        int[] repaid = new int[count.length];
        for (Applicant a : data) {
            int o = assess(a).outcome().ordinal();
            count[o]++;
            if (a.repaid()) repaid[o]++;
        }
        Map<Outcome, Band> report = new EnumMap<>(Outcome.class);
        for (Outcome o : Outcome.values())
            report.put(o, new Band(count[o.ordinal()], repaid[o.ordinal()], (double) count[o.ordinal()] / data.size()));
        return report;
    }

    /**
     * The most profitable approve cut-off on applicants whose outcome is known.
     *
     * @param approveAt     approving everyone with at least this repay chance gives the highest profit
     * @param profit        total profit at that cut-off, in pounds; negative when every cut-off loses money
     * @param approved      how many applicants that cut-off approves
     * @param approvedShare their share of all applicants assessed
     * @param breakEven     the repay chance at which a loan breaks even on these terms, if repay chances are accurate
     */
    public record ProfitCutOff(double approveAt, double profit, int approved, double approvedShare, double breakEven) { }

    /**
     * Finds the approve cut-off that would have made the most money on {@code data}. A repaid loan earns
     * {@code margin} times the loan amount and a defaulted one loses {@code lossGivenDefault} times it, so
     * large loans count for more than small ones. Every distinct repay chance is tried as a cut-off; on a tie
     * the higher (more cautious) cut-off wins. Use it with {@link #withThresholds} to set the approve cut-off.
     *
     * @throws IllegalArgumentException if the list is empty, the margin is not positive, or the loss given
     *                                  default is not above 0 and at most 1
     */
    public ProfitCutOff profitableCutOff(List<Applicant> data, double margin, double lossGivenDefault) {
        requireData(data);
        if (!(margin > 0) || Double.isInfinite(margin))
            throw new IllegalArgumentException("Margin must be a positive share of the loan, got " + margin);
        if (!(lossGivenDefault > 0 && lossGivenDefault <= 1))
            throw new IllegalArgumentException("Loss given default must be above 0 and at most 1, got " + lossGivenDefault);
        int n = data.size();
        double[] chance = new double[n];
        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) {
            chance[i] = tree.predictProbability(data.get(i).features());
            order[i] = i;
        }
        Arrays.sort(order, (a, b) -> Double.compare(chance[b], chance[a]));
        double profit = 0, bestProfit = Double.NEGATIVE_INFINITY, bestAt = chance[order[0]];
        int bestApproved = 0;
        for (int start = 0; start < n; ) {
            int end = start;
            while (end < n && chance[order[end]] == chance[order[start]]) {
                Applicant a = data.get(order[end]);
                profit += a.repaid() ? margin * a.loanAmount() : -lossGivenDefault * a.loanAmount();
                end++;
            }
            if (profit > bestProfit + 1e-9) {
                bestProfit = profit;
                bestAt = chance[order[start]];
                bestApproved = end;
            }
            start = end;
        }
        return new ProfitCutOff(bestAt, bestProfit, bestApproved, (double) bestApproved / n,
                lossGivenDefault / (margin + lossGivenDefault));
    }

    public double accuracy(List<Applicant> data) {
        requireData(data);
        long correct = data.stream().filter(a -> (tree.predictProbability(a.features()) >= 0.5) == a.repaid()).count();
        return (double) correct / data.size();
    }

    /**
     * ROC AUC of the repay chances on applicants whose outcome is known: the probability that a
     * randomly picked borrower who repaid gets a higher repay chance than one who defaulted. 0.5 is
     * no better than chance and 1 is a perfect ranking. Unlike {@link #accuracy}, it doesn't depend on
     * any cut-off, so it says how well the model would serve whichever policy a lender picks.
     * Applicants in the same leaf share a repay chance, and each such tie counts as half.
     *
     * @throws IllegalArgumentException if the list is empty or doesn't contain both repaid and defaulted loans
     */
    public double rocAuc(List<Applicant> data) {
        requireData(data);
        double[] scores = new double[data.size()];
        boolean[] repaid = new boolean[data.size()];
        for (int i = 0; i < scores.length; i++) {
            scores[i] = tree.predictProbability(data.get(i).features());
            repaid[i] = data.get(i).repaid();
        }
        return rocAuc(scores, repaid);
    }

    /**
     * Permutation importance on applicants whose outcome is known: for each applicant detail, how much the
     * ROC AUC drops when that detail's values are shuffled between the applicants, breaking its link with
     * the outcome while keeping its spread. The drop is averaged over {@code repeats} shuffles, and details
     * are listed with the biggest drop first. Unlike {@link DecisionTree#featureImportances()}, which is
     * worked out on the training data while the tree is built, this measures what the model relies on for
     * applicants it hasn't seen. A detail the tree never splits on scores exactly 0; a negative score means
     * shuffling it happened to help, so the model gets nothing from it on this data. The same seed always
     * gives the same result.
     *
     * @throws IllegalArgumentException if the list is empty, doesn't contain both repaid and defaulted loans,
     *                                  or {@code repeats} is not between 1 and 1,000
     */
    public Map<String, Double> permutationImportance(List<Applicant> data, int repeats, long seed) {
        requireData(data);
        if (repeats < 1 || repeats > 1000)
            throw new IllegalArgumentException("Repeats must be between 1 and 1,000, got " + repeats);
        int n = data.size();
        double[][] rows = new double[n][];
        boolean[] repaid = new boolean[n];
        for (int i = 0; i < n; i++) {
            rows[i] = data.get(i).features();
            repaid[i] = data.get(i).repaid();
        }
        double base = rocAuc(scores(rows), repaid);
        String[] names = tree.featureNames();
        double[] drop = new double[names.length];
        Random random = new Random(seed);
        for (int f = 0; f < names.length; f++) {
            double[] original = new double[n];
            for (int i = 0; i < n; i++) original[i] = rows[i][f];
            for (int r = 0; r < repeats; r++) {
                double[] shuffled = original.clone();
                for (int i = n - 1; i > 0; i--) {
                    int j = random.nextInt(i + 1);
                    double t = shuffled[i];
                    shuffled[i] = shuffled[j];
                    shuffled[j] = t;
                }
                for (int i = 0; i < n; i++) rows[i][f] = shuffled[i];
                drop[f] += base - rocAuc(scores(rows), repaid);
            }
            for (int i = 0; i < n; i++) rows[i][f] = original[i];
            drop[f] /= repeats;
        }
        Integer[] order = new Integer[names.length];
        for (int f = 0; f < order.length; f++) order[f] = f;
        Arrays.sort(order, (a, b) -> Double.compare(drop[b], drop[a]));
        Map<String, Double> out = new LinkedHashMap<>();
        for (int f : order) out.put(names[f], drop[f] == 0 ? 0.0 : drop[f]);
        return out;
    }

    private double[] scores(double[][] rows) {
        double[] s = new double[rows.length];
        for (int i = 0; i < rows.length; i++) s[i] = tree.predictProbability(rows[i]);
        return s;
    }

    /** Gini coefficient, the usual credit-industry form of AUC: 2 x AUC - 1, from 0 (random) to 1 (perfect). */
    public double gini(List<Applicant> data) {
        return 2 * rocAuc(data) - 1;
    }

    /**
     * Kolmogorov-Smirnov separation between repaid and defaulted loans: the largest gap between the share of
     * defaulters and the share of good borrowers at or below some repay chance.
     *
     * @param ks      0 (the two groups get the same spread of repay chances) to 1 (every defaulter scores
     *                below every good borrower)
     * @param splitAt the repay chance where the gap is widest; declining everyone at or below it separates
     *                the two groups best
     */
    public record Separation(double ks, double splitAt) { }

    /**
     * KS statistic, the other number credit teams quote next to Gini. Where ROC AUC averages over every
     * cut-off, KS reports the single cut-off that best separates repaid from defaulted loans and how well
     * it does, which is a natural starting point for a decline threshold. Applicants who share a repay
     * chance stay on the same side of any cut-off.
     *
     * @throws IllegalArgumentException if the list is empty or doesn't contain both repaid and defaulted loans
     */
    public Separation separation(List<Applicant> data) {
        requireData(data);
        double[] scores = new double[data.size()];
        boolean[] repaid = new boolean[data.size()];
        for (int i = 0; i < scores.length; i++) {
            scores[i] = tree.predictProbability(data.get(i).features());
            repaid[i] = data.get(i).repaid();
        }
        return separation(scores, repaid);
    }

    /**
     * Brier score of the repay chances: the mean squared difference between each repay chance and what
     * happened (1 if repaid, 0 if defaulted). 0 is perfect; lower is better. Where {@link #rocAuc} only
     * looks at the ordering, this checks that a 75% repay chance really means about 3 in 4 repay, which is
     * what the approve and refer cut-offs assume.
     *
     * @throws IllegalArgumentException if the list is empty
     */
    public double brierScore(List<Applicant> data) {
        requireData(data);
        double total = 0;
        for (Applicant a : data) {
            double miss = tree.predictProbability(a.features()) - (a.repaid() ? 1 : 0);
            total += miss * miss;
        }
        return total / data.size();
    }

    /**
     * Brier skill score: 1 - Brier score / the Brier score of always predicting this data's repayment rate.
     * 1 is perfect, 0 is no better than knowing the overall rate, and below 0 is worse than that.
     *
     * @throws IllegalArgumentException if the list is empty or contains only repaid or only defaulted loans
     */
    public double brierSkillScore(List<Applicant> data) {
        requireData(data);
        double rate = data.stream().filter(Applicant::repaid).count() / (double) data.size();
        if (rate == 0 || rate == 1)
            throw new IllegalArgumentException("Need both repaid and defaulted loans to compare with the base rate");
        return 1 - brierScore(data) / (rate * (1 - rate));
    }

    /**
     * Calibration table: splits the repay chance scale into {@code bins} equal ranges and, for the applicants
     * in each, compares the average predicted repay chance with the share that really repaid. Where the
     * {@link #brierScore} is one number, this shows where the chances are too optimistic or too harsh, which
     * matters most around the approve and refer cut-offs. Every range is returned, lowest first; empty ones
     * have 0 applicants and NaN rates.
     *
     * @throws IllegalArgumentException if the list is empty or {@code bins} is not between 1 and 100
     */
    public List<CalibrationBin> calibration(List<Applicant> data, int bins) {
        requireData(data);
        if (bins < 1 || bins > 100) throw new IllegalArgumentException("Bins must be between 1 and 100, got " + bins);
        int[] count = new int[bins];
        int[] repaid = new int[bins];
        double[] chance = new double[bins];
        for (Applicant a : data) {
            double p = tree.predictProbability(a.features());
            int b = Math.min(bins - 1, (int) Math.floor(p * bins));
            count[b]++;
            chance[b] += p;
            if (a.repaid()) repaid[b]++;
        }
        List<CalibrationBin> out = new ArrayList<>(bins);
        for (int b = 0; b < bins; b++) {
            double mean = count[b] == 0 ? Double.NaN : chance[b] / count[b];
            double rate = count[b] == 0 ? Double.NaN : (double) repaid[b] / count[b];
            out.add(new CalibrationBin((double) b / bins, (double) (b + 1) / bins, count[b], mean, rate));
        }
        return out;
    }

    /**
     * One range of repay chances in a stability check.
     *
     * @param from          lowest repay chance in the range (inclusive)
     * @param to            highest repay chance in the range (exclusive, except 1 for the last range)
     * @param baselineShare share of the baseline applicants given a repay chance in this range
     * @param currentShare  share of the current applicants given a repay chance in this range
     * @param contribution  this range's part of the index: (current - baseline) x ln(current / baseline)
     */
    public record StabilityBin(double from, double to, double baselineShare, double currentShare, double contribution) { }

    /**
     * Population Stability Index of the repay chances between two groups of applicants.
     *
     * @param psi  0 when both groups spread over the ranges in the same way; grows as they drift apart
     * @param bins every range, lowest first, with each group's share and its contribution to {@code psi}
     */
    public record Stability(double psi, List<StabilityBin> bins) {
        /** The usual reading: below 0.1 stable, 0.1 to 0.25 a moderate shift, 0.25 or more a major shift. */
        public String verdict() {
            return psi < 0.1 ? "stable" : psi < 0.25 ? "moderate shift" : "major shift";
        }
    }

    /** Share used in place of an empty range on one side, so the index stays finite. */
    static final double EMPTY_SHARE = 1e-4;

    /**
     * Population Stability Index: whether the applicants being scored now still get the same spread of repay
     * chances as a baseline group, usually the applicants the model was built and checked on. A model is only
     * as good as its resemblance to the people it is used on, and this needs no outcomes, so it warns about
     * drift long before defaults come in. Splits 0-100% into {@code bins} equal ranges and adds up
     * (current share - baseline share) x ln(current share / baseline share). A range empty in both groups adds
     * nothing; a range empty in only one counts as holding {@link #EMPTY_SHARE} of it. The {@code repaid}
     * field is ignored.
     *
     * @throws IllegalArgumentException if either list is empty or {@code bins} is not between 1 and 100
     */
    public Stability stability(List<Applicant> baseline, List<Applicant> current, int bins) {
        if (baseline == null || baseline.isEmpty()) throw new IllegalArgumentException("Need at least one baseline applicant");
        if (current == null || current.isEmpty()) throw new IllegalArgumentException("Need at least one current applicant");
        if (bins < 1 || bins > 100) throw new IllegalArgumentException("Bins must be between 1 and 100, got " + bins);
        double[] expected = shares(baseline, bins);
        double[] actual = shares(current, bins);
        List<StabilityBin> out = new ArrayList<>(bins);
        double psi = 0;
        for (int b = 0; b < bins; b++) {
            double contribution = 0;
            if (expected[b] > 0 || actual[b] > 0) {
                double e = Math.max(expected[b], EMPTY_SHARE), a = Math.max(actual[b], EMPTY_SHARE);
                contribution = (a - e) * Math.log(a / e);
            }
            psi += contribution;
            out.add(new StabilityBin((double) b / bins, (double) (b + 1) / bins, expected[b], actual[b], contribution));
        }
        return new Stability(psi, out);
    }

    /** Share of the applicants whose repay chance falls in each of {@code bins} equal ranges. */
    private double[] shares(List<Applicant> data, int bins) {
        double[] share = new double[bins];
        for (Applicant a : data) {
            double p = tree.predictProbability(a.features());
            share[Math.min(bins - 1, (int) Math.floor(p * bins))]++;
        }
        for (int b = 0; b < bins; b++) share[b] /= data.size();
        return share;
    }

    /** Tie-aware AUC from ranks (Mann-Whitney U); tied scores share their average rank. */
    static double rocAuc(double[] scores, boolean[] positive) {
        int n = scores.length;
        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) order[i] = i;
        Arrays.sort(order, (a, b) -> Double.compare(scores[a], scores[b]));
        long pos = 0;
        double rankSum = 0;
        for (int start = 0; start < n; ) {
            int end = start;
            while (end < n && scores[order[end]] == scores[order[start]]) end++;
            double avgRank = (start + 1 + end) / 2.0;
            for (int k = start; k < end; k++) {
                if (positive[order[k]]) {
                    pos++;
                    rankSum += avgRank;
                }
            }
            start = end;
        }
        long neg = n - pos;
        if (pos == 0 || neg == 0)
            throw new IllegalArgumentException("Need both repaid and defaulted loans to measure ranking, got "
                    + pos + " repaid and " + neg + " defaulted");
        return (rankSum - pos * (pos + 1) / 2.0) / ((double) pos * neg);
    }

    /** KS from sorted scores: walks up the distinct repay chances, tracking both cumulative shares. */
    static Separation separation(double[] scores, boolean[] positive) {
        int n = scores.length;
        long pos = 0;
        for (boolean p : positive) if (p) pos++;
        long neg = n - pos;
        if (pos == 0 || neg == 0)
            throw new IllegalArgumentException("Need both repaid and defaulted loans to measure separation, got "
                    + pos + " repaid and " + neg + " defaulted");
        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) order[i] = i;
        Arrays.sort(order, (a, b) -> Double.compare(scores[a], scores[b]));
        long goodBelow = 0, badBelow = 0;
        double best = 0, splitAt = scores[order[0]];
        for (int start = 0; start < n; ) {
            int end = start;
            while (end < n && scores[order[end]] == scores[order[start]]) {
                if (positive[order[end]]) goodBelow++; else badBelow++;
                end++;
            }
            double gap = Math.abs((double) badBelow / neg - (double) goodBelow / pos);
            if (gap > best) {
                best = gap;
                splitAt = scores[order[start]];
            }
            start = end;
        }
        return new Separation(best, splitAt);
    }

    private static void requireData(List<Applicant> data) {
        if (data == null || data.isEmpty()) throw new IllegalArgumentException("Need at least one applicant to evaluate on");
    }

    public DecisionTree tree() {
        return tree;
    }
}
