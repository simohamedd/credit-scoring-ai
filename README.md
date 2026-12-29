# Credit Scoring AI

[![Build and test](https://github.com/simohamedd/credit-scoring-ai/actions/workflows/build.yml/badge.svg)](https://github.com/simohamedd/credit-scoring-ai/actions/workflows/build.yml)

Decides whether to approve a loan using a decision tree written from scratch in Java (CART with Gini impurity). Every decision comes with the exact rules behind it, which matters in lending, where customers have a right to an explanation.

## How it works
1. **Data:** `SyntheticApplicants` creates past loans whose chance of repayment depends on income, debt-to-income, credit history, missed payments and loan size, through a hidden rule plus randomness.
2. **Model:** `DecisionTree` finds the split that best separates repaid from defaulted loans at each step, up to a maximum depth, with a minimum number of applicants per leaf to avoid overfitting. Each cut-off sits halfway between the two neighbouring values it separates. If those values are so close that no number fits between them, the lower value is the cut-off. Taking the midpoint there could round up to the higher value and send every applicant down one branch, leaving an empty leaf with a repay chance of NaN. The midpoint is also worked out without overflowing, so very large values still get a finite cut-off.
3. **Tuning:** `CrossValidation` tries tree depths 1 to 7 with 5-fold cross-validation and picks the one that generalises best, instead of a hand-picked value. By default each depth is judged on accuracy, but accuracy only checks a 50% repay chance, which isn't a cut-off the lending policy uses. `chooseDepth(data, 5, 1, 7, Criterion.ROC_AUC)` judges the ranking instead and `Criterion.BRIER_SCORE` how close the repay chances are to what happened (lower is better; the shallowest depth wins a tie either way). On the demo data accuracy even rates depth 1 slightly above depth 2 (78.9% against 78.7%), while ROC AUC and the Brier score both clearly prefer depth 2. The demo tunes on the Brier score, since the approve and refer cut-offs compare repay chances directly. Folds are stratified: defaulted and repaid applicants are dealt round the folds separately, so every fold gets the same mix of outcomes as the whole set, whatever order the loan book is in (plain round-robin over a file that alternates repaid and defaulted loans, split two ways, gave each fold only one kind). ROC AUC needs both repaid and defaulted loans in every fold, so with fewer defaults than folds it names the fold that has none.
   Each depth's mean also comes with a standard error (`standardErrorByDepth()`: the spread of the fold scores over √folds), which says how much of the gap between two depths is just noise from how the folds fell. `simplestWithinOneStandardError()` applies CART's one-standard-error rule: the shallowest depth whose mean is within one standard error of the best one. It is never deeper than `bestDepth()`, and is the safer pick when a deeper tree only wins by a margin the folds can't confirm. On the demo data the Brier score is best at depth 7 (0.1175 ± 0.0030, 77 rules); depth 6 (0.1205, 51 rules) falls just outside one standard error, so the rule keeps depth 7 as well. The demo prints both and trains on the best. `CrossValidation.foldScores(...)` returns the per-fold scores if you want to look at them directly.
   **Pruning:** depth is a blunt control: it cuts every branch at the same level, even ones that still separate applicants well, and keeps weak splits higher up. `tree.pruned(alpha)` (or `scorer.pruned(alpha)`, which keeps the lending policy) applies CART's minimal cost-complexity pruning to a copy of the tree: each split is charged `alpha` per extra leaf against the Gini impurity it removes (weighted by its share of the training applicants), and the weakest split is turned back into a leaf for as long as it doesn't pay for itself. `tree.pruningAlphas()` lists the strengths at which another split goes, smallest first, ending with the one that leaves only the root; strengths in between give the same tree as the step below. Feature importances are worked out again from the splits that are left, and the pruned tree saves and loads like any other. On the demo data, `scorer.pruned(0.0002)` drops the depth-7 tree from 77 rules to 60 with the same test Brier score (0.1139 against 0.1137); at 0.001 it has 27 rules and a Brier score of 0.1196. The strength must be finite and at least 0.
4. **Decision:** `CreditScorer` turns the predicted repay chance into **Approve** (75% or more), **Refer** to a human (50–75%) or **Decline**.
5. **Explanation:** for each applicant, the rules followed, for example "missed payments is above 1.50 (applicant: 3)". When the tree splits on the same detail more than once on the way down, those splits are merged into one range, so each detail is mentioned once: "missed payments is above 2.50 and at most 3.50 (applicant: 3)" rather than three separate rules. Cut-offs are printed exactly (up to four decimals), since the tree places them halfway between data values: "debt-to-income is above 0.265 (applicant: 0.27)", never "above 0.27 (applicant: 0.27)". The applicant's value keeps its usual format unless it needs more decimals to sit visibly on the right side of the cut-off.
6. **Feature importance:** `DecisionTree.featureImportances()` ranks the applicant details by how much the model relies on them overall (Gini importance: the impurity each feature's splits remove, weighted by how many applicants reach them, as a share of the total). Shares sum to 1; a feature the tree never splits on scores 0.
   Gini importance is worked out on the training data as the tree is built, so it can credit a detail for splits that only fit noise. `scorer.permutationImportance(applicants, repeats, seed)` checks the model on applicants whose outcome is known, ideally ones it hasn't seen: for each detail it shuffles that detail's values between the applicants and reports how much ROC AUC drops, averaged over `repeats` shuffles, biggest drop first. A detail the tree never splits on scores exactly 0, and a score near or below 0 means the model gets nothing from it on that data. The same seed gives the same result. On the demo test set:
   ```
   missed payments           0.252
   loan / income             0.060
   debt-to-income            0.058
   credit history (years)    0.042
   annual income             0.014
   ```
   It needs both repaid and defaulted loans and between 1 and 1,000 repeats.

## Measuring the ranking
Accuracy only checks decisions at a 50% repay chance, but the lending policy can put its cut-offs anywhere. `scorer.rocAuc(applicants)` measures how well the repay chances rank the people who repaid above those who defaulted, whatever the cut-off: 0.5 is a coin toss and 1 is perfect. `scorer.gini(applicants)` gives the same thing as the Gini coefficient (2 × AUC − 1) that credit teams usually quote. Everyone in the same leaf gets the same repay chance, so a repaid/defaulted pair with equal chances counts as half a correct ranking. Both need at least one repaid and one defaulted loan, and throw an `IllegalArgumentException` otherwise.

Credit teams usually quote the Kolmogorov-Smirnov statistic next to Gini. `scorer.separation(applicants)` returns it as `ks()`: the widest gap, over every repay-chance cut-off, between the share of defaulters and the share of good borrowers at or below that cut-off. 0 means both groups get the same spread of repay chances and 1 means every defaulter scores below every good borrower. `splitAt()` is the repay chance where that gap is widest, a natural starting point for a decline cut-off. Applicants who share a repay chance (everyone in a leaf) stay on the same side of any cut-off. On the demo test set KS is 0.667, widest at a repay chance of 55.3%. It needs both repaid and defaulted loans too.

Ranking well isn't the whole story: the lending policy compares repay chances directly with its cut-offs, so a 75% repay chance should mean about 3 in 4 people repay. `scorer.brierScore(applicants)` is the mean squared difference between each repay chance and what happened (1 for repaid, 0 for defaulted): 0 is perfect and lower is better. `scorer.brierSkillScore(applicants)` compares it with always predicting the data's overall repayment rate: 1 is perfect, 0 is no better than that, and negative is worse. The skill score needs both repaid and defaulted loans; both refuse an empty list.

The Brier score is one number; `scorer.calibration(applicants, bins)` shows where the repay chances are off. It splits 0–100% into `bins` equal ranges and, for the applicants in each, gives the average predicted repay chance and the share that really repaid (`gap()` is the difference: positive means too optimistic). On the demo test set:
```
  0- 20%    735 applicants  predicted   6.2%  repaid  10.2%
 20- 40%    131 applicants  predicted  32.3%  repaid  33.6%
 40- 60%    360 applicants  predicted  50.5%  repaid  50.8%
 60- 80%    348 applicants  predicted  73.4%  repaid  71.6%
 80-100%   1426 applicants  predicted  94.4%  repaid  92.8%
```
Every range is returned, lowest first; an empty one has 0 applicants and `NaN` rates. A repay chance of exactly 100% goes in the top range. It refuses an empty list and fewer than 1 or more than 100 bins. On the data the tree was trained on, every range matches exactly, since each leaf predicts its own training repayment rate, so check it on applicants the model hasn't seen.

## Watching for drift
A model is trained once and then used on new applicants for months, and it is only as good as their resemblance to the people it learned from. A new marketing channel or a downturn can change who applies long before the defaults show it. `scorer.stability(baseline, current, bins)` gives the Population Stability Index of the repay chances, the check credit teams run for this: it splits 0–100% into `bins` equal ranges and adds up (current share − baseline share) × ln(current share ÷ baseline share). It needs no outcomes (`repaid` is ignored), so it can be run on this month's applications straight away:
```java
CreditScorer.Stability s = scorer.stability(trainingApplicants, thisMonth, 10);
s.psi();     // 0 when both groups spread the same way
s.verdict(); // "stable" below 0.1, "moderate shift" up to 0.25, "major shift" from 0.25
s.bins();    // each range's baseline share, current share and contribution, to see where it moved
```
A range empty in both groups adds nothing; one empty in only one group counts as holding 0.01% of it, so the index stays finite. Swapping the two groups gives the same index. On the demo data the training and unseen applicants come from the same population and score 0.0012. It refuses an empty list on either side and fewer than 1 or more than 100 bins.

## Input validation
Applications that cannot describe a real person are rejected with an `IllegalArgumentException` instead of being scored:
- annual income must be positive (the model uses loan / income, which is undefined at zero);
- debt-to-income must be between 0 and 1;
- credit history, missed payments and loan amount cannot be negative;
- missing (`NaN`) or infinite values are refused everywhere.

`DecisionTree.fit` likewise refuses an empty dataset, a label count that doesn't match the rows, rows of different widths, a feature-name count that doesn't match the columns, and missing or infinite values, naming the offending row. Once trained, `predictProbability` and `explain` only accept a row with exactly one finite value per training feature; a short, long or `NaN`-containing row is refused rather than quietly sent down the wrong branch.

`CrossValidation` needs a non-empty list, between 2 and *n* folds, and a depth range with 1 ≤ min ≤ max.

## Lending policy
The 75% / 50% cut-offs are only the default. A lender can apply its own risk appetite to the same trained model, without retraining:
```java
CreditScorer cautious = scorer.withThresholds(0.85, 0.6); // approve from 85%, refer from 60%
CreditScorer noReferrals = scorer.withThresholds(0.7, 0.7); // approve or decline, nothing referred
```
A repay chance exactly at a cut-off gets the higher outcome. Cut-offs must satisfy 0 ≤ refer ≤ approve ≤ 1; anything else (including `NaN`) is refused with an `IllegalArgumentException`. `approveAt()` and `referAt()` report the policy a scorer is using, and the original scorer is never changed.

To see what a policy does before using it, run it over applicants whose outcome is known:
```java
Map<CreditScorer.Outcome, CreditScorer.Band> report = cautious.policyReport(pastApplicants);
report.get(CreditScorer.Outcome.APPROVE).share();      // share of applicants approved
report.get(CreditScorer.Outcome.APPROVE).repaidRate(); // how many of those really repaid
```
Every outcome appears in the report, in approve, refer, decline order; a band nobody falls into has 0 applicants and a `NaN` repayment rate. `policyReport` and `accuracy` refuse an empty list.

Lenders don't just care how many approved borrowers repay but how much money the policy makes, and loans differ a lot in size. `profitableCutOff` tries every repay chance the model gives as the approve cut-off and returns the one with the highest total profit on applicants whose outcome is known:
```java
// earn 20% of the loan when it's repaid, lose 60% of it when it defaults
CreditScorer.ProfitCutOff best = scorer.profitableCutOff(pastApplicants, 0.2, 0.6);
CreditScorer tuned = scorer.withThresholds(best.approveAt(), Math.min(best.approveAt(), scorer.referAt()));
```
Each repaid loan adds margin × loan amount and each default subtracts loss given default × loan amount. The result also gives the profit, how many it approves and `breakEven()`, the repay chance at which a loan breaks even on those terms (loss / (margin + loss), 75% here); on the demo test set the best cut-off is 78.2%, a little above break-even, approving 51.1% of applicants. On a tie the higher cut-off wins. A negative profit means every cut-off loses money on that data. It refuses an empty list, a margin that isn't positive and a loss given default outside (0, 1].

## What would change the decision
The rules explain why an applicant was declined or referred; `improvements` tells them what they could do about it. For each applicant detail it finds the closest value that would reach the target outcome (approval unless another is given) when only that detail changes:
```java
for (CreditScorer.Change c : scorer.improvements(applicant)) {
    System.out.println(c.describe()); // "loan amount of 13,695 instead of 14,000 (repay chance 78%, APPROVE)"
}
scorer.improvements(applicant, CreditScorer.Outcome.REFER); // what would at least get a human to look at it
```
The candidates are the values just either side of each cut-off the tree uses, rounded to whole pounds, whole missed payments, tenths of a year and hundredths of debt-to-income; the loan / income cut-offs are turned back into a loan amount or an income. Each suggested value is checked by scoring the changed application, so it really gets that outcome, and changes that would make an invalid application (a negative loan, say) are skipped. A detail that cannot reach the target on its own is left out, so the list can be empty, and it always is for an applicant who already gets the target or better.

## Save and load
Training (with cross-validation) only needs to happen once. A trained scorer, including its cut-offs, can be saved to a plain text file and loaded later:
```java
scorer.save(Path.of("credit-model.txt"));
CreditScorer same = CreditScorer.load(Path.of("credit-model.txt"));
```
The loaded scorer gives the same repay chances, outcomes, explanations and feature importances as the one that was saved. Loading refuses, with an `IOException` naming the line at fault, a file that is truncated, has extra content, contains invalid numbers (a repay chance outside 0–1, a split deeper than the tree's maximum depth), or was trained on different applicant details.

## Real loan data
The demo trains on synthetic applicants, but `ApplicantCsv` reads a loan book from a CSV file so the same scorer can be trained and checked on real outcomes:
```csv
annual_income,debt_to_income,credit_history_years,missed_payments,loan_amount,repaid
52000,0.18,9.5,0,8000,true
24000,0.55,2,3,15000,false
```
```java
List<Applicant> book = ApplicantCsv.read(Path.of("loans.csv"));
CreditScorer scorer = CreditScorer.train(book, CrossValidation.chooseDepth(book, 5, 1, 7).bestDepth());
ApplicantCsv.write(Path.of("synthetic.csv"), SyntheticApplicants.generate(1_000, 1)); // or export data to inspect
```
Columns are matched by name (ignoring case and surrounding spaces), so their order doesn't matter; `repaid` is `true`/`false` or `1`/`0`, and blank lines are skipped. A file with a missing, unknown or repeated column, a row with the wrong number of values, a value that isn't a number, a fractional number of missed payments, or an applicant that fails the input validation above is refused with an `IOException` naming the line, so a bad row is never trained on. Fields can be wrapped in double quotes, as spreadsheet tools often export them (`"52000","0.18",...`), with `""` for a quote inside one; a missing closing quote or a stray quote is refused with the line. Amounts must still be plain numbers: `"52,000"` is refused with a hint to remove the thousands separators rather than guessed at, since in some locales the comma is the decimal point.

New applications don't have an outcome yet. `ApplicantCsv.readApplications` reads the same format with the `repaid` column left out (if it is there it is read as usual; if not, every `repaid` is `false` and means nothing, so don't train or evaluate on them), with the same validation and line numbers. `ApplicantCsv.writeDecisions` scores each one and writes its details followed by `outcome`, `repay_chance` (0 to 1) and `reasons`, joined with "; ":
```java
List<Applicant> applications = ApplicantCsv.readApplications(Path.of("applications.csv"));
ApplicantCsv.writeDecisions(Path.of("decisions.csv"), scorer, applications);
```
```csv
annual_income,debt_to_income,credit_history_years,missed_payments,loan_amount,outcome,repay_chance,reasons
29966,0.14,11.9,0,14200,APPROVE,0.8648648648648649,"missed payments is at most 1.50 (applicant: 0); loan / income is above 0.4484 (applicant: 0.47); debt-to-income is at most 0.245 (applicant: 0.14); annual income is above 27,512.5 (applicant: 29,966)"
```
The reasons are always quoted, since they contain thousands separators, so spreadsheet tools and the reader above keep them in one column.

## Run
```bash
mvn -q compile exec:java
```
Prints the cross-validation Brier score for each depth, test accuracy against a simple baseline, ROC AUC, Gini and KS, the Brier score and skill, a calibration table, the population stability index between training and unseen applicants, the learned rules, how many are left after light pruning, the feature-importance ranking and the permutation importance on unseen applicants, how the default and a cautious policy split the test applicants, the most profitable approve cut-off, and three example decisions with reasons and, when not approved, what would change the decision.

## Test
```bash
mvn test
```

## Licence
MIT. See [LICENSE](LICENSE).
