package com.simo.credit;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class DecisionCsvTest {

    private static final String DETAILS = "annual_income,debt_to_income,credit_history_years,missed_payments,loan_amount";
    private static final CreditScorer SCORER = CreditScorer.train(SyntheticApplicants.generate(3_000, 5), 4);

    @Test
    void applicationsCanLeaveOutTheOutcome(@TempDir Path dir) throws IOException {
        Path file = dir.resolve("new.csv");
        Files.writeString(file, " loan_amount,missed_payments,credit_history_years,debt_to_income,annual_income\n"
                + "8000,0,9.5,0.18,52000\n"
                + "\n"
                + "\"15000\",3,2,0.55,24000\n");
        assertEquals(List.of(new Applicant(52_000, 0.18, 9.5, 0, 8_000, false),
                new Applicant(24_000, 0.55, 2, 3, 15_000, false)), ApplicantCsv.readApplications(file));
    }

    @Test
    void applicationsWithAnOutcomeColumnStillReadIt(@TempDir Path dir) throws IOException {
        List<Applicant> applicants = SyntheticApplicants.generate(200, 4);
        Path file = dir.resolve("loans.csv");
        ApplicantCsv.write(file, applicants);
        assertEquals(applicants, ApplicantCsv.readApplications(file));
    }

    @Test
    void theLoanBookStillNeedsTheOutcome(@TempDir Path dir) throws IOException {
        Path file = dir.resolve("new.csv");
        Files.writeString(file, DETAILS + "\n52000,0.18,9,0,8000\n");
        IOException e = assertThrows(IOException.class, () -> ApplicantCsv.read(file));
        assertTrue(e.getMessage().contains("missing column \"repaid\""), e.getMessage());
    }

    @Test
    void badApplicationsNameTheLineAtFault(@TempDir Path dir) throws IOException {
        Path file = dir.resolve("new.csv");
        Files.writeString(file, DETAILS + "\n52000,0.18,9,0,8000\n52000,0.18,9,0,8000,true\n");
        IOException e = assertThrows(IOException.class, () -> ApplicantCsv.readApplications(file));
        assertTrue(e.getMessage().contains("line 3") && e.getMessage().contains("expected 5 values but found 6"), e.getMessage());

        Files.writeString(file, DETAILS + "\n0,0.18,9,0,8000\n");
        e = assertThrows(IOException.class, () -> ApplicantCsv.readApplications(file));
        assertTrue(e.getMessage().contains("line 2") && e.getMessage().contains("Annual income"), e.getMessage());

        Files.writeString(file, DETAILS.replace(",loan_amount", "") + "\n52000,0.18,9,0\n");
        e = assertThrows(IOException.class, () -> ApplicantCsv.readApplications(file));
        assertTrue(e.getMessage().contains("missing column \"loan_amount\""), e.getMessage());
    }

    @Test
    void decisionsMatchAssessingEachApplicant(@TempDir Path dir) throws IOException {
        List<Applicant> applicants = SyntheticApplicants.generate(300, 9);
        Path file = dir.resolve("decisions.csv");
        ApplicantCsv.writeDecisions(file, SCORER, applicants);
        List<String> lines = Files.readAllLines(file);
        assertEquals(DETAILS + ",outcome,repay_chance,reasons", lines.get(0));
        assertEquals(applicants.size() + 1, lines.size());
        boolean sawComma = false;
        for (int i = 0; i < applicants.size(); i++) {
            Applicant a = applicants.get(i);
            CreditScorer.Result r = SCORER.assess(a);
            String[] f = ApplicantCsv.fields(lines.get(i + 1), i + 2);
            assertEquals(8, f.length, lines.get(i + 1));
            assertEquals(a.annualIncome(), Double.parseDouble(f[0]), 0);
            assertEquals(a.debtToIncome(), Double.parseDouble(f[1]), 0);
            assertEquals(a.creditHistoryYears(), Double.parseDouble(f[2]), 0);
            assertEquals(a.missedPayments(), Integer.parseInt(f[3]));
            assertEquals(a.loanAmount(), Double.parseDouble(f[4]), 0);
            assertEquals(r.outcome().name(), f[5]);
            assertEquals(r.repayChance(), Double.parseDouble(f[6]), 0);
            assertEquals(String.join("; ", r.reasons()), f[7]);
            sawComma |= f[7].contains(",");
        }
        assertTrue(sawComma, "expected some reasons with a thousands separator");
    }

    @Test
    void decisionsCanBeReadBackAsApplications(@TempDir Path dir) throws IOException {
        // The decisions file has extra columns, so it is not an applications file; this checks the details
        // columns survive a round trip once the decision columns are dropped.
        List<Applicant> applicants = SyntheticApplicants.generate(50, 2);
        Path decisions = dir.resolve("decisions.csv");
        ApplicantCsv.writeDecisions(decisions, SCORER, applicants);
        StringBuilder details = new StringBuilder();
        for (String line : Files.readAllLines(decisions)) {
            String[] f = ApplicantCsv.fields(line, 1);
            details.append(String.join(",", List.of(f).subList(0, 5))).append('\n');
        }
        Path back = dir.resolve("back.csv");
        Files.writeString(back, details);
        List<Applicant> read = ApplicantCsv.readApplications(back);
        for (int i = 0; i < applicants.size(); i++)
            assertEquals(SCORER.assess(applicants.get(i)), SCORER.assess(read.get(i)));
    }

    @Test
    void quotesDoubleInnerQuotes() {
        assertEquals("\"a, \"\"b\"\"\"", ApplicantCsv.quote("a, \"b\""));
    }
}
