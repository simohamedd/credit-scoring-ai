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

class ApplicantCsvTest {

    private static final String HEADER = "annual_income,debt_to_income,credit_history_years,missed_payments,loan_amount,repaid\n";

    @Test
    void writtenApplicantsReadBackTheSame(@TempDir Path dir) throws IOException {
        List<Applicant> applicants = SyntheticApplicants.generate(500, 3);
        Path file = dir.resolve("loans.csv");
        ApplicantCsv.write(file, applicants);
        assertEquals(applicants, ApplicantCsv.read(file));
        assertTrue(Files.readString(file).startsWith(HEADER));
    }

    @Test
    void columnsCanComeInAnyOrderAndBlankLinesAreSkipped(@TempDir Path dir) throws IOException {
        Path file = dir.resolve("loans.csv");
        Files.writeString(file, "Repaid, loan_amount ,missed_payments,credit_history_years,debt_to_income,annual_income\n"
                + "1,8000,0,9.5,0.18,52000\n"
                + "\n"
                + "FALSE,15000,3,2,0.55,24000\n");
        assertEquals(List.of(new Applicant(52_000, 0.18, 9.5, 0, 8_000, true),
                new Applicant(24_000, 0.55, 2, 3, 15_000, false)), ApplicantCsv.read(file));
    }

    @Test
    void aScorerTrainedFromAFileMatchesOneTrainedInMemory(@TempDir Path dir) throws IOException {
        List<Applicant> applicants = SyntheticApplicants.generate(2_000, 8);
        Path file = dir.resolve("loans.csv");
        ApplicantCsv.write(file, applicants);
        CreditScorer fromFile = CreditScorer.train(ApplicantCsv.read(file), 4);
        CreditScorer inMemory = CreditScorer.train(applicants, 4);
        assertEquals(inMemory.tree().describe(), fromFile.tree().describe());
    }

    @Test
    void badFilesNameTheLineAtFault(@TempDir Path dir) throws IOException {
        assertRefused(dir, "", "line 1", "empty");
        assertRefused(dir, "annual_income,debt_to_income,credit_history_years,missed_payments,loan_amount\n", "line 1",
                "missing column \"repaid\"");
        assertRefused(dir, HEADER.replace("repaid", "defaulted"), "line 1", "unknown column \"defaulted\"");
        assertRefused(dir, HEADER.replace("loan_amount", "repaid"), "line 1", "appears twice");
        assertRefused(dir, HEADER + "52000,0.18,9,0,8000,true\n52000,0.18,9,0,8000\n", "line 3", "expected 6 values but found 5");
        assertRefused(dir, HEADER + "52k,0.18,9,0,8000,true\n", "line 2", "annual_income must be a number, got \"52k\"");
        assertRefused(dir, HEADER + "52000,NaN,9,0,8000,true\n", "line 2", "debt_to_income must be a number");
        assertRefused(dir, HEADER + "52000,0.18,9,1.5,8000,true\n", "line 2", "missed_payments must be a whole number");
        assertRefused(dir, HEADER + "52000,0.18,9,0,8000,yes\n", "line 2", "repaid must be true, false, 1 or 0");
        assertRefused(dir, HEADER + "52000,0.18,9,0,-100,true\n", "line 2", "Loan amount cannot be negative");
        assertRefused(dir, HEADER + "\n52000,1.4,9,0,8000,true\n", "line 3", "Debt-to-income must be between 0 and 1");
    }

    @Test
    void quotedFieldsFromSpreadsheetExportsAreRead(@TempDir Path dir) throws IOException {
        Path file = dir.resolve("loans.csv");
        Files.writeString(file, "\"annual_income\",\"debt_to_income\",\"credit_history_years\",\"missed_payments\",\"loan_amount\",\"repaid\"\n"
                + "\"52000\",\"0.18\",\"9.5\",\"0\",\"8000\",\"TRUE\"\n"
                + "24000, \"0.55\" ,2,3,\"15000\",false\n");
        assertEquals(List.of(new Applicant(52_000, 0.18, 9.5, 0, 8_000, true),
                new Applicant(24_000, 0.55, 2, 3, 15_000, false)), ApplicantCsv.read(file));
    }

    @Test
    void splitsFieldsLikeStandardCsv() throws IOException {
        assertEquals(List.of("a", "b,c", "", "say \"hi\""),
                List.of(ApplicantCsv.fields("a,\"b,c\",,\"say \"\"hi\"\"\"", 1)));
        assertEquals(List.of("1", "", ""), List.of(ApplicantCsv.fields("1,,", 1)));
        assertEquals(List.of(""), List.of(ApplicantCsv.fields("", 1)));
    }

    @Test
    void badQuotingAndThousandsSeparatorsAreExplained(@TempDir Path dir) throws IOException {
        assertRefused(dir, HEADER + "\"52,000\",0.18,9,0,8000,true\n", "line 2",
                "annual_income must be a number, got \"52,000\" (remove the thousands separators)");
        assertRefused(dir, HEADER + "52000,0.18,9,0,\"8000,true\n", "line 2", "missing its closing quote");
        assertRefused(dir, HEADER + "52000,0.18,9,0,\"8000\"x,true\n", "line 2", "unexpected text after the quoted value");
        assertRefused(dir, HEADER + "52000,0.18,9,0,80\"00,true\n", "line 2", "stray quote");
        // Without quotes, a thousands separator still splits the value, so the row has too many values.
        assertRefused(dir, HEADER + "52,000,0.18,9,0,8000,true\n", "line 2", "expected 6 values but found 7");
    }

    @Test
    void aHeaderWithNoRowsIsAnEmptyLoanBook(@TempDir Path dir) throws IOException {
        Path file = dir.resolve("loans.csv");
        Files.writeString(file, HEADER);
        assertTrue(ApplicantCsv.read(file).isEmpty());
    }

    private static void assertRefused(Path dir, String content, String line, String reason) throws IOException {
        Path file = dir.resolve("bad.csv");
        Files.writeString(file, content);
        IOException e = assertThrows(IOException.class, () -> ApplicantCsv.read(file));
        assertTrue(e.getMessage().contains(line) && e.getMessage().contains(reason), e.getMessage());
    }
}
