package com.simo.credit;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Reads and writes past applicants as CSV, so the scorer can be trained and checked on a real loan book.
 * The first line names the columns, in any order:
 * {@code annual_income,debt_to_income,credit_history_years,missed_payments,loan_amount,repaid}.
 */
public final class ApplicantCsv {

    /** Column names, in the order {@link #write} uses. */
    public static final String[] COLUMNS = {
        "annual_income", "debt_to_income", "credit_history_years", "missed_payments", "loan_amount", "repaid"
    };

    private static final int REPAID = 5;

    private ApplicantCsv() {
    }

    /**
     * Reads every applicant in the file. Blank lines are skipped. A missing or unknown column, a row with
     * the wrong number of fields, a value that isn't a number, a fractional number of missed payments,
     * a repaid value other than true/false/1/0, or an applicant {@link Applicant} would refuse is reported
     * as an {@link IOException} naming the line.
     */
    public static List<Applicant> read(Path file) throws IOException {
        return read(file, true);
    }

    /**
     * Reads new applications to score, whose outcome isn't known yet. The same as {@link #read}, except that
     * the {@code repaid} column may be left out; when it is, every applicant's {@code repaid} is {@code false}
     * and means nothing, so don't train or evaluate on them.
     */
    public static List<Applicant> readApplications(Path file) throws IOException {
        return read(file, false);
    }

    private static List<Applicant> read(Path file, boolean needOutcome) throws IOException {
        try (BufferedReader in = Files.newBufferedReader(file, StandardCharsets.UTF_8)) {
            String header = in.readLine();
            if (header == null) throw error(1, "file is empty, expected a header line");
            int[] index = columnIndexes(header, needOutcome);
            int width = (int) Arrays.stream(index).filter(i -> i >= 0).count();
            List<Applicant> out = new ArrayList<>();
            int lineNo = 1;
            for (String line; (line = in.readLine()) != null; ) {
                lineNo++;
                if (line.isBlank()) continue;
                out.add(parse(line, index, width, lineNo));
            }
            return out;
        }
    }

    /** Columns {@link #writeDecisions} adds after the applicant details. */
    public static final String[] DECISION_COLUMNS = {"outcome", "repay_chance", "reasons"};

    /**
     * Scores each applicant and writes one row per applicant: the applicant details (without {@code repaid}),
     * then the outcome, the repay chance (0 to 1) and the reasons, joined with "; ". The reasons contain
     * commas ("annual income is above 25,500"), so they are always quoted, which {@link #fields} and
     * spreadsheet tools read back as one value.
     */
    public static void writeDecisions(Path file, CreditScorer scorer, List<Applicant> applicants) throws IOException {
        try (BufferedWriter out = Files.newBufferedWriter(file, StandardCharsets.UTF_8)) {
            out.write(String.join(",", Arrays.copyOf(COLUMNS, COLUMNS.length - 1)) + "," + String.join(",", DECISION_COLUMNS));
            out.write('\n');
            for (Applicant a : applicants) {
                CreditScorer.Result r = scorer.assess(a);
                out.write(num(a.annualIncome()) + "," + num(a.debtToIncome()) + "," + num(a.creditHistoryYears()) + ","
                        + a.missedPayments() + "," + num(a.loanAmount()) + "," + r.outcome() + "," + r.repayChance() + ","
                        + quote(String.join("; ", r.reasons())));
                out.write('\n');
            }
        }
    }

    /** Wraps a value in double quotes, doubling any quote inside it. */
    static String quote(String value) {
        return '"' + value.replace("\"", "\"\"") + '"';
    }

    /** Writes the applicants with a header line, in the column order of {@link #COLUMNS}. */
    public static void write(Path file, List<Applicant> applicants) throws IOException {
        try (BufferedWriter out = Files.newBufferedWriter(file, StandardCharsets.UTF_8)) {
            out.write(String.join(",", COLUMNS));
            out.write('\n');
            for (Applicant a : applicants) {
                out.write(num(a.annualIncome()) + "," + num(a.debtToIncome()) + "," + num(a.creditHistoryYears()) + ","
                        + a.missedPayments() + "," + num(a.loanAmount()) + "," + a.repaid());
                out.write('\n');
            }
        }
    }

    /** For each entry of {@link #COLUMNS}, the position of that column in the file. */
    private static int[] columnIndexes(String header, boolean needOutcome) throws IOException {
        String[] names = fields(header.replace("﻿", ""), 1);
        int[] index = new int[COLUMNS.length];
        Arrays.fill(index, -1);
        for (int i = 0; i < names.length; i++) {
            String name = names[i].trim().toLowerCase();
            int c = Arrays.asList(COLUMNS).indexOf(name);
            if (c < 0) throw error(1, "unknown column \"" + names[i].trim() + "\", expected " + String.join(",", COLUMNS));
            if (index[c] >= 0) throw error(1, "column \"" + name + "\" appears twice");
            index[c] = i;
        }
        for (int c = 0; c < COLUMNS.length; c++)
            if (index[c] < 0 && (needOutcome || c != REPAID)) throw error(1, "missing column \"" + COLUMNS[c] + "\"");
        return index;
    }

    private static Applicant parse(String line, int[] index, int width, int lineNo) throws IOException {
        String[] f = fields(line, lineNo);
        if (f.length != width)
            throw error(lineNo, "expected " + width + " values but found " + f.length);
        double income = number(f[index[0]], COLUMNS[0], lineNo);
        double dti = number(f[index[1]], COLUMNS[1], lineNo);
        double history = number(f[index[2]], COLUMNS[2], lineNo);
        double missed = number(f[index[3]], COLUMNS[3], lineNo);
        if (missed != Math.rint(missed) || Math.abs(missed) > Integer.MAX_VALUE)
            throw error(lineNo, "missed_payments must be a whole number, got \"" + f[index[3]].trim() + "\"");
        double loan = number(f[index[4]], COLUMNS[4], lineNo);
        boolean repaid = index[REPAID] >= 0 && repaid(f[index[REPAID]], lineNo);
        try {
            return new Applicant(income, dti, history, (int) missed, loan, repaid);
        } catch (IllegalArgumentException e) {
            throw error(lineNo, e.getMessage());
        }
    }

    /**
     * Splits one line into fields, following standard CSV quoting: a field may be wrapped in double quotes,
     * which lets it contain commas, and {@code ""} inside a quoted field stands for one quote.
     */
    static String[] fields(String line, int lineNo) throws IOException {
        List<String> out = new ArrayList<>();
        StringBuilder field = new StringBuilder();
        int i = 0;
        while (true) {
            while (i < line.length() && line.charAt(i) == ' ') i++;
            if (i < line.length() && line.charAt(i) == '"') {
                field.setLength(0);
                i++;
                while (true) {
                    if (i >= line.length()) throw error(lineNo, "a quoted value is missing its closing quote");
                    char c = line.charAt(i++);
                    if (c != '"') field.append(c);
                    else if (i < line.length() && line.charAt(i) == '"') field.append(line.charAt(i++));
                    else break;
                }
                while (i < line.length() && line.charAt(i) == ' ') i++;
                if (i < line.length() && line.charAt(i) != ',')
                    throw error(lineNo, "unexpected text after the quoted value \"" + field + "\"");
                out.add(field.toString());
            } else {
                int comma = line.indexOf(',', i);
                int end = comma < 0 ? line.length() : comma;
                String raw = line.substring(i, end);
                if (raw.indexOf('"') >= 0) throw error(lineNo, "stray quote in \"" + raw.trim() + "\"; wrap the whole value in quotes");
                out.add(raw);
                i = end;
            }
            if (i >= line.length()) return out.toArray(new String[0]);
            i++; // the comma
        }
    }

    private static double number(String raw, String column, int lineNo) throws IOException {
        String s = raw.trim();
        try {
            double v = Double.parseDouble(s);
            if (Double.isFinite(v)) return v;
        } catch (NumberFormatException ignored) {
            // reported below
        }
        String hint = s.matches("-?[0-9]{1,3}(,[0-9]{3})+(\\.[0-9]+)?") ? " (remove the thousands separators)" : "";
        throw error(lineNo, column + " must be a number, got \"" + s + "\"" + hint);
    }

    private static boolean repaid(String raw, int lineNo) throws IOException {
        return switch (raw.trim().toLowerCase()) {
            case "true", "1" -> true;
            case "false", "0" -> false;
            default -> throw error(lineNo, "repaid must be true, false, 1 or 0, got \"" + raw.trim() + "\"");
        };
    }

    /** Whole numbers without a trailing ".0", everything else in full precision. */
    private static String num(double v) {
        return v == Math.rint(v) && Math.abs(v) < 1e15 ? String.valueOf((long) v) : String.valueOf(v);
    }

    private static IOException error(int line, String message) {
        return new IOException("Invalid applicant file at line " + line + ": " + message);
    }
}
