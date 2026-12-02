// Export only mapped entry addresses, with explicit failures and build identity.
// @category IFCE

import java.io.BufferedWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.List;
import java.util.HashSet;
import java.util.Set;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import ghidra.app.decompiler.DecompInterface;
import ghidra.app.decompiler.DecompileResults;
import ghidra.app.util.headless.HeadlessScript;
import ghidra.framework.Application;
import ghidra.program.model.address.Address;
import ghidra.program.model.listing.Function;

public class ExportMappedFunctions extends HeadlessScript {
    private String digest(Path path) throws Exception {
        MessageDigest hasher = MessageDigest.getInstance("SHA-256");
        try (var input = Files.newInputStream(path)) {
            byte[] buffer = new byte[1024 * 1024];
            int count;
            while ((count = input.read(buffer)) != -1) {
                hasher.update(buffer, 0, count);
            }
        }
        return HexFormat.of().formatHex(hasher.digest());
    }

    @Override
    public void run() throws Exception {
        String[] args = getScriptArgs();
        if (args.length != 7) {
            throw new IllegalArgumentException(
                "Expected manifest entries output report limit timeoutSeconds seedingReport");
        }
        if (analysisTimeoutOccurred()) {
            throw new IllegalStateException("Automatic analysis timed out; export aborted");
        }
        JsonObject manifest;
        try (var reader = Files.newBufferedReader(Path.of(args[0]))) {
            manifest = JsonParser.parseReader(reader).getAsJsonObject();
        }
        String binaryId = manifest.get("binary_id").getAsString();
        String inputHash = manifest.get("analysis_input_sha256").getAsString();
        if (!inputHash.equalsIgnoreCase(currentProgram.getExecutableSHA256())) {
            throw new IllegalStateException("Imported ELF does not match transfer manifest");
        }
        JsonObject seeding = JsonParser.parseString(Files.readString(Path.of(args[6]))).getAsJsonObject();
        if (!seeding.get("complete").getAsBoolean() || !seeding.get("function_seeding").getAsBoolean() ||
                !inputHash.equals(seeding.get("analysis_input_sha256").getAsString()) ||
                !manifest.get("function_boundaries_sha256").getAsString().equals(
                    seeding.get("function_boundaries_sha256").getAsString())) {
            throw new IllegalStateException("Missing or mismatched ground-truth function seeding");
        }
        Path seedResults = Path.of(args[6]).resolveSibling("seeding-results.jsonl");
        if (!digest(seedResults).equals(seeding.get("results_sha256").getAsString())) {
            throw new IllegalStateException("Seeding results checksum mismatch");
        }
        Set<Long> failedSeeds = new HashSet<>();
        for (String line : Files.readAllLines(seedResults)) {
            JsonObject result = JsonParser.parseString(line).getAsJsonObject();
            if (!"success".equals(result.get("status").getAsString())) {
                failedSeeds.add(Long.parseUnsignedLong(result.get("entry_address").getAsString().replaceFirst("^0x", ""), 16));
            }
        }
        List<String> entries = new ArrayList<>();
        for (String line : Files.readAllLines(Path.of(args[1]), StandardCharsets.UTF_8)) {
            if (!line.isBlank()) {
                entries.add(line.strip());
            }
        }
        int limit = Integer.parseInt(args[4]);
        int timeout = Integer.parseInt(args[5]);
        if (limit < 0 || timeout < 1 || entries.isEmpty()) {
            throw new IllegalArgumentException("Invalid limit, timeout, or empty entry list");
        }
        int attempted = limit == 0 ? entries.size() : Math.min(limit, entries.size());
        int successful = 0;
        JsonObject counts = new JsonObject();
        DecompInterface decompiler = new DecompInterface();
        try {
            if (!decompiler.openProgram(currentProgram)) {
                throw new IllegalStateException(decompiler.getLastMessage());
            }
            try (BufferedWriter writer = Files.newBufferedWriter(
                    Path.of(args[2]), StandardCharsets.UTF_8,
                    StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
                for (int i = 0; i < attempted; i++) {
                    monitor.checkCancelled();
                    // Spread smoke-test addresses across the complete mapping.
                    String entry = entries.get((int) ((long) i * entries.size() / attempted));
                    long offset = Long.parseUnsignedLong(entry.replaceFirst("^0x", ""), 16);
                    Address address = toAddr(offset);
                    Function function = currentProgram.getFunctionManager().getFunctionAt(address);
                    JsonObject row = new JsonObject();
                    row.addProperty("binary_id", binaryId);
                    row.addProperty("analysis_input_sha256", inputHash);
                    row.addProperty("entry_address", "0x" + Long.toUnsignedString(offset, 16));
                    String status;
                    if (failedSeeds.contains(offset)) {
                        status = "function_seeding_failed";
                    } else if (function == null) {
                        status = "missing_function";
                    } else if (function.isThunk() || function.isExternal()) {
                        status = "thunk";
                    } else {
                        DecompileResults result = decompiler.decompileFunction(function, timeout, monitor);
                        if (result.decompileCompleted() && result.getDecompiledFunction() != null
                                && !result.getDecompiledFunction().getC().isBlank()) {
                            status = "success";
                            successful++;
                            row.addProperty("decompilation", result.getDecompiledFunction().getC());
                        } else {
                            status = "decompilation_failed";
                            row.addProperty("error", result.getErrorMessage());
                        }
                    }
                    row.addProperty("status", status);
                    counts.addProperty(status, counts.has(status) ? counts.get(status).getAsInt() + 1 : 1);
                    writer.write(row.toString());
                    writer.newLine();
                    writer.flush();
                    if ((i + 1) % 100 == 0) {
                        println("IFCE: attempted " + (i + 1) + "/" + attempted + ", successful " + successful);
                    }
                }
            }
        } finally {
            decompiler.dispose();
        }
        JsonObject report = new JsonObject();
        report.addProperty("complete", true);
        report.addProperty("function_seeding", true);
        report.add("seeding", seeding);
        report.addProperty("binary_id", binaryId);
        report.addProperty("analysis_input_sha256", inputHash);
        report.addProperty("output_sha256", digest(Path.of(args[2])));
        report.addProperty("ghidra_version", Application.getApplicationVersion());
        report.addProperty("language_id", currentProgram.getLanguageID().toString());
        report.addProperty("image_base", currentProgram.getImageBase().toString());
        report.addProperty("mapped_entries", entries.size());
        report.addProperty("attempted", attempted);
        report.addProperty("successful", successful);
        report.addProperty("limit", limit);
        report.addProperty("timeout_seconds", timeout);
        report.add("statuses", counts);
        Files.writeString(Path.of(args[3]), report.toString() + "\n", StandardCharsets.UTF_8,
            StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE);
        println("IFCE: completed export, successful " + successful + "/" + attempted);
    }
}
