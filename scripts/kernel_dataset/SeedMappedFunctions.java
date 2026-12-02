// Define mapped functions from ground-truth machine-code ranges before analysis.
// @category IFCE

import java.io.BufferedWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.security.MessageDigest;
import java.util.HexFormat;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import ghidra.app.cmd.disassemble.DisassembleCommand;
import ghidra.app.util.headless.HeadlessScript;
import ghidra.program.model.address.Address;
import ghidra.program.model.address.AddressSet;
import ghidra.program.model.listing.Function;
import ghidra.program.model.symbol.SourceType;

public class SeedMappedFunctions extends HeadlessScript {
    private Address address(String text) {
        return toAddr(Long.parseUnsignedLong(text.replaceFirst("^0x", ""), 16));
    }

    private String digest(Path path) throws Exception {
        try (var stream = Files.newInputStream(path)) {
            return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(stream.readAllBytes()));
        }
    }

    @Override
    public void run() throws Exception {
        try {
            String[] args = getScriptArgs();
            if (args.length != 4) {
                throw new IllegalArgumentException("Expected manifest boundaries results report");
            }
            JsonObject manifest = JsonParser.parseString(Files.readString(Path.of(args[0]))).getAsJsonObject();
            String inputHash = manifest.get("analysis_input_sha256").getAsString();
            if (!inputHash.equalsIgnoreCase(currentProgram.getExecutableSHA256()) ||
                    !digest(Path.of(args[1])).equals(manifest.get("function_boundaries_sha256").getAsString())) {
                throw new IllegalStateException("ELF or function-boundary identity mismatch");
            }
            int attempted = 0;
            int successful = 0;
            try (var reader = Files.newBufferedReader(Path.of(args[1]));
                    BufferedWriter writer = Files.newBufferedWriter(Path.of(args[2]), StandardCharsets.UTF_8,
                        StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
                String line;
                while ((line = reader.readLine()) != null) {
                    monitor.checkCancelled();
                    if (line.isBlank()) continue;
                    JsonObject entry = JsonParser.parseString(line).getAsJsonObject();
                    Address start = address(entry.get("entry_address").getAsString());
                    JsonObject result = new JsonObject();
                    result.addProperty("entry_address", entry.get("entry_address").getAsString());
                    attempted++;
                    try {
                        AddressSet body = new AddressSet();
                        for (var element : entry.getAsJsonArray("address_ranges")) {
                            JsonObject range = element.getAsJsonObject();
                            Address low = address(range.get("start").getAsString());
                            // DWARF range ends are exclusive; Ghidra ranges are inclusive.
                            Address high = address(range.get("end").getAsString()).subtract(1);
                            body.add(low, high);
                        }
                        if (!body.contains(start) || !currentProgram.getMemory().getExecuteSet().contains(body)) {
                            throw new IllegalArgumentException("Function ranges must contain entry and executable memory only");
                        }
                        DisassembleCommand disassembly = new DisassembleCommand(start, body, true);
                        disassembly.enableCodeAnalysis(false);
                        disassembly.applyTo(currentProgram, monitor);
                        if (currentProgram.getListing().getInstructionAt(start) == null) {
                            throw new IllegalStateException("Cannot disassemble mapped entry");
                        }
                        Function function = getFunctionAt(start);
                        if (function == null) {
                            function = currentProgram.getFunctionManager().createFunction(null, start, body, SourceType.IMPORTED);
                        } else {
                            function.setBody(body);
                        }
                        if (function == null) throw new IllegalStateException("Cannot create mapped function");
                        result.addProperty("status", "success");
                        successful++;

                    } catch (Exception error) {
                        result.addProperty("status", "seeding_failed");
                        result.addProperty("error", error.toString());
                    }
                    writer.write(result.toString());
                    writer.newLine();
                    if (attempted % 1000 == 0) println("IFCE: seeded " + successful + "/" + attempted);
                }
            }
            if (attempted != manifest.get("mapped_functions").getAsInt() || successful == 0) {
                throw new IllegalStateException("Incomplete boundary input or no functions seeded");
            }
            JsonObject report = new JsonObject();
            report.addProperty("complete", true);
            report.addProperty("function_seeding", true);
            report.addProperty("results_sha256", digest(Path.of(args[2])));
            report.addProperty("analysis_input_sha256", inputHash);
            report.addProperty("function_boundaries_sha256", manifest.get("function_boundaries_sha256").getAsString());
            report.addProperty("attempted", attempted);
            report.addProperty("successful", successful);
            report.addProperty("failed", attempted - successful);
            Files.writeString(Path.of(args[3]), report.toString() + "\n", StandardCharsets.UTF_8,
                StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE);
        } catch (Exception error) {
            setHeadlessContinuationOption(HeadlessContinuationOption.ABORT);
            throw error;
        }
    }
}
