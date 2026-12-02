// Disable external DWARF import before automatic analysis.
// @category IFCE

import java.nio.file.Files;
import java.nio.file.Path;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import ghidra.app.plugin.core.analysis.DWARFAnalyzer;
import ghidra.app.util.headless.HeadlessScript;

public class DisableDebugInfo extends HeadlessScript {
    private void disableAnalyzer(String name) {
        setAnalysisOption(currentProgram, name, "false");
        if (!"false".equals(getCurrentAnalysisOptionsAndValues(currentProgram).get(name))) {
            throw new IllegalStateException("Unable to disable analyzer: " + name);
        }
    }

    @Override
    public void run() throws Exception {
        try {
            String[] args = getScriptArgs();
            if (args.length != 1) {
                throw new IllegalArgumentException("Expected manifest.json");
            }
            JsonObject manifest;
            try (var reader = Files.newBufferedReader(Path.of(args[0]))) {
                manifest = JsonParser.parseReader(reader).getAsJsonObject();
            }
            String expected = manifest.get("analysis_input_sha256").getAsString();
            if (!expected.equalsIgnoreCase(currentProgram.getExecutableSHA256())) {
                throw new IllegalStateException("Imported ELF does not match transfer manifest");
            }
            if (getCurrentAnalysisOptionsAndValues(currentProgram).containsKey("DWARF")) {
                disableAnalyzer("DWARF");
            } else if (new DWARFAnalyzer().canAnalyze(currentProgram)) {
                throw new IllegalStateException("Applicable DWARF analyzer has no analysis option");
            }
            String disabled = System.getenv("GHIDRA_DISABLE_ANALYZERS");
            if (disabled != null && !disabled.isBlank()) {
                for (String name : disabled.split(",")) {
                    disableAnalyzer(name.strip());
                }
            }
            println("IFCE: verified ELF and analysis options");
        } catch (Exception error) {
            setHeadlessContinuationOption(HeadlessContinuationOption.ABORT);
            throw error;
        }
    }
}
