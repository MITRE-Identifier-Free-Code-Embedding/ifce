#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The MITRE Corporation
set -euo pipefail

bundle=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
mode=${1:-analyze}
run_name=${2:-smoke}
limit=${3:-100}
python_bin=${PYTHON:-python3}
: "${GHIDRA_HOME:?Set GHIDRA_HOME to the extracted Ghidra installation}"
if [[ ! "$mode" =~ ^(analyze|export)$ || ! "$run_name" =~ ^[A-Za-z0-9._-]+$ || "$run_name" == . || "$run_name" == .. || ! "$limit" =~ ^[0-9]+$ ]]; then
    echo 'Usage: bash scripts/run_ghidra.sh analyze|export RUN_NAME LIMIT (0 = all)' >&2
    exit 2
fi
"$python_bin" "$bundle/scripts/dataset_tools.py" verify "$bundle"
project_dir="$bundle/work/projects"
run_dir="$bundle/work/runs/$run_name"
if [[ -e "$run_dir" ]]; then
    echo "Run directory exists; choose a new run name: $run_dir" >&2
    exit 2
fi
mkdir -p -- "$project_dir" "$run_dir"
prescripts=(-preScript DisableDebugInfo.java "$bundle/manifest.json")
if [[ "$mode" == analyze ]]; then
    prescripts+=(-preScript SeedMappedFunctions.java "$bundle/manifest.json" \
        "$bundle/input/function-boundaries.jsonl" "$bundle/work/seeding-results.jsonl" \
        "$bundle/work/seeding-report.json")
    if [[ -e "$project_dir/kernel.gpr" ]]; then
        echo 'Project already exists; use export after successful analysis or a fresh bundle for new analysis.' >&2
        exit 2
    fi
    action=(-import "$bundle/input/vmlinux.stripped")
else
    if [[ ! -f "$bundle/work/analysis-complete.json" ]]; then
        echo 'A successful analyze run is required before export.' >&2
        exit 2
    fi
    "$python_bin" - "$bundle/work/analysis-complete.json" <<'PYTHON'
import json, sys
if json.load(open(sys.argv[1])).get("function_seeding") is not True:
    raise SystemExit("Project lacks ground-truth seeding; analyze a freshly extracted bundle.")
PYTHON
    action=(-process vmlinux.stripped -noanalysis)
fi
"$GHIDRA_HOME/support/analyzeHeadless" "$project_dir" kernel \
    "${action[@]}" \
    -max-cpu "${GHIDRA_CPUS:-4}" \
    -scriptPath "$bundle/scripts" \
    "${prescripts[@]}" \
    -postScript ExportMappedFunctions.java \
        "$bundle/manifest.json" "$bundle/input/entrypoints.txt" \
        "$run_dir/decompiled.jsonl" "$run_dir/export-report.json" \
        "$limit" "${GHIDRA_FUNCTION_TIMEOUT:-60}" "$bundle/work/seeding-report.json" \
    -log "$run_dir/ghidra.log" -scriptlog "$run_dir/scripts.log"

# Some headless script failures do not produce a nonzero launcher exit status.
"$python_bin" - "$run_dir/export-report.json" <<'PY'
import json
import sys
from pathlib import Path
report = json.loads(Path(sys.argv[1]).read_text())
if not report.get('complete') or report.get('successful', 0) < 1 or report.get('function_seeding') is not True:
    raise SystemExit('No successful completed export; inspect Ghidra and script logs')
print(json.dumps(report, indent=2))
PY
if [[ "$mode" == analyze ]]; then
    cp -- "$run_dir/export-report.json" "$bundle/work/analysis-complete.json"
fi
