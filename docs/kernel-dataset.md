# ARM32 Linux kernel dataset

The reference collection contains **1,795,238 source–decompilation pairs** from
**40 builds**. It covers ten upstream Linux release tags, v5.1 through v5.10.
Every release is built for 32-bit ARM with GCC 9 and Clang 11 at both performance
(`-O2`) and size (`-Os`) optimization. The
[build manifest](../scripts/kernel_dataset/broad-experiments.json) specifies the
matrix.

| Split | Pairs | Source-function families |
| --- | ---: | ---: |
| Train | 1,688,440 | 51,150 |
| Validation | 17,045 | 538 |
| Test | 89,753 | 2,702 |

## Build and extract function mappings

Run the workflow from the repository root in Bash 4.4 or newer. Install Docker,
Python 3.12+, `uv`, ARM cross-binutils, Ghidra 12.1, and JDK 21. The commands
also use `flock` and `sha256sum`.

```bash
bash scripts/kernel_dataset/run_broad_collection.sh --dry-run
bash scripts/kernel_dataset/run_broad_collection.sh
```

Use `--parallel` and `--jobs` to tune CPU and memory use. The runner uses
`$HOME/ifce-kernel` for sources and build files. Rerunning it reuses validated
builds and extractions. Progress is recorded in
`outputs/kernel-broad-run-status.json` and mapping statistics in
`outputs/kernel-broad-comparison/`.

Builds use `multi_v7_defconfig` with the
[common configuration fragment](../scripts/kernel_dataset/broad.config), ARM
instruction state, DWARF4, and LTO disabled. Clang uses GNU assembler and linker
tools for compatibility with early Linux 5.x. Extraction covers functions linked
into `vmlinux`; loadable modules are outside the collection.

## Prepare local Ghidra inputs

Once all 40 builds pass, prepare the stripped ELFs and validated source mappings:

```bash
PYTHONPATH=src "$HOME/ifce-kernel/.venv-ifce-kernel/bin/python" \
    -m ifce.processing.prepare_ghidra_collection \
    --work "$HOME/ifce-kernel" --outputs outputs
```

The bundle includes a collection manifest, checksums, and per-build provenance.
The original variant index stays in `outputs/kernel-broad-comparison/`.

## Analyze, export, and join

Set up Ghidra in the same Bash session:

```bash
set -euo pipefail
export GHIDRA_HOME=/path/to/ghidra
export JAVA_HOME=/path/to/jdk-21
export PATH="$JAVA_HOME/bin:$PATH"
export GHIDRA_HEADLESS_MAXMEM=8G
export GHIDRA_DISABLE_ANALYZERS='ARM Constant Reference Analyzer,Stack'
export CORPUS="$PWD/outputs/kernel-broad-ghidra-transfer"
(cd "$CORPUS" && sha256sum --quiet -c SHA256SUMS)
```

These settings match the reference run and avoid excessive heap use. Ghidra seeds
functions from validated DWARF code ranges before analysis and decompiles the
stripped ELF without importing source names, signatures, or types.

Smoke-test one build before running the full collection:

```bash
bundle="$CORPUS/builds/arm32-5.1-broad-gcc9-performance"
bash "$bundle/scripts/run_ghidra.sh" analyze smoke 100
python3 "$bundle/scripts/dataset_tools.py" join \
    --bundle "$bundle" \
    --decompiled "$bundle/work/runs/smoke/decompiled.jsonl" \
    --report "$bundle/work/runs/smoke/export-report.json" \
    --output "$bundle/work/pairs-smoke"
```

Review `work/pairs-smoke/review-sample.jsonl` and
`work/runs/smoke/export-report.json` for source agreement, function boundaries,
and export coverage. Then run the full collection:

```bash
for bundle in "$CORPUS"/builds/*; do
    [[ -d "$bundle" ]] || continue
    [[ -f "$bundle/work/pairs-full/join-report.json" ]] && continue
    if [[ ! -f "$bundle/work/analysis-complete.json" ]]; then
        bash "$bundle/scripts/run_ghidra.sh" analyze smoke 100
    fi
    if [[ ! -f "$bundle/work/runs/full/export-report.json" ]]; then
        bash "$bundle/scripts/run_ghidra.sh" export full 0
    fi
    python3 "$bundle/scripts/dataset_tools.py" join \
        --bundle "$bundle" \
        --decompiled "$bundle/work/runs/full/decompiled.jsonl" \
        --report "$bundle/work/runs/full/export-report.json" \
        --output "$bundle/work/pairs-full"
done
```

Full exports reuse saved Ghidra projects. Join reports count failed exports and
thunks. Review the per-build `review-sample.jsonl` files before splitting. On a
failed run, preserve its logs and move the incomplete output aside before
retrying. A failed initial analysis requires a fresh project.

## Combine, split, and train

```bash
test "$(find "$CORPUS/builds" -path '*/work/pairs-full/join-report.json' | wc -l)" -eq 40
test ! -e "$CORPUS/combined-pairs.jsonl"
cat "$CORPUS"/builds/*/work/pairs-full/pairs.jsonl > "$CORPUS/combined-pairs.jsonl"

uv run python scripts/kernel_dataset/split_collection.py \
    --corpus "$CORPUS" --output outputs/kernel-broad-split

uv run --extra train accelerate launch --mixed_precision bf16 \
    -m ifce.modeling.train \
    --data_dir_path outputs/kernel-broad-split \
    --model_id IFCE-Linux-ARM32 \
    --batch_size 16 --loss_mini_batch_size 8 --max_eval_samples 2000
```

The splitter retains every successful pair. It groups revisions by file and
function name, links identical whitespace-normalized source across paths, and
assigns each resulting family to one partition. The trainer uses the saved
training and validation splits and requires a BF16-capable GPU. Evaluation
runs every 10 steps, so `--max_eval_samples` (default 2000) caps the validation
split with a seeded, deterministic subsample; pass `0` to evaluate on the full
split.
