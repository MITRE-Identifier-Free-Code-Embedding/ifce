#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The MITRE Corporation
# One entry point for downloading, resuming builds, extracting and comparing.
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"

usage() {
    cat <<'EOF'
Usage: bash scripts/kernel_dataset/run_broad_collection.sh [OPTIONS]

Matrix: ARM32 Linux v5.1 through v5.10, GCC 9 / Clang 11, -O2 / -Os
(40 experiments). Resume validated results, then index completed builds.
Failed experiments are
reported and the remaining experiments are attempted; exit status is nonzero.

  --dry-run          Print matrix and recorded build/extraction status; no writes
  --extract-only     Extract completed builds; no downloads or compilation
  --compare-only     Validate existing extractions and regenerate collection indexes
  --only GLOB        Build/extract matching IDs (repeatable); indexes still
                     include all completed experiments in the matrix
  --work PATH        Source/build/artifact root (default: $HOME/ifce-kernel)
  --outputs PATH     Results root (default: REPO/outputs)
  --parallel N       Experiments running concurrently (default: up to 3)
  --jobs N           Make jobs per experiment (default: up to 16)
  --help            Show this help

Environment:
  IFCE_KERNEL_PYTHON  Existing Python >=3.12 with extract dependencies; otherwise
                     bootstrap WORK/.venv-ifce-kernel (no ML/GPU dependencies)
  IFCE_TUXMAKE        Existing tuxmake command; otherwise use bootstrapped copy

The runner never deletes old source trees or build directories. Stale extraction
results and build logs are moved aside before replacement. It only handles
linked vmlinux files; no .ko extraction, Ghidra or train/test split is performed.
EOF
}

MODE=run
WORK="${WORK:-$HOME/ifce-kernel}"
OUTPUTS="$REPO/outputs"
CORES="$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 1)"
PARALLEL=$((CORES < 3 ? CORES : 3))
JOBS=""
ONLY=()
while (($#)); do
    case "$1" in
        --help|-h) usage; exit 0 ;;
        --dry-run) MODE=plan; shift ;;
        --extract-only) MODE=extract; shift ;;
        --compare-only) MODE=compare; shift ;;
        --work|--outputs|--jobs|--parallel|--only)
            (($# >= 2)) || { echo "Missing value for $1" >&2; exit 2; }
            case "$1" in
                --work) WORK="$2" ;;
                --outputs) OUTPUTS="$2" ;;
                --jobs) JOBS="$2" ;;
                --parallel) PARALLEL="$2" ;;
                --only) ONLY+=(--only "$2") ;;
            esac
            shift 2 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done
[[ "$PARALLEL" =~ ^[1-9][0-9]*$ ]] || { echo '--parallel must be positive' >&2; exit 2; }
DEFAULT_JOBS=$((CORES / PARALLEL))
((DEFAULT_JOBS <= 16)) || DEFAULT_JOBS=16
JOBS="${JOBS:-$DEFAULT_JOBS}"
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || { echo '--jobs must be positive; reduce --parallel' >&2; exit 2; }
((PARALLEL * JOBS <= CORES)) || {
    echo "Requested $((PARALLEL * JOBS)) make workers but detected $CORES cores; reduce --jobs or --parallel." >&2
    exit 2
}

PYTHON="${IFCE_KERNEL_PYTHON:-python3}"
"$PYTHON" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else "Python 3.12 or newer is required.")'
if [[ "$MODE" != plan ]]; then
    command -v flock >/dev/null || { echo 'Install util-linux (flock).' >&2; exit 1; }
    mkdir -p -- "$OUTPUTS"
    exec 9>"$OUTPUTS/.kernel-broad-runner.lock"
    flock -n 9 || { echo 'Another broad collection runner is active.' >&2; exit 1; }
    if [[ -z "${IFCE_KERNEL_PYTHON:-}" ]]; then
        VENV="$WORK/.venv-ifce-kernel"
        if [[ ! -x "$VENV/bin/python" ]]; then
            python3 -m venv "$VENV"
        fi
        PYTHON="$VENV/bin/python"
        if ! "$PYTHON" -c 'import elftools, tree_sitter, tree_sitter_c, tuxmake' 2>/dev/null; then
            "$PYTHON" -m pip install 'tuxmake==1.45.0' 'pyelftools==0.33' \
                'tree-sitter==0.25.2' 'tree-sitter-c==0.24.2'
        fi
    fi
fi

TUXMAKE="${IFCE_TUXMAKE:-$(dirname -- "$PYTHON")/tuxmake}"
exec "$PYTHON" -m ifce.processing.kernel_collection \
    --mode "$MODE" --work "$WORK" --outputs "$OUTPUTS" --jobs "$JOBS" --parallel "$PARALLEL" \
    --config-dir "$SCRIPT_DIR" --tuxmake "$TUXMAKE" \
    "${ONLY[@]}"
