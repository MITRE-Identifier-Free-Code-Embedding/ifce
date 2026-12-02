# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The MITRE Corporation
"""Check kernel provenance and function mapping validation."""

import json

import pytest

from ifce.processing import validate_kernel_build as validate


def test_code_ranges_use_exclusive_end_and_reject_outside_sections():
    row = {"address_ranges": [{"start": "0x65", "end": "0x68"}]}
    validate.validate_code_ranges(row, [(100, 104)])
    row["address_ranges"][0]["end"] = "0x69"
    with pytest.raises(ValueError, match="not in one executable section"):
        validate.validate_code_ranges(row, [(100, 104)])


@pytest.fixture
def mapped_build(tmp_path, monkeypatch):
    root = tmp_path / "extraction"
    root.mkdir()
    source = tmp_path / "unit.c"
    source.write_text("int f(void) { return 1; }\n")
    elf = tmp_path / "elf"
    elf.write_bytes(b"ELF fixture")
    config = tmp_path / ".config"
    config.write_text("CONFIG_DEBUG_INFO=y\n")
    row = {
        "binary_id": validate.digest_file(elf),
        "entry_address": "0x64",
        "function_name": "f",
        "source_file": "unit.c",
        "source_path": str(source),
        "source_file_sha256": validate.digest_file(source),
        "source_start_byte": 0,
        "source_end_byte": len(source.read_bytes()),
        "source_start_line": 1,
        "source_end_line": 1,
        "source": source.read_text(),
        "address_ranges": [{"start": "0x64", "end": "0x68"}],
    }
    report = {
        "partial_run": False,
        "source_git_revision": "commit",
        "binary_id": validate.digest_file(elf),
        "elf_path": str(elf),
        "build_root": str(tmp_path),
        "kernel_config_sha256": validate.digest_file(config),
        "source_files_sha256": {str(source): validate.digest_file(source)},
        "counts": {"accepted": 1},
        "rejection_reasons": {},
        "versions": {},
    }
    (root / "report.json").write_text(json.dumps(report))
    (root / "functions.jsonl").write_text(json.dumps(row) + "\n")
    metadata = tmp_path / "metadata.json"
    metadata.write_text(
        json.dumps(
            {
                "results": {"status": "PASS"},
                "git": {"git_commit": "commit"},
                "compiler": {"version_full": "fixture"},
                "runtime": {"image_digest": "fixture"},
            }
        )
    )
    monkeypatch.setattr(
        validate,
        "code_inventory",
        lambda path: ([(100, 104)], {100: {"f"}}, "EM_AARCH64"),
    )
    return root, metadata, row


def test_build_validation_checks_provenance_source_and_symbols(mapped_build):
    root, metadata, row = mapped_build
    result = validate.load_build(root, metadata)
    assert result["summary"]["accepted_mapping_rows"] == 1
    assert (
        validate.digest_bytes(" ".join(row["source"].split()).encode())
        in result["normalized"]
    )
    source = root.parent / "unit.c"
    source.write_text("changed source\n")
    with pytest.raises(ValueError, match="Source file changed"):
        validate.load_build(root, metadata)


@pytest.mark.parametrize(
    "failure", ["partial", "wrong_binary", "wrong_commit", "wrong_symbol", "duplicate"]
)
def test_build_validation_rejects_invalid_inputs(mapped_build, failure):
    root, metadata, row = mapped_build
    report_path = root / "report.json"
    report = json.loads(report_path.read_text())
    if failure == "partial":
        report["partial_run"] = True
    elif failure == "wrong_binary":
        report["binary_id"] = "wrong"
    elif failure == "wrong_commit":
        report["source_git_revision"] = "wrong"
    elif failure == "wrong_symbol":
        row["function_name"] = "other"
    report_path.write_text(json.dumps(report))
    rows = [row, row] if failure == "duplicate" else [row]
    (root / "functions.jsonl").write_text(
        "".join(json.dumps(item) + "\n" for item in rows)
    )
    with pytest.raises(ValueError):
        validate.load_build(root, metadata)
