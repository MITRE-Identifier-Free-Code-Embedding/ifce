# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The MITRE Corporation
"""Check verified Ghidra bundles, pairing, and combined splits."""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from ifce.processing.prepare_ghidra_bundle import (
    digest,
    prepare,
    verify_stripped,
)

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts/kernel_dataset/dataset_tools.py"
SPEC = importlib.util.spec_from_file_location("dataset_tools", SCRIPT)
TOOLS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOLS)


@pytest.fixture
def bundle(tmp_path):
    pytest.importorskip("elftools")
    pytest.importorskip("tree_sitter")
    pytest.importorskip("tree_sitter_c")
    if sys.platform != "linux" or not all(
        shutil.which(tool) for tool in ("gcc", "strip", "objcopy")
    ):
        pytest.skip("Linux with GCC and binutils is required for the ELF fixtures")
    from ifce.processing.extract_dwarf import extract

    root = tmp_path / "source"
    root.mkdir()
    source = root / "example.c"
    source.write_text(
        "".join(f"int func_{i}(int x) {{ return x + {i}; }}\n" for i in range(40))
        + "void entry(void) {}\n"
    )
    elf = tmp_path / "kernel.debug"
    subprocess.run(
        [
            "gcc",
            "-g",
            "-gdwarf-4",
            "-O2",
            "-nostdlib",
            "-fno-pie",
            "-no-pie",
            "-Wl,-e,entry",
            str(source),
            "-o",
            str(elf),
        ],
        check=True,
    )
    extraction = tmp_path / "extraction"
    extract(elf, root, extraction)
    output = tmp_path / "bundle"
    prepare(elf, extraction, output, strip_tool="strip", repo=REPO)
    return output, elf, extraction


def fake_export(bundle, output):
    manifest = json.loads((bundle / "manifest.json").read_text())
    mapping = list(TOOLS.read_jsonl(bundle / "mapping/functions.jsonl"))
    rows = [
        dict(
            binary_id=manifest["binary_id"],
            analysis_input_sha256=manifest["analysis_input_sha256"],
            entry_address=row["entry_address"],
            status="success",
            decompilation=f"int FUN_{i}(int param_1) {{ return param_1 + {i}; }}",
        )
        for i, row in enumerate(mapping)
    ]
    rows[-1].update(status="missing_function")
    rows[-1].pop("decompilation")
    rows[-2]["status"] = "function_seeding_failed"
    rows[-2].pop("decompilation")
    output.mkdir()
    data, report_path = output / "decompiled.jsonl", output / "export-report.json"
    TOOLS.write_jsonl(data, rows)
    report = dict(
        binary_id=manifest["binary_id"],
        analysis_input_sha256=manifest["analysis_input_sha256"],
        complete=True,
        attempted=len(rows),
        successful=len(rows) - 2,
        output_sha256=digest(data),
        limit=0,
        ghidra_version="fixture",
    )
    TOOLS.write_json(report_path, report)
    return data, report_path


def test_bundle_preserves_loaded_sections_and_verifies_inputs(bundle):
    output, elf, _ = bundle
    original_hash = digest(elf)
    verification = verify_stripped(elf, output / "input/vmlinux.stripped")
    assert verification["verified_loaded_sections"]
    assert TOOLS.verify(output)["files_verified"] >= 10
    assert digest(elf) == original_hash
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["function_seeding"] is True
    boundaries = list(TOOLS.read_jsonl(output / "input/function-boundaries.jsonl"))
    assert len(boundaries) == manifest["mapped_functions"]
    assert all(set(row) == {"entry_address", "address_ranges"} for row in boundaries)
    assert (
        digest(output / "input/function-boundaries.jsonl")
        == manifest["function_boundaries_sha256"]
    )
    assert (output / "scripts/SeedMappedFunctions.java").is_file()
    assert not manifest["debug_elf_included"]
    assert manifest["binary_id"] == original_hash
    assert manifest["analysis_input_sha256"] != original_hash
    entries = (output / "input/entrypoints.txt").read_text().splitlines()
    assert entries and all(line.startswith("0x") for line in entries)


def test_stripping_verification_detects_changed_code(bundle, tmp_path):
    output, elf, _ = bundle
    damaged = tmp_path / "damaged"
    shutil.copy2(output / "input/vmlinux.stripped", damaged)
    content = tmp_path / "text.bin"
    content.write_bytes(b"\x90" * 16)
    subprocess.run(
        ["objcopy", "--update-section", f".text={content}", str(damaged)], check=True
    )
    with pytest.raises(ValueError, match="loaded section"):
        verify_stripped(elf, damaged)


def test_preparation_checks_identity_and_refuses_overwrite(bundle, tmp_path):
    output, elf, extraction = bundle
    with pytest.raises(ValueError, match="refusing to overwrite"):
        prepare(elf, extraction, output, strip_tool="strip", repo=REPO)
    report_path = extraction / "report.json"
    report = json.loads(report_path.read_text())
    report["binary_id"] = "0" * 64
    TOOLS.write_json(report_path, report)
    with pytest.raises(ValueError, match="hash does not match"):
        prepare(elf, extraction, tmp_path / "wrong", strip_tool="strip", repo=REPO)
    assert not (tmp_path / "wrong").exists()


def test_inventory_detects_corruption(bundle):
    output, _, _ = bundle
    with (output / "input/entrypoints.txt").open("a") as handle:
        handle.write("0xdeadbeef\n")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        TOOLS.verify(output)


def test_optional_tuxmake_provenance_is_preserved(bundle, tmp_path):
    _, elf, extraction = bundle
    artifacts = tmp_path / "tuxmake"
    artifacts.mkdir()
    TOOLS.write_json(
        artifacts / "metadata.json", {"runtime": {"image_digest": "fixture@sha256:abc"}}
    )
    output = tmp_path / "with-metadata"
    prepare(
        elf,
        extraction,
        output,
        strip_tool="strip",
        repo=REPO,
        build_artifacts=artifacts,
    )
    assert (
        json.loads((output / "manifest.json").read_text())["container_image_digest"]
        == "fixture@sha256:abc"
    )
    assert (output / "provenance/tuxmake/metadata.json").is_file()


def test_join_checks_identities_and_only_keeps_successful_pairs(bundle, tmp_path):
    output, _, _ = bundle
    data, report_path = fake_export(output, tmp_path / "export")
    pairs = tmp_path / "pairs"
    result = TOOLS.join(output, data, report_path, pairs)
    rows = list(TOOLS.read_jsonl(pairs / "pairs.jsonl"))
    assert len(rows) == result["paired"] == result["mapping_rows"] - 2
    assert result["statuses"]["function_seeding_failed"] == 1
    assert all(row["summary"] == "" for row in rows)
    assert all(row["source"] and row["decompilation"] for row in rows)
    assert (pairs / "review-sample.jsonl").is_file()
    report = json.loads(report_path.read_text())
    report["binary_id"] = "f" * 64
    TOOLS.write_json(report_path, report)
    with pytest.raises(ValueError, match="wrong binary_id"):
        TOOLS.join(output, data, report_path, tmp_path / "wrong-pairs")


def test_join_rejects_damaged_or_partial_exports(bundle, tmp_path):
    output, _, _ = bundle
    data, report_path = fake_export(output, tmp_path / "export")
    pairs = tmp_path / "pairs"
    report = json.loads(report_path.read_text())
    original = data.read_bytes()
    cases = (
        (original + b"\n", report, "checksum"),
        (
            original + original.splitlines(keepends=True)[0],
            None,
            "Duplicate or unmapped",
        ),
        (original, dict(report, complete=False), "did not complete"),
        (original, dict(report, attempted=report["attempted"] + 1), "counts"),
    )
    for contents, export_report, error in cases:
        data.write_bytes(contents)
        TOOLS.write_json(
            report_path,
            export_report
            if export_report is not None
            else dict(report, output_sha256=digest(data)),
        )
        with pytest.raises(ValueError, match=error):
            TOOLS.join(output, data, report_path, pairs)
        assert not pairs.exists()


def test_combined_split_keeps_related_source_variants_together(tmp_path, monkeypatch):
    datasets = pytest.importorskip("datasets")
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    from split_collection import split_collection

    build_rows = {
        "a": [("x.c", "f", "return 1;"), ("y.c", "g", "return 3;")],
        "b": [
            ("x.c", "f", "return 2;"),
            ("moved.c", "f", "return  2;"),
            ("z.c", "h", "return 4;"),
        ],
    }
    combined = tmp_path / "combined-pairs.jsonl"
    with combined.open("wb") as stream:
        for build, specs in build_rows.items():
            work = tmp_path / "builds" / build / "work/pairs-full"
            work.mkdir(parents=True)
            pairs = work / "pairs.jsonl"
            TOOLS.write_jsonl(
                pairs,
                [
                    {
                        "binary_id": build,
                        "source_file": file,
                        "function_name": name,
                        "source": body,
                        "decompilation": f"{build}_{i}",
                    }
                    for i, (file, name, body) in enumerate(specs)
                ],
            )
            TOOLS.write_json(
                work / "join-report.json",
                dict(
                    binary_id=build,
                    mapping_rows=len(specs),
                    attempted=len(specs),
                    paired=len(specs),
                    export_limit=0,
                    pairs_sha256=TOOLS.digest(pairs),
                ),
            )
            stream.write(pairs.read_bytes())

    output = tmp_path / "dataset"
    split_collection(tmp_path, output, 0.2, 0.2, 42)
    splits = datasets.load_from_disk(str(output))
    assert set(splits) == {"train", "validation", "test"}
    assert sorted(len(split) for split in splits.values()) == [1, 1, 3]
    for split in splits.values():
        assert len(set(split["source_family_id"])) == 1
        assert split["source_id"] == list(range(len(split)))
    family = next(split for split in splits.values() if len(split) == 3)
    assert list(family["function_name"]) == ["f", "f", "f"]
    assert len(set(family["source_group_id"])) == 2


def test_wrapper_arguments_and_export_reuses_analysis(bundle, tmp_path):
    output, _, _ = bundle
    home = tmp_path / "fake-ghidra"
    (home / "support").mkdir(parents=True)
    launcher = home / "support/analyzeHeadless"
    launcher.write_text(
        "#!/usr/bin/env python3\n"
        "import json,sys\nfrom pathlib import Path\n"
        "args=sys.argv[1:]\n"
        'root=Path(args[0]); (root / f"{args[1]}.gpr").touch()\n'
        'parts=args[args.index("-postScript")+2:]\n'
        'Path(parts[2]).write_text("fixture\\n")\n'
        'Path(parts[3]).write_text(json.dumps({"complete":True,"successful":1,"function_seeding":True}))\n'
        '(Path(parts[3]).parent / "argv.json").write_text(json.dumps(args))\n'
    )
    launcher.chmod(0o755)
    environment = dict(os.environ, GHIDRA_HOME=str(home))
    wrapper = output / "scripts/run_ghidra.sh"
    subprocess.run(
        ["bash", str(wrapper), "analyze", "smoke", "100"],
        env=environment,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["bash", str(wrapper), "export", "full", "0"],
        env=environment,
        check=True,
        capture_output=True,
    )
    initial = json.loads((output / "work/runs/smoke/argv.json").read_text())
    assert "SeedMappedFunctions.java" in initial
    assert initial[1] == "kernel"
    args = json.loads((output / "work/runs/full/argv.json").read_text())
    assert "SeedMappedFunctions.java" not in args
    assert "-process" in args and "-noanalysis" in args and "-import" not in args
    failed = subprocess.run(
        ["bash", str(wrapper), "export", "full", "0"],
        env=environment,
        capture_output=True,
    )
    assert failed.returncode != 0
    (output / "work/analysis-complete.json").write_text('{"complete": true}')
    old_project = subprocess.run(
        ["bash", str(wrapper), "export", "old-project", "0"],
        env=environment,
        capture_output=True,
    )
    assert old_project.returncode != 0
    assert b"lacks ground-truth seeding" in old_project.stderr


def test_boundary_ranges_are_exclusive_and_exclude_source_metadata(tmp_path):
    from ifce.processing.prepare_ghidra_bundle import write_function_boundaries

    path = tmp_path / "bounds.jsonl"
    row = dict(
        entry_address="0x10",
        address_ranges=[dict(start="0x10", end="0x20")],
        function_name="secret",
        source="secret source",
    )
    write_function_boundaries([row], path)
    assert list(TOOLS.read_jsonl(path)) == [
        dict(entry_address="0x10", address_ranges=row["address_ranges"])
    ]
    row["entry_address"] = "0x20"
    with pytest.raises(ValueError, match="outside"):
        write_function_boundaries([row], path)


def minimal_extraction(tmp_path):
    elf = tmp_path / "vmlinux"
    elf.write_bytes(b"not a real elf")
    extraction = tmp_path / "build" / "extraction"
    extraction.mkdir(parents=True)
    binary_id = digest(elf)
    (extraction / "report.json").write_text(
        json.dumps(
            {"partial_run": False, "binary_id": binary_id, "counts": {"accepted": 1}}
        )
    )
    (extraction / "functions.jsonl").write_text(
        json.dumps(
            {
                "binary_id": binary_id,
                "source": "int f(void){return 0;}",
                "entry_address": "0x10",
            }
        )
        + "\n"
    )
    return elf, extraction


def test_strip_tool_follows_the_experiment_architecture():
    from ifce.processing.prepare_ghidra_bundle import strip_tool_for

    assert strip_tool_for("arm32") == "arm-linux-gnueabihf-strip"
    assert strip_tool_for("arm64") == "aarch64-linux-gnu-strip"
    with pytest.raises(ValueError, match="architecture"):
        strip_tool_for("riscv")


def test_prepare_requires_an_explicit_strip_tool(tmp_path):
    elf, extraction = minimal_extraction(tmp_path)
    with pytest.raises(TypeError, match="strip_tool"):
        prepare(elf, extraction, tmp_path / "bundle", repo=REPO)


def test_failed_prepare_leaves_no_partial_bundle(tmp_path):
    elf, extraction = minimal_extraction(tmp_path)
    output = tmp_path / "bundle"
    with pytest.raises(FileNotFoundError):
        prepare(elf, extraction, output, strip_tool="no-such-strip-tool", repo=REPO)
    assert not output.exists()


def test_prepare_still_refuses_an_existing_output(tmp_path):
    elf, extraction = minimal_extraction(tmp_path)
    output = tmp_path / "bundle"
    output.mkdir()
    (output / "keep").write_text("x")
    with pytest.raises(ValueError, match="new output"):
        prepare(elf, extraction, output, strip_tool="strip", repo=REPO)
    assert (output / "keep").read_text() == "x"


def test_failed_prepare_only_removes_its_own_temporary_directory(tmp_path, monkeypatch):
    elf, extraction = minimal_extraction(tmp_path)
    output = tmp_path / "bundle"

    def strip_then_fail(command, **kwargs):
        # Another call finishes the same bundle while this one is running.
        output.mkdir(exist_ok=True)
        (output / "theirs").write_text("finished by someone else")
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(subprocess, "run", strip_then_fail)
    with pytest.raises(subprocess.CalledProcessError):
        prepare(elf, extraction, output, strip_tool="strip", repo=REPO)
    assert (output / "theirs").read_text() == "finished by someone else"
    assert not list(tmp_path.glob("bundle.partial*"))


def test_each_prepare_call_gets_a_unique_temporary_directory(tmp_path, monkeypatch):
    elf, extraction = minimal_extraction(tmp_path)
    seen = []

    def record(command, **kwargs):
        seen.append(Path(command[-1]).parents[1])
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(subprocess, "run", record)
    for _ in range(2):
        with pytest.raises(subprocess.CalledProcessError):
            prepare(elf, extraction, tmp_path / "bundle", strip_tool="s", repo=REPO)
    assert len(set(seen)) == 2
    assert all(path.name.startswith("bundle.partial-") for path in seen)
