# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The MITRE Corporation
"""Check Ghidra collection preparation cleanup and per-arch strip tools."""

import json
from pathlib import Path

import pytest

from ifce.processing import prepare_ghidra_collection as module
from ifce.processing.validate_kernel_build import digest_file


@pytest.fixture
def setup(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "scripts/kernel_dataset").mkdir(parents=True)
    (repo / "LICENSE").write_text("license")
    (repo / "NOTICE").write_text("notice")
    outputs = tmp_path / "outputs"
    collection = outputs / "kernel-broad-comparison"
    collection.mkdir(parents=True)
    items = [
        {"id": "a", "directory": "src-a", "family": "f", "arch": "arm32"},
        {"id": "b", "directory": "src-b", "family": "f", "arch": "arm64"},
        {"id": "c", "directory": "src-c", "family": "f", "arch": "arm32"},
    ]
    for name in ("source-groups.jsonl", "variant-index.jsonl"):
        (collection / name).write_text("{}\n")
    (collection / "collection-summary.json").write_text(
        json.dumps(
            {
                "complete": True,
                "completed_experiments": len(items),
                "unique_normalized_source_groups": 1,
                "total_mapping_rows": 1,
                "index_sha256": {
                    name: digest_file(collection / name)
                    for name in ("source-groups.jsonl", "variant-index.jsonl")
                },
                "builds_in_collection_order": [
                    {"experiment": item["id"], "functions_sha256": "h"}
                    for item in items
                ],
            }
        )
    )
    calls = []
    monkeypatch.setattr(module, "experiments", lambda manifest: items)
    monkeypatch.setattr(module, "validate_build", lambda *args: None)
    monkeypatch.setattr(
        module,
        "load_build",
        lambda *args: {
            "report": {"source_files_sha256": {}},
            "summary": {"functions_sha256": "h"},
        },
    )

    def fake_prepare(elf, extraction, output, strip_tool, repo, build_artifacts):
        calls.append((Path(output).name, strip_tool))
        if len(calls) == 3 and fail["on"]:
            Path(output).mkdir(parents=True)
            (Path(output) / "half").write_text("partial")
            raise ValueError("boom")
        Path(output).mkdir(parents=True)
        (Path(output) / "x").write_text(Path(output).name)
        return {"mapped_functions": 1, "stripped_elf_bytes": 1}

    fail = {"on": False}
    monkeypatch.setattr(module, "prepare", fake_prepare)
    return tmp_path / "work", outputs, repo, calls, fail


def test_failed_collection_leaves_no_output_and_retry_works(setup):
    work, outputs, repo, calls, fail = setup
    fail["on"] = True
    with pytest.raises(ValueError, match="boom"):
        module.prepare_collection(work, outputs, repo, None)
    assert not (outputs / "kernel-broad-ghidra-transfer").exists()
    assert not list(outputs.glob("kernel-broad-ghidra-transfer*"))
    fail["on"] = False
    result = module.prepare_collection(work, outputs, repo, None)
    assert result["status"] == "PASS"
    final = outputs / "kernel-broad-ghidra-transfer"
    assert (final / "SHA256SUMS").is_file()
    assert not list(outputs.glob("kernel-broad-ghidra-transfer.*"))


def test_each_build_uses_its_arch_strip_tool_unless_overridden(setup):
    work, outputs, repo, calls, _ = setup
    module.prepare_collection(work, outputs, repo, None)
    assert calls == [
        ("a", "arm-linux-gnueabihf-strip"),
        ("b", "aarch64-linux-gnu-strip"),
        ("c", "arm-linux-gnueabihf-strip"),
    ]
    calls.clear()
    (outputs / "kernel-broad-ghidra-transfer").rename(outputs / "moved")
    module.prepare_collection(work, outputs, repo, "my-strip")
    assert {tool for _, tool in calls} == {"my-strip"}


def test_existing_final_output_is_still_refused(setup):
    work, outputs, repo, _, _ = setup
    (outputs / "kernel-broad-ghidra-transfer").mkdir()
    with pytest.raises(ValueError, match="already exists"):
        module.prepare_collection(work, outputs, repo, None)


@pytest.fixture
def custom(tmp_path, monkeypatch):
    """A complete collection built from a custom manifest in its own config dir."""
    from ifce.processing.kernel_collection import experiments

    repo_config = Path(__file__).resolve().parents[1] / "scripts/kernel_dataset"
    config = tmp_path / "config"
    config.mkdir()
    manifest = json.loads((repo_config / "broad-experiments.json").read_text())
    manifest["sources"] = manifest["sources"][:2]
    (config / "broad-experiments.json").write_text(json.dumps(manifest))
    items = experiments(config / "broad-experiments.json")
    assert 0 < len(items) < 40
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "LICENSE").write_text("license")
    (repo / "NOTICE").write_text("notice")
    outputs = tmp_path / "outputs"
    collection = outputs / "kernel-broad-comparison"
    collection.mkdir(parents=True)
    for name in ("source-groups.jsonl", "variant-index.jsonl"):
        (collection / name).write_text("{}\n")
    (collection / "collection-summary.json").write_text(
        json.dumps(
            {
                "complete": True,
                "completed_experiments": len(items),
                "unique_normalized_source_groups": 1,
                "total_mapping_rows": 1,
                "index_sha256": {
                    name: digest_file(collection / name)
                    for name in ("source-groups.jsonl", "variant-index.jsonl")
                },
                "builds_in_collection_order": [
                    {"experiment": item["id"], "functions_sha256": "h"}
                    for item in items
                ],
            }
        )
    )
    seen = []
    monkeypatch.setattr(
        module, "validate_build", lambda item, loc, config_dir: seen.append(config_dir)
    )
    monkeypatch.setattr(
        module,
        "load_build",
        lambda *args: {
            "report": {"source_files_sha256": {}},
            "summary": {"functions_sha256": "h"},
        },
    )

    def fake_prepare(elf, extraction, output, strip_tool, repo, build_artifacts):
        Path(output).mkdir(parents=True)
        (Path(output) / "x").write_text("x")
        return {"mapped_functions": 1, "stripped_elf_bytes": 1}

    monkeypatch.setattr(module, "prepare", fake_prepare)
    return tmp_path / "work", outputs, repo, config, items, seen


def test_prepare_collection_reads_manifest_and_fragments_from_config_dir(custom):
    work, outputs, repo, config, items, seen = custom
    result = module.prepare_collection(work, outputs, repo, None, config_dir=config)
    assert result["experiments"] == len(items)
    assert set(seen) == {config}


def test_prepare_collection_default_config_dir_is_the_repository_copy(custom):
    work, outputs, _, config, items, _ = custom
    repo = Path(__file__).resolve().parents[1]
    with pytest.raises(ValueError, match="matching the manifest"):
        module.prepare_collection(work, outputs, repo, None)


def test_prepare_main_accepts_config_dir(custom, monkeypatch, capsys):
    import sys

    work, outputs, repo, config, items, seen = custom
    outputs.mkdir(exist_ok=True)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare",
            "--work",
            str(work),
            "--outputs",
            str(outputs),
            "--config-dir",
            str(config),
        ],
    )
    module.main()
    assert json.loads(capsys.readouterr().out)["experiments"] == len(items)
