# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The MITRE Corporation
"""Exercise resumability, concurrent resource access and corpus accounting."""

import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from ifce.processing import kernel_collection as collect

CONFIG = Path(__file__).resolve().parents[1] / "scripts/kernel_dataset"


@pytest.mark.parametrize("bad_configuration", [False, True])
def test_retry_regenerates_existing_config_and_stops_before_compile_if_still_wrong(
    tmp_path, monkeypatch, bad_configuration
):
    item = next(
        row
        for row in collect.experiments(CONFIG / "broad-experiments.json")
        if row["toolchain"] == "clang-11" and row["optimization"] == "performance"
    )
    locations = collect.paths(item, tmp_path / "work", tmp_path / "outputs")
    locations["build"].mkdir(parents=True, exist_ok=True)
    config = locations["build"] / ".config"
    config.write_text("CONFIG_DEBUG_INFO_DWARF4=n\n")
    saved_object = locations["build"] / "kept.o"
    saved_object.write_bytes(b"existing object")
    commands = []

    def tuxmake(command, **kwargs):
        commands.append(list(map(str, command)))
        if len(commands) == 1:
            assert not config.exists(), "TuxMake would skip fragment merging"
            contents = (CONFIG / "broad.config").read_text() + (
                CONFIG / "debug.config"
            ).read_text()
            if bad_configuration:
                contents += "\nCONFIG_DEBUG_INFO_DWARF4=n\n"
            config.write_text(contents)

    monkeypatch.setattr(collect, "resolve_image", lambda *args: "pinned-image")
    monkeypatch.setattr(collect, "run", tuxmake)
    if bad_configuration:
        with pytest.raises(ValueError, match="CONFIG_DEBUG_INFO_DWARF4=y"):
            collect.build_experiment(
                item, locations, CONFIG, tmp_path / "work", "tuxmake", 16
            )
        assert len(commands) == 1
    else:
        collect.build_experiment(
            item, locations, CONFIG, tmp_path / "work", "tuxmake", 16
        )
        assert len(commands) == 2
        assert commands[-1][-3:] == ["config", "default", "debugkernel"]
    assert commands[0][-1] == "config"
    assert list(locations["build"].glob(".config.previous-*"))
    assert saved_object.read_bytes() == b"existing object"


def test_per_arch_configs_cannot_silently_fall_back_to_generic_defaults(tmp_path):
    document = collect.read_json(CONFIG / "broad-experiments.json")
    source = document["sources"][0]
    source["kconfig_by_arch"] = {"arm64": "defconfig"}
    document["sources"] = [source]
    manifest = tmp_path / "matrix.json"
    collect.write_json(manifest, document)
    with pytest.raises(ValueError, match="every requested architecture"):
        collect.experiments(manifest)


def test_manifest_rejects_duplicate_ids_and_escaping_paths(tmp_path):
    document = collect.read_json(CONFIG / "broad-experiments.json")
    document["sources"] = document["sources"][:1] * 2
    manifest = tmp_path / "matrix.json"
    collect.write_json(manifest, document)
    with pytest.raises(ValueError, match="Duplicate"):
        collect.experiments(manifest)
    document["sources"] = document["sources"][:1]
    document["sources"][0]["directory"] = "../escape"
    collect.write_json(manifest, document)
    with pytest.raises(ValueError, match="Unsafe"):
        collect.experiments(manifest)


def test_shared_resource_lock_serializes_parallel_preparation(tmp_path):
    active = 0
    maximum = 0
    guard = threading.Lock()

    def prepare():
        nonlocal active, maximum
        with collect.resource_lock(tmp_path, "source-shared"):
            with guard:
                active += 1
                maximum = max(maximum, active)
            time.sleep(0.02)
            with guard:
                active -= 1

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda _: prepare(), range(3)))
    assert maximum == 1


def test_existing_source_lock_does_not_follow_moving_remote_branch(
    tmp_path, monkeypatch
):
    item = {
        "directory": "linux",
        "url": "https://example.test/kernel",
        "ref": "refs/heads/stable",
    }
    root = tmp_path / "linux"
    root.mkdir()
    collect.write_json(
        tmp_path / "collection-state/sources/linux.json", {**item, "commit": "pinned"}
    )
    calls = []

    def git(source, *args):
        calls.append(args)
        if args[:2] == ("rev-parse", "HEAD"):
            return "pinned"
        if args[0] == "status":
            return ""
        raise AssertionError(f"Unexpected remote/ref access: {args}")

    monkeypatch.setattr(collect, "git", git)
    result = collect.prepare_source(item, tmp_path)
    assert result["commit"] == "pinned"
    assert not any(call[0] == "fetch" for call in calls)


def fixture_extraction(tmp_path, item, rows, monkeypatch):
    locations = collect.paths(item, tmp_path / "work", tmp_path / "outputs")
    extraction = locations["output"] / "extraction"
    extraction.mkdir(parents=True)
    functions = extraction / "functions.jsonl"
    functions.write_text("".join(json.dumps(row) + "\n" for row in rows))
    collect.write_json(
        extraction / "validation.json",
        {
            "extractor_sha256": collect.digest_file(
                Path(collect.__file__).with_name("extract_dwarf.py")
            ),
            "functions_jsonl_sha256": collect.digest_file(functions),
        },
    )
    groups = {
        collect.digest_bytes(" ".join(row["source"].split()).encode()) for row in rows
    }
    loaded = {
        "normalized": groups,
        "summary": {
            "accepted_mapping_rows": len(rows),
            "unique_normalized_source_groups": len(groups),
            "functions_sha256": collect.digest_file(functions),
            "source_git_revision": "revision",
            "compiler": "compiler",
            "binary_id": item["id"],
            "source_files": 1,
        },
    }
    return locations, loaded


def row(source, address=100):
    return {
        "source": source,
        "source_file": "net/unit.c",
        "function_name": "f",
        "source_start_line": 1,
        "entry_address": hex(address),
        "binary_id": "binary",
    }


def items():
    return [
        {
            "id": f"{arch}-6.12-broad-gcc13",
            "directory": "linux",
            "family": "upstream",
            "arch": arch,
        }
        for arch in ("arm64", "arm32")
    ]


def test_collection_deduplicates_sources_and_preserves_every_variant(
    tmp_path, monkeypatch
):
    matrix = items()
    builds = {}
    for item, rows in zip(
        matrix,
        (
            [row("int f() { return 1; }"), row("int a(){return 2;}", 200)],
            [row("int  f() { return 1; }"), row("int b(){return 3;}", 300)],
        ),
        strict=True,
    ):
        locations, loaded = fixture_extraction(tmp_path, item, rows, monkeypatch)
        builds[str(locations["output"] / "extraction")] = loaded
    monkeypatch.setattr(collect, "validate_build", lambda *args: {})
    monkeypatch.setattr(
        collect, "load_build", lambda extraction, metadata: builds[str(extraction)]
    )
    summary = collect.write_collection(
        matrix, tmp_path / "work", tmp_path / "outputs", CONFIG
    )
    assert summary["complete"]
    assert summary["total_mapping_rows"] == 4
    assert summary["unique_normalized_source_groups"] == 3
    assert [
        r["additional_groups_in_collection_order"]
        for r in summary["builds_in_collection_order"]
    ] == [2, 1]
    root = tmp_path / "outputs/kernel-broad-comparison"
    sources = [
        json.loads(line)
        for line in (root / "source-groups.jsonl").read_text().splitlines()
    ]
    variants = [
        json.loads(line)
        for line in (root / "variant-index.jsonl").read_text().splitlines()
    ]
    assert len(sources) == 3 and all(r["summary"] == "" for r in sources)
    assert len(variants) == 4
    # Shared address is scoped to the binary/experiment, never a cross-build identity.
    shared_group = collect.digest_bytes(b"int f() { return 1; }")
    assert len([r for r in variants if r["source_group_id"] == shared_group]) == 2


def test_missing_or_invalid_experiments_are_not_counted_as_completed(
    tmp_path, monkeypatch
):
    matrix = items()
    fixture_extraction(tmp_path, matrix[0], [row("int f(){return 1;}")], monkeypatch)
    monkeypatch.setattr(
        collect,
        "validate_build",
        lambda *args: (_ for _ in ()).throw(ValueError("wrong hash")),
    )
    summary = collect.write_collection(
        matrix, tmp_path / "work", tmp_path / "outputs", CONFIG
    )
    assert not summary["complete"]
    assert summary["total_mapping_rows"] == 0
    assert summary["completed_experiments"] == 0
    assert summary["invalid_experiments"][0]["experiment"] == matrix[0]["id"]
    assert summary["missing_experiments"] == [matrix[1]["id"]]


def test_resume_reuses_only_validated_extraction(tmp_path, monkeypatch):
    item = items()[0]
    locations, loaded = fixture_extraction(tmp_path, item, [row("source")], monkeypatch)
    collect.write_json(
        locations["output"] / "extraction/report.json", {"partial_run": False}
    )
    monkeypatch.setattr(collect, "validate_build", lambda *args: {"status": "PASS"})
    monkeypatch.setattr(collect, "load_build", lambda *args: loaded)
    monkeypatch.setattr(
        collect,
        "run",
        lambda *args, **kwargs: pytest.fail("Should not rebuild/extract"),
    )
    collect.ensure_extraction(item, locations, CONFIG)
    assert (
        collect.read_json(locations["output"] / "build-validation.json")["status"]
        == "PASS"
    )


def test_failed_comparison_keeps_previous_published_results(tmp_path, monkeypatch):
    item = items()[0]
    locations, loaded = fixture_extraction(tmp_path, item, [row("source")], monkeypatch)
    monkeypatch.setattr(collect, "validate_build", lambda *args: {})
    monkeypatch.setattr(collect, "load_build", lambda *args: loaded)

    def failing(*args):
        raise RuntimeError("publication failed")

    monkeypatch.setattr(collect, "csv_rows", failing)
    prior = tmp_path / "outputs/kernel-broad-comparison"
    prior.mkdir()
    (prior / "README.md").write_text("previous complete publication")
    with pytest.raises(RuntimeError, match="publication failed"):
        collect.write_collection(
            [item], tmp_path / "work", tmp_path / "outputs", CONFIG
        )
    assert (prior / "README.md").read_text() == "previous complete publication"
    assert not list(prior.parent.glob(".kernel-broad-comparison-*"))


def test_runner_schedules_three_experiments_concurrently(tmp_path, monkeypatch):
    barrier = threading.Barrier(3)
    completed = []

    def extraction(item, *args):
        barrier.wait(timeout=3)
        completed.append(item["id"])

    monkeypatch.setattr(collect, "prepare_source", lambda *args: {"commit": "fixture"})
    monkeypatch.setattr(collect, "validate_build", lambda *args: {})
    monkeypatch.setattr(collect, "ensure_extraction", extraction)
    monkeypatch.setattr(
        collect,
        "write_collection",
        lambda *args: {
            "complete": True,
            "completed_experiments": 3,
            "planned_experiments": 3,
            "total_mapping_rows": 0,
            "unique_normalized_source_groups": 0,
            "missing_experiments": [],
            "invalid_experiments": [],
        },
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "runner",
            "--mode",
            "run",
            "--work",
            str(tmp_path / "work"),
            "--outputs",
            str(tmp_path / "outputs"),
            "--only",
            "arm32-5.1-broad-gcc9-*",
            "--only",
            "arm32-5.1-broad-clang11-performance",
            "--config-dir",
            str(CONFIG),
            "--parallel",
            "3",
            "--jobs",
            "16",
        ],
    )
    assert collect.main() == 0
    assert len(completed) == 3


def test_current_matrix_covers_all_arm32_versions_compilers_and_optimizations():
    items = collect.experiments(CONFIG / "broad-experiments.json")
    assert len(items) == len({item["id"] for item in items}) == 40
    assert {(i["ref"], i["toolchain"], i["optimization"]) for i in items} == {
        (f"v5.{minor}", compiler, optimization)
        for minor in range(1, 11)
        for compiler in ("gcc-9", "clang-11")
        for optimization in ("performance", "size")
    }
    assert all(
        i["arch"] == "arm32" and i["kconfig"] == "multi_v7_defconfig" for i in items
    )
    assert len({i["directory"] for i in items}) == 10


@pytest.mark.parametrize("optimization", ["performance", "size"])
def test_optimization_is_enforced_and_old_clang_uses_gnu_tools(
    tmp_path, monkeypatch, optimization
):
    item = next(
        i
        for i in collect.experiments(CONFIG / "broad-experiments.json")
        if i["toolchain"] == "clang-11" and i["optimization"] == optimization
    )
    locations = collect.paths(item, tmp_path / "work", tmp_path / "outputs")
    commands = []
    original_validate = collect.validate_configuration
    monkeypatch.setattr(collect, "resolve_image", lambda *args: "pinned-image")
    monkeypatch.setattr(collect, "validate_configuration", lambda *args: {})
    monkeypatch.setattr(
        collect,
        "run",
        lambda command, **kwargs: commands.append(list(map(str, command))),
    )
    collect.build_experiment(item, locations, CONFIG, tmp_path / "work", "tuxmake", 16)
    assert all("LLVM=1" not in cmd and "LLVM_IAS=1" not in cmd for cmd in commands)
    assert all("HOSTCFLAGS=-O2 -fcommon" in cmd for cmd in commands)
    config = collect.requested_config(CONFIG) | collect.read_config(
        CONFIG / "debug.config"
    )
    config.update(collect.read_config(locations["output"] / "platform.config"))
    locations["build"].mkdir(parents=True, exist_ok=True)
    target = locations["build"] / ".config"

    def save():
        target.write_text(
            "\n".join(f"{key}={value}" for key, value in config.items()) + "\n"
        )

    save()
    original_validate(item, locations, CONFIG)
    config["CONFIG_CC_OPTIMIZE_FOR_PERFORMANCE"] = (
        "y" if optimization == "size" else "n"
    )
    save()
    with pytest.raises(ValueError, match="CONFIG_CC_OPTIMIZE_FOR_PERFORMANCE"):
        original_validate(item, locations, CONFIG)


def test_truncated_vmlinux_archive_is_a_validation_error(tmp_path):
    import lzma

    payload = bytes(range(256)) * 4096
    archive = tmp_path / "vmlinux.xz"
    archive.write_bytes(lzma.compress(payload)[:-40])
    with pytest.raises(ValueError, match="vmlinux"):
        collect.check_archive(archive, collect.digest_bytes(payload))


def test_corrupt_elf_is_a_validation_error(tmp_path):
    pytest.importorskip("elftools")
    elf = tmp_path / "vmlinux"
    elf.write_bytes(b"\x7fELF" + b"\x01" * 12)
    with pytest.raises(ValueError, match="ELF"):
        collect.check_elf(elf, "arm32")


def run_with_failure(tmp_path, monkeypatch, error):
    failing = "arm32-5.1-broad-gcc9-performance"
    completed = []

    def extraction(item, *args):
        if item["id"] == failing:
            raise error
        completed.append(item["id"])

    monkeypatch.setattr(collect, "prepare_source", lambda *args: {"commit": "fixture"})
    monkeypatch.setattr(collect, "validate_build", lambda *args: {})
    monkeypatch.setattr(collect, "ensure_extraction", extraction)
    monkeypatch.setattr(collect, "write_collection", lambda *args: SUMMARY)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "runner",
            "--mode",
            "run",
            "--work",
            str(tmp_path / "work"),
            "--outputs",
            str(tmp_path / "outputs"),
            "--only",
            "arm32-5.1-broad-gcc9-*",
            "--config-dir",
            str(CONFIG),
        ],
    )
    return completed


SUMMARY = {
    "complete": False,
    "completed_experiments": 1,
    "planned_experiments": 2,
    "total_mapping_rows": 0,
    "unique_normalized_source_groups": 0,
    "missing_experiments": [],
    "invalid_experiments": [],
}


@pytest.mark.parametrize("error", [EOFError("truncated"), ValueError("bad")])
def test_one_failing_experiment_does_not_abort_the_run(tmp_path, monkeypatch, error):
    completed = run_with_failure(tmp_path, monkeypatch, error)
    assert collect.main() == 1
    assert completed == ["arm32-5.1-broad-gcc9-size"]
    status = json.loads((tmp_path / "outputs/kernel-broad-run-status.json").read_text())
    assert [f["experiment"] for f in status["failures"]] == [
        "arm32-5.1-broad-gcc9-performance"
    ]


def test_eof_error_is_recorded_invalid_by_write_collection(tmp_path, monkeypatch):
    matrix = items()
    fixture_extraction(tmp_path, matrix[0], [row("int f(){return 1;}")], monkeypatch)
    monkeypatch.setattr(
        collect,
        "validate_build",
        lambda *args: (_ for _ in ()).throw(EOFError("truncated")),
    )
    summary = collect.write_collection(
        matrix, tmp_path / "work", tmp_path / "outputs", CONFIG
    )
    assert summary["invalid_experiments"][0]["experiment"] == matrix[0]["id"]


def test_inconsistent_index_invalidates_only_that_experiment(tmp_path, monkeypatch):
    matrix = items()
    builds = {}
    for item, rows in zip(
        matrix,
        ([row("int a(){return 2;}")], [row("int b(){return 3;}", 300)]),
        strict=True,
    ):
        locations, loaded = fixture_extraction(tmp_path, item, rows, monkeypatch)
        builds[str(locations["output"] / "extraction")] = loaded
    first = str(
        collect.paths(matrix[0], tmp_path / "work", tmp_path / "outputs")["output"]
        / "extraction"
    )
    builds[first]["summary"]["accepted_mapping_rows"] = 5
    monkeypatch.setattr(collect, "validate_build", lambda *args: {})
    monkeypatch.setattr(
        collect, "load_build", lambda extraction, metadata: builds[str(extraction)]
    )
    summary = collect.write_collection(
        matrix, tmp_path / "work", tmp_path / "outputs", CONFIG
    )
    assert not summary["complete"]
    assert summary["completed_experiments"] == 1
    assert summary["total_mapping_rows"] == 1
    assert [r["experiment"] for r in summary["invalid_experiments"]] == [
        matrix[0]["id"]
    ]
    root = tmp_path / "outputs/kernel-broad-comparison"
    assert (root / "collection-summary.json").is_file()
    variants = [
        json.loads(line)
        for line in (root / "variant-index.jsonl").read_text().splitlines()
    ]
    sources = (root / "source-groups.jsonl").read_text().splitlines()
    assert [v["experiment"] for v in variants] == [matrix[1]["id"]]
    assert len(sources) == 1
    assert summary["unique_normalized_source_groups"] == 1


def test_manifest_is_read_from_the_config_dir(tmp_path, monkeypatch, capsys):
    custom = tmp_path / "config"
    custom.mkdir()
    manifest = json.loads((CONFIG / "broad-experiments.json").read_text())
    manifest["sources"] = manifest["sources"][:1]
    (custom / "broad-experiments.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "runner",
            "--mode",
            "plan",
            "--work",
            str(tmp_path / "work"),
            "--outputs",
            str(tmp_path / "outputs"),
            "--config-dir",
            str(custom),
        ],
    )
    assert collect.main() == 0
    expected = len(collect.experiments(custom / "broad-experiments.json"))
    assert f"Selected {expected}/{expected} experiments" in capsys.readouterr().out
    assert expected < 40


def test_config_dir_defaults_to_the_repository_copy(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "runner",
            "--mode",
            "plan",
            "--work",
            str(tmp_path / "work"),
            "--outputs",
            str(tmp_path / "outputs"),
        ],
    )
    assert collect.main() == 0
    assert "Selected 40/40 experiments" in capsys.readouterr().out


def test_free_space_check_counts_builds_already_in_flight(monkeypatch, tmp_path):
    gib = 1024**3
    monkeypatch.setattr(
        collect.shutil,
        "disk_usage",
        lambda path: type("Usage", (), {"free": 20 * gib})(),
    )
    with collect.reserve_build_space(tmp_path):
        # 20 GiB free, but one running build is already entitled to 15 GiB.
        with pytest.raises(ValueError, match="15 GiB"):
            with collect.reserve_build_space(tmp_path):
                pytest.fail("second build must not start")
    # Space is released once the first build ends.
    with collect.reserve_build_space(tmp_path):
        pass


def test_free_space_reservations_are_race_free(monkeypatch, tmp_path):
    gib = 1024**3
    monkeypatch.setattr(
        collect.shutil,
        "disk_usage",
        lambda path: time.sleep(0.05) or type("Usage", (), {"free": 40 * gib})(),
    )
    started, refused = [], []
    barrier = threading.Barrier(3)

    def attempt(_):
        barrier.wait(timeout=3)
        try:
            with collect.reserve_build_space(tmp_path):
                started.append(1)
                time.sleep(0.3)
        except ValueError:
            refused.append(1)

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(attempt, range(3)))
    # 40 GiB free fits two 15 GiB reservations, never three.
    assert len(started) == 2 and len(refused) == 1


GCC9 = "8b6c2f74c05f30af5811f7841c62f4881800676d5eeef7412999f055a36102e4"
CLANG11 = "7195009350e1428219e4bc09a4765d508fcfad6595824ced8eb789e9e4e29043"
OTHER = "f" * 64


def arm32(toolchain):
    return {"arch": "arm32", "toolchain": toolchain}


def write_lock(work, arch, toolchain, digest):
    collect.write_json(
        work / "collection-state/images" / f"{arch}_{toolchain}.json",
        {
            "tag": f"docker.io/tuxmake/{arch}_{toolchain}:latest",
            "image": f"docker.io/tuxmake/{arch}_{toolchain}@sha256:{digest}",
        },
    )


@pytest.mark.parametrize(
    ("toolchain", "digest"), [("gcc-9", GCC9), ("clang-11", CLANG11)]
)
def test_old_toolchains_are_pinned_without_pulling(
    tmp_path, monkeypatch, toolchain, digest
):
    monkeypatch.setattr(
        collect, "run", lambda *a, **k: pytest.fail("must not call docker")
    )
    image = collect.resolve_image(arm32(toolchain), tmp_path)
    assert image == f"docker.io/tuxmake/armhf_{toolchain}@sha256:{digest}"
    assert collect.resolve_image(arm32("gcc-13"), tmp_path).endswith(
        "b0d8ad29afbe90ff911da4579f3df34b40ed2937f94e53bc57b123fbb70d9e32"
    )


def test_lock_that_agrees_with_the_pin_keeps_working(tmp_path, monkeypatch):
    monkeypatch.setattr(
        collect, "run", lambda *a, **k: pytest.fail("must not call docker")
    )
    write_lock(tmp_path, "armhf", "gcc-9", GCC9)
    image = collect.resolve_image(arm32("gcc-9"), tmp_path)
    assert image.endswith(GCC9)


def test_lock_that_disagrees_with_the_pin_is_an_error(tmp_path):
    write_lock(tmp_path, "armhf", "gcc-9", OTHER)
    with pytest.raises(ValueError, match=f"{OTHER}.*{GCC9}|{GCC9}.*{OTHER}"):
        collect.resolve_image(arm32("gcc-9"), tmp_path)


def test_unpinned_unlocked_toolchain_fails_instead_of_pulling(tmp_path, monkeypatch):
    monkeypatch.setattr(
        collect, "run", lambda *a, **k: pytest.fail("must not call docker")
    )
    with pytest.raises(ValueError, match="neither pinned.*nor locked"):
        collect.resolve_image({"arch": "arm64", "toolchain": "clang-11"}, tmp_path)


def validation_fixture(tmp_path, monkeypatch, toolchain, image):
    item = {**arm32(toolchain), "id": "x", "kconfig": "k", "directory": "linux"}
    work = tmp_path / "work"
    locations = collect.paths(item, work, tmp_path / "outputs")
    locations["build"].mkdir(parents=True, exist_ok=True)
    locations["artifacts"].mkdir(parents=True, exist_ok=True)
    (locations["build"] / "vmlinux").write_bytes(b"elf")
    (locations["build"] / ".config").write_text("CONFIG_X=y\n")
    (locations["artifacts"] / "config").write_text("CONFIG_X=y\n")
    (locations["artifacts"] / "vmlinux").write_bytes(b"elf")
    collect.write_json(
        locations["artifacts"] / "metadata.json",
        {
            "results": {"status": "PASS"},
            "build": {"target_arch": "armhf", "toolchain": toolchain, "kconfig": "k"},
            "runtime": {"image_digest": image},
        },
    )
    monkeypatch.setattr(collect, "build_source_revision", lambda m: "rev")
    monkeypatch.setattr(collect, "git", lambda *a: "rev")
    monkeypatch.setattr(collect, "ensure_clean", lambda s: None)
    monkeypatch.setattr(collect, "validate_configuration", lambda *a: {})
    monkeypatch.setattr(collect, "check_elf", lambda *a: None)
    return item, locations


@pytest.mark.parametrize(
    ("toolchain", "digest"), [("gcc-9", GCC9), ("clang-11", CLANG11), ("gcc-13", None)]
)
def test_build_image_digest_must_match_the_pin(
    tmp_path, monkeypatch, toolchain, digest
):
    pin = collect.IMAGE_PINS[("arm32", toolchain)].split("@")[-1]
    item, locations = validation_fixture(
        tmp_path, monkeypatch, toolchain, f"docker.io/x@{pin}"
    )
    assert collect.validate_build(item, locations, CONFIG)["status"] == "PASS"
    item, locations = validation_fixture(
        tmp_path, monkeypatch, toolchain, f"docker.io/x@sha256:{OTHER}"
    )
    with pytest.raises(ValueError, match="pinned"):
        collect.validate_build(item, locations, CONFIG)


@pytest.mark.parametrize("name", ["ELFParseError", "ELFCompressionError", "DWARFError"])
def test_any_elftools_error_invalidates_only_that_experiment(
    tmp_path, monkeypatch, name
):
    exceptions = pytest.importorskip("elftools.common.exceptions")
    error = getattr(exceptions, name)("bad symbols")
    matrix = items()
    builds = {}
    for item, rows in zip(
        matrix,
        ([row("int a(){return 2;}")], [row("int b(){return 3;}", 300)]),
        strict=True,
    ):
        locations, loaded = fixture_extraction(tmp_path, item, rows, monkeypatch)
        builds[str(locations["output"] / "extraction")] = loaded

    def load(extraction, metadata):
        if str(extraction).startswith(
            str(tmp_path / "outputs" / f"kernel-{matrix[0]['id']}")
        ):
            raise error
        return builds[str(extraction)]

    monkeypatch.setattr(collect, "validate_build", lambda *args: {})
    monkeypatch.setattr(collect, "load_build", load)
    summary = collect.write_collection(
        matrix, tmp_path / "work", tmp_path / "outputs", CONFIG
    )
    assert [r["experiment"] for r in summary["invalid_experiments"]] == [
        matrix[0]["id"]
    ]
    assert summary["completed_experiments"] == 1
    assert (
        tmp_path / "outputs/kernel-broad-comparison/collection-summary.json"
    ).is_file()


def test_existing_build_with_matching_lock_is_reused_despite_a_different_pin(
    tmp_path, monkeypatch
):
    # An older build recorded OTHER and its lock agrees: it must stay valid.
    item, locations = validation_fixture(
        tmp_path, monkeypatch, "gcc-9", f"docker.io/x@sha256:{OTHER}"
    )
    write_lock(tmp_path / "work", "armhf", "gcc-9", OTHER)
    assert collect.validate_build(item, locations, CONFIG)["status"] == "PASS"
    # The lock, not the pin, is what a recorded build is checked against.
    write_lock(tmp_path / "work", "armhf", "gcc-9", GCC9)
    with pytest.raises(ValueError, match="saved image lock"):
        collect.validate_build(item, locations, CONFIG)
