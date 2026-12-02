# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The MITRE Corporation
"""Resumable broad kernel corpus collection, without ML dependencies.

Invoked by scripts/kernel_dataset/run_broad_collection.sh.
"""

import argparse
import csv
import fcntl
import fnmatch
import hashlib
import json
import logging
import lzma
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from ifce.processing.validate_kernel_build import (
    build_source_revision,
    digest_bytes,
    digest_file,
    load_build,
    read_config,
)

LOG = logging.getLogger(__name__)
# Compiler container pins, keyed by (arch, toolchain). Digests are the
# multi-arch index digests of the tuxmake tags (what `docker image inspect`
# records in RepoDigests). gcc-13 digests are the original baseline. gcc-9 and
# clang-11 were read from Docker Hub tag metadata on 2026-12-02: the armhf_gcc-9
# tag was last pushed 2026-07-23 and armhf_clang-11 on 2026-09-01, both before
# the first builds of this collection (2026-11-18).
IMAGE_PINS = {
    (
        "arm64",
        "gcc-13",
    ): "docker.io/tuxmake/arm64_gcc-13@sha256:aecedfc41e8855928098bf28f7cb5cb473158e856fa77de6544e285b364f1f83",
    (
        "arm32",
        "gcc-13",
    ): "docker.io/tuxmake/armhf_gcc-13@sha256:b0d8ad29afbe90ff911da4579f3df34b40ed2937f94e53bc57b123fbb70d9e32",
    (
        "arm32",
        "gcc-9",
    ): "docker.io/tuxmake/armhf_gcc-9@sha256:8b6c2f74c05f30af5811f7841c62f4881800676d5eeef7412999f055a36102e4",
    (
        "arm32",
        "clang-11",
    ): "docker.io/tuxmake/armhf_clang-11@sha256:7195009350e1428219e4bc09a4765d508fcfad6595824ced8eb789e9e4e29043",
}


try:  # elftools ships in the optional "extract" extra
    from elftools.common.exceptions import DWARFError, ELFError

    ELFTOOLS_ERRORS = (ELFError, DWARFError)
except ImportError:
    ELFTOOLS_ERRORS = ()

# Failures that invalidate one experiment without aborting the others. EOFError
# is what lzma raises for a truncated archive; ELFTOOLS_ERRORS covers every
# parse failure (ELFError and subclasses, DWARFError) while reading an ELF.
EXPERIMENT_ERRORS = (
    OSError,
    KeyError,
    ValueError,
    EOFError,
    subprocess.CalledProcessError,
    lzma.LZMAError,
    *ELFTOOLS_ERRORS,
)


MIN_FREE_BYTES = 15 * 1024**3
_build_space = {"lock": threading.Lock(), "running": 0}


@contextmanager
def reserve_build_space(work):
    """Hold back the free space each running build may still consume.

    Checking disk_usage alone lets parallel workers all pass before any of
    them has written much, so every running build reserves MIN_FREE_BYTES.
    """
    with _build_space["lock"]:
        free = shutil.disk_usage(work).free - _build_space["running"] * MIN_FREE_BYTES
        if free < MIN_FREE_BYTES:
            raise ValueError(
                "Less than 15 GiB free before build (counting builds already "
                "running); free space or use another --work directory"
            )
        _build_space["running"] += 1
    try:
        yield
    finally:
        with _build_space["lock"]:
            _build_space["running"] -= 1


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def run(command, **kwargs):
    LOG.info("$ %s", shlex.join(map(str, command)))
    return subprocess.run(list(map(str, command)), check=True, **kwargs)


def git(source, *args):
    return run(
        ["git", "-C", source, *args],
        capture_output=True,
        text=True,
        env=dict(os.environ, GIT_OPTIONAL_LOCKS="0"),
    ).stdout.strip()


@contextmanager
def resource_lock(work, name):
    path = work / "collection-state" / "locks" / f"{name}.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def experiments(manifest):
    document = read_json(manifest)
    if document.get("schema_version") != 1:
        raise ValueError("Unsupported manifest schema")
    result = []
    for source in document["sources"]:
        if source["family"] != "upstream":
            raise ValueError("Only upstream Linux builds are supported")
        configs = source.get("kconfig_by_arch", {})
        if "kconfig_by_arch" in source and (
            not isinstance(configs, dict)
            or set(configs) != set(source["architectures"])
        ):
            raise ValueError(
                "kconfig_by_arch must specify every requested architecture"
            )
        for arch in source["architectures"]:
            if arch not in ("arm32", "arm64"):
                raise ValueError(f"Unsupported architecture: {arch}")
            item = dict(source, arch=arch)
            toolchain = source["toolchain"].replace("-", "")
            item["id"] = f"{arch}-{source['name']}-broad-{toolchain}"
            if "optimization" in source:
                if source["optimization"] not in ("performance", "size"):
                    raise ValueError("optimization must be performance or size")
                item["id"] += "-" + source["optimization"]
            if source.get("clang_tools", "llvm") not in ("llvm", "gnu"):
                raise ValueError("clang_tools must be llvm or gnu")
            item["kconfig"] = configs.get(
                arch,
                source.get(
                    "kconfig", "multi_v7_defconfig" if arch == "arm32" else "defconfig"
                ),
            )
            for field in ("id", "directory", "name"):
                if item[field] in (".", "..") or not re.fullmatch(
                    r"[a-zA-Z0-9_.-]+", item[field]
                ):
                    raise ValueError(f"Unsafe experiment {field}: {item[field]}")
            result.append(item)
    if len({item["id"] for item in result}) != len(result):
        raise ValueError("Duplicate experiment IDs")
    return result


def paths(item, work, outputs):
    return {
        "source": work / item["directory"],
        "build": work / f"build-{item['id']}",
        "artifacts": work / "artifacts" / item["id"],
        "output": outputs / f"kernel-{item['id']}",
    }


def archive_existing(path):
    """Preserve stale results instead of silently overwriting or deleting them."""
    path = Path(path)
    if path.exists():
        suffix = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
        destination = path.with_name(f"{path.name}.previous-{suffix}")
        path.rename(destination)
        LOG.info("Preserved %s as %s", path, destination)


def ensure_clean(source):
    if git(source, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError(f"Tracked source changes in {source}; refusing to build")


def prepare_source(item, work):
    with resource_lock(work, f"source-{item['directory']}"):
        return _prepare_source(item, work)


def _prepare_source(item, work):
    root = work / item["directory"]
    lock_path = work / "collection-state" / "sources" / f"{item['directory']}.json"
    lock = read_json(lock_path) if lock_path.exists() else None
    if lock and (lock["url"] != item["url"] or lock.get("ref") != item.get("ref")):
        raise ValueError(
            f"Source specification changed: {lock_path}; use a new directory"
        )
    if not root.exists():
        root.mkdir(parents=True)
        git(root, "init", "-q")
        git(root, "remote", "add", "origin", item["url"])
    try:
        current = git(root, "rev-parse", "HEAD")
    except subprocess.CalledProcessError:
        current = None
    if lock:
        commit = lock["commit"]
    else:
        try:
            commit = git(root, "rev-parse", "--verify", f"{item['ref']}^{{commit}}")
        except subprocess.CalledProcessError:
            git(root, "fetch", "--depth=1", item["url"], item["ref"])
            commit = git(root, "rev-parse", "FETCH_HEAD^{commit}")
    if current is None:
        try:
            git(root, "cat-file", "-e", f"{commit}^{{commit}}")
        except subprocess.CalledProcessError:
            git(root, "fetch", "--depth=1", item["url"], commit)
        git(root, "checkout", "--detach", commit)
    elif current != commit:
        raise ValueError(
            f"{root} is at {current}, expected {commit}; use a separate checkout"
        )
    ensure_clean(root)
    if lock and commit != lock["commit"]:
        raise ValueError(f"Source checkout differs from immutable lock: {lock_path}")
    value = dict(url=item["url"], ref=item.get("ref"), commit=commit)
    write_json(lock_path, value)
    return value


def requested_config(config_dir):
    return read_config(config_dir / "broad.config")


def validate_configuration(item, locations, config_dir):
    """Check the resolved settings before compilation as well as after it."""
    config = read_config(locations["build"] / ".config")
    broad = requested_config(config_dir)
    mismatches = {
        key: {"requested": value, "actual": config.get(key, "n")}
        for key, value in broad.items()
        if config.get(key, "n") != value
    }
    if mismatches:
        raise ValueError(
            f"Broad settings did not resolve: {json.dumps(mismatches, sort_keys=True)}"
        )
    required = {
        "CONFIG_DEBUG_INFO": "y",
        "CONFIG_DEBUG_INFO_DWARF4": "y",
        "CONFIG_CC_OPTIMIZE_FOR_PERFORMANCE": (
            "n" if item.get("optimization") == "size" else "y"
        ),
    }
    if "optimization" in item:
        required["CONFIG_CC_OPTIMIZE_FOR_SIZE"] = (
            "y" if item["optimization"] == "size" else "n"
        )
    for key, value in required.items():
        if config.get(key, "n") != value:
            raise ValueError(f"Required extraction setting missing: {key}={value}")
    for key in (
        "CONFIG_DEBUG_INFO_SPLIT",
        "CONFIG_DEBUG_INFO_REDUCED",
        "CONFIG_DEBUG_INFO_BTF",
        "CONFIG_DEBUG_INFO_COMPRESSED",
        "CONFIG_LTO_CLANG_THIN",
        "CONFIG_LTO_CLANG_FULL",
        "CONFIG_RANDOMIZE_BASE",
    ):
        if config.get(key, "n") != "n":
            raise ValueError(f"Unexpected enabled baseline setting: {key}")
    if item["arch"] == "arm32" and config.get("CONFIG_THUMB2_KERNEL", "n") != "n":
        raise ValueError("This collection requires ARM-state ARM32 kernels")
    return config


def check_archive(archive, binary_id):
    try:
        with lzma.open(archive, "rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
    except (EOFError, lzma.LZMAError) as exc:
        raise ValueError(f"Archived vmlinux is truncated or corrupt: {exc}") from exc
    if actual != binary_id:
        raise ValueError("Archived vmlinux differs from build ELF")


def check_elf(elf, arch):
    from elftools.common.exceptions import ELFError
    from elftools.elf.elffile import ELFFile

    try:
        with Path(elf).open("rb") as handle:
            parsed = ELFFile(handle)
            expected = "EM_ARM" if arch == "arm32" else "EM_AARCH64"
            if parsed["e_machine"] != expected:
                raise ValueError("Unexpected ELF architecture")
            if any(
                parsed.get_section_by_name(name) is None
                for name in (".debug_info", ".debug_line", ".symtab")
            ):
                raise ValueError("ELF lacks required DWARF or symbol sections")
    except ELFError as exc:
        raise ValueError(f"Corrupt ELF: {exc}") from exc


def validate_build(item, locations, config_dir):
    """Validate a real completed build, including adopting pre-runner builds."""
    metadata = read_json(locations["artifacts"] / "metadata.json")
    if metadata.get("results", {}).get("status") != "PASS":
        raise ValueError("No successful completed TuxMake build")
    build_info = metadata["build"]
    target_arch = "armhf" if item["arch"] == "arm32" else "arm64"
    for actual, expected, label in (
        (build_info["target_arch"], target_arch, "architecture"),
        (build_info["toolchain"], item["toolchain"], "toolchain"),
        (build_info["kconfig"], item["kconfig"], "base configuration"),
        (
            build_source_revision(metadata),
            git(locations["source"], "rev-parse", "HEAD"),
            "source revision",
        ),
    ):
        if actual != expected:
            raise ValueError(f"Build {label} mismatch: {actual!r} != {expected!r}")
    ensure_clean(locations["source"])
    validate_configuration(item, locations, config_dir)
    if digest_file(locations["build"] / ".config") != digest_file(
        locations["artifacts"] / "config"
    ):
        raise ValueError("Build and archived configurations differ")
    elf = locations["build"] / "vmlinux"
    binary_id = digest_file(elf)
    archive = locations["artifacts"] / "vmlinux.xz"
    if archive.exists():
        check_archive(archive, binary_id)
    else:
        if digest_file(locations["artifacts"] / "vmlinux") != binary_id:
            raise ValueError("Archived vmlinux differs from build ELF")
    check_elf(elf, item["arch"])
    image = metadata["runtime"].get("image_digest") or metadata["runtime"]["image_name"]
    image_lock = (
        locations["artifacts"].parent.parent
        / "collection-state"
        / "images"
        / f"{'armhf' if item['arch'] == 'arm32' else 'arm64'}_{item['toolchain']}.json"
    )
    # A recorded build is validated against its lock when there is one, so
    # existing builds keep validating whatever the pin says. Only without a
    # lock is the pin the reference.
    if image_lock.exists():
        if image.split("@")[-1] != read_json(image_lock)["image"].split("@")[-1]:
            raise ValueError(
                "Build compiler container differs from the saved image lock"
            )
    else:
        pin = IMAGE_PINS.get((item["arch"], item["toolchain"]))
        if pin and image.split("@")[-1] != pin.split("@")[-1]:
            raise ValueError(
                f"{item['toolchain']} compiler container {image.split('@')[-1]} "
                f"differs from the pinned {pin.split('@')[-1]}"
            )
    return {
        "status": "PASS",
        "binary_id": binary_id,
        "kernel_config_sha256": digest_file(locations["build"] / ".config"),
        "metadata_sha256": digest_file(locations["artifacts"] / "metadata.json"),
        "all_broad_options_builtin": True,
        "archive_matches_build_elf": True,
        "config_matches_artifact": True,
        "container_image_digest": image,
    }


def resolve_image(item, work):
    arch = item["arch"]
    with resource_lock(work, f"image-{arch}-{item['toolchain']}"):
        return _resolve_image(item, work)


def _resolve_image(item, work):
    arch = "armhf" if item["arch"] == "arm32" else "arm64"
    tag = f"docker.io/tuxmake/{arch}_{item['toolchain']}:latest"
    pin = IMAGE_PINS.get((item["arch"], item["toolchain"]))
    lock_path = (
        work / "collection-state" / "images" / f"{arch}_{item['toolchain']}.json"
    )
    lock = read_json(lock_path) if lock_path.exists() else None
    if lock and lock["tag"] != tag:
        raise ValueError("Container tag differs from image lock")
    if pin:
        if lock and lock["image"].split("@")[-1] != pin.split("@")[-1]:
            raise ValueError(
                f"Image lock {lock_path} records {lock['image'].split('@')[-1]} "
                f"but the pinned digest is {pin.split('@')[-1]}"
            )
        return lock["image"] if lock else pin
    if lock:
        return lock["image"]
    raise ValueError(
        f"{item['toolchain']} for {item['arch']} is neither pinned in IMAGE_PINS "
        f"nor locked at {lock_path}; add a digest pin instead of pulling :latest"
    )


def build_experiment(item, locations, config_dir, work, tuxmake, jobs):
    image = resolve_image(item, work)
    for key in ("build", "artifacts", "output"):
        locations[key].mkdir(parents=True, exist_ok=True)
    # Preserve failed/interrupted logs. The partial object build can be resumed.
    if any(locations["artifacts"].iterdir()):
        archive_existing(locations["artifacts"])
        locations["artifacts"].mkdir()
    extra = locations["output"] / "platform.config"
    lines = []
    if item["arch"] == "arm32":
        lines.append("# CONFIG_THUMB2_KERNEL is not set")
    if "optimization" in item:
        size = item["optimization"] == "size"
        lines += [
            "# CONFIG_CC_OPTIMIZE_FOR_PERFORMANCE is not set"
            if size
            else "CONFIG_CC_OPTIMIZE_FOR_PERFORMANCE=y",
            "CONFIG_CC_OPTIMIZE_FOR_SIZE=y"
            if size
            else "# CONFIG_CC_OPTIMIZE_FOR_SIZE is not set",
        ]
    extra.write_text("\n".join(lines) + "\n")
    command = [
        tuxmake,
        "--directory",
        locations["source"],
        "--runtime",
        "docker",
        "--image",
        image,
        "--target-arch",
        "armhf" if item["arch"] == "arm32" else "arm64",
        "--toolchain",
        item["toolchain"],
        "--wrapper",
        "none",
        "--kconfig",
        item["kconfig"],
        "--kconfig-add",
        config_dir / "debug.config",
        "--kconfig-add",
        config_dir / "broad.config",
        "--kconfig-add",
        extra,
        "--environment",
        "KBUILD_BUILD_TIMESTAMP=@1731881708",
        "--environment",
        "KBUILD_BUILD_USER=tuxmake",
        "--environment",
        "KBUILD_BUILD_HOST=tuxmake",
        "--build-dir",
        locations["build"],
        "--output-dir",
        locations["artifacts"],
        "--jobs",
        str(jobs),
    ]
    if (
        item["toolchain"].startswith("clang")
        and item.get("clang_tools", "llvm") == "llvm"
    ):
        command += ["LLVM=1", "LLVM_IAS=1"]
    if item.get("clang_tools") == "gnu":
        # Early 5.x dtc declares yylloc in both generated lexer and parser.
        # Modern host compilers default to -fno-common; target flags stay intact.
        command += ["HOSTCFLAGS=-O2 -fcommon"]
    command += ["config", "default", "debugkernel"]
    env = dict(os.environ)
    configure = command[:-3] + ["config"]
    configure_output = locations["output"] / "configuration-artifacts"
    configure[configure.index("--output-dir") + 1] = configure_output
    write_json(
        locations["output"] / "build-command.json",
        {
            "argv": list(map(str, command)),
            "configure_argv": list(map(str, configure)),
            "base_image": image,
            "build_image": image,
            "image_registry": env.get("TUXMAKE_IMAGE_REGISTRY"),
            "extra_docker_arguments": env.get("TUXMAKE_DOCKER_RUN", ""),
            "experiment": item,
        },
    )
    # TuxMake 1.45 returns from Config.prepare() immediately if .config exists,
    # ignoring changed fragments. Preserve the old config and force generation
    # before every required retry; valid completed builds never reach this path.
    archive_existing(locations["build"] / ".config")
    archive_existing(configure_output)
    run(configure, env=env)
    validate_configuration(item, locations, config_dir)
    run(command, env=env)


def ensure_extraction(item, locations, config_dir):
    validation = validate_build(item, locations, config_dir)
    extraction = locations["output"] / "extraction"
    extractor_hash = digest_file(Path(__file__).with_name("extract_dwarf.py"))
    if extraction.exists():
        try:
            report = read_json(extraction / "report.json")
            previous = read_json(extraction / "validation.json")
            if (
                report["partial_run"] is not False
                or previous["extractor_sha256"] != extractor_hash
            ):
                raise ValueError("Partial extraction or changed extractor")
            loaded = load_build(extraction, locations["artifacts"] / "metadata.json")
            if (
                previous["functions_jsonl_sha256"]
                != loaded["summary"]["functions_sha256"]
            ):
                raise ValueError("Extraction contents changed after validation")
            LOG.info(
                "%s: reusing validated extraction (%s mappings)",
                item["id"],
                loaded["summary"]["accepted_mapping_rows"],
            )
            write_json(locations["output"] / "build-validation.json", validation)
            return
        except (OSError, KeyError, ValueError) as exc:
            LOG.info("%s: extraction needs refresh: %s", item["id"], exc)
            archive_existing(extraction)
    LOG.info("%s: extracting DWARF function mappings", item["id"])
    log = locations["output"] / "extraction.log"
    with log.open("w") as handle:
        run(
            [
                sys.executable,
                "-m",
                "ifce.processing.extract_dwarf",
                "--elf",
                locations["build"] / "vmlinux",
                "--source-root",
                locations["source"],
                "--build-root",
                locations["build"],
                "--output",
                extraction,
            ],
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
    loaded = load_build(extraction, locations["artifacts"] / "metadata.json")
    write_json(
        extraction / "validation.json",
        {
            "verified_rows": loaded["summary"]["accepted_mapping_rows"],
            "unique_entry_addresses": loaded["summary"]["accepted_mapping_rows"],
            "source_files_verified": loaded["summary"]["source_files"],
            "binary_id": loaded["summary"]["binary_id"],
            "functions_jsonl_sha256": loaded["summary"]["functions_sha256"],
            "extractor_sha256": extractor_hash,
            "checks": "ELF/config hashes, exact source bytes, source hashes, unique addresses, STT_FUNC names, executable ranges",
        },
    )
    write_json(locations["output"] / "build-validation.json", validation)


def csv_rows(path, rows, fieldnames):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def source_area(row):
    return (
        "generated_or_external"
        if Path(row["source_file"]).is_absolute()
        else row["source_file"].split("/")[0]
    )


def write_collection(items, work, outputs, config_dir):
    """Publish validated source and variant indexes for the collection."""
    outputs.mkdir(parents=True, exist_ok=True)
    destination = outputs / "kernel-broad-comparison"
    stage = Path(tempfile.mkdtemp(prefix=".kernel-broad-comparison-", dir=outputs))
    summaries, missing, invalid = [], [], []
    cumulative = set()
    total_rows = 0
    try:
        with (
            (stage / "source-groups.jsonl").open("w") as sources,
            (stage / "variant-index.jsonl").open("w") as variants,
        ):
            for item in items:
                locations = paths(item, work, outputs)
                extraction = locations["output"] / "extraction"
                if not extraction.exists():
                    missing.append(item["id"])
                    continue
                try:
                    validate_build(item, locations, config_dir)
                    validation = read_json(extraction / "validation.json")
                    if validation["extractor_sha256"] != digest_file(
                        Path(__file__).with_name("extract_dwarf.py")
                    ):
                        raise ValueError("Extractor changed; refresh extraction")
                    loaded = load_build(
                        extraction, locations["artifacts"] / "metadata.json"
                    )
                    if (
                        loaded["summary"]["functions_sha256"]
                        != validation["functions_jsonl_sha256"]
                    ):
                        raise ValueError("Function mappings changed after validation")
                except EXPERIMENT_ERRORS as exc:
                    invalid.append({"experiment": item["id"], "error": str(exc)})
                    continue
                groups = loaded["normalized"]
                new_groups = groups - cumulative
                by_area = Counter()
                seen = set()
                count = 0
                source_lines, variant_lines = [], []
                try:
                    # Buffer this experiment's rows so a failed check publishes none.
                    source_lines, variant_lines = [], []
                    with (extraction / "functions.jsonl").open() as handle:
                        for line in handle:
                            row = json.loads(line)
                            group = digest_bytes(
                                " ".join(row["source"].split()).encode()
                            )
                            if group not in cumulative and group not in seen:
                                source_lines.append(
                                    json.dumps(
                                        {
                                            "source_group_id": group,
                                            "source": row["source"],
                                            "summary": "",
                                            "representative_experiment": item["id"],
                                            "source_file": row["source_file"],
                                            "function_name": row["function_name"],
                                        }
                                    )
                                    + "\n"
                                )
                                by_area[source_area(row)] += 1
                            seen.add(group)
                            variant_lines.append(
                                json.dumps(
                                    {
                                        "source_group_id": group,
                                        "experiment": item["id"],
                                        **{
                                            key: row[key]
                                            for key in (
                                                "binary_id",
                                                "entry_address",
                                                "function_name",
                                                "source_file",
                                                "source_start_line",
                                            )
                                        },
                                    }
                                )
                                + "\n"
                            )
                            count += 1
                    if (
                        seen != groups
                        or count != loaded["summary"]["accepted_mapping_rows"]
                    ):
                        raise ValueError(
                            "Collection indexes disagree with validated extraction"
                        )
                except EXPERIMENT_ERRORS as exc:
                    invalid.append({"experiment": item["id"], "error": str(exc)})
                    continue
                sources.writelines(source_lines)
                variants.writelines(variant_lines)
                total_rows += count
                summary = {
                    "experiment": item["id"],
                    "family": item["family"],
                    "arch": item["arch"],
                    **loaded["summary"],
                    "additional_groups_in_collection_order": len(new_groups),
                    "cumulative_unique_groups": len(cumulative | groups),
                    "new_groups_by_source_area": dict(by_area),
                }
                summaries.append(summary)
                cumulative.update(groups)
                LOG.info(
                    "%s: %d mappings, %d additional source groups",
                    item["id"],
                    count,
                    len(new_groups),
                )
                del loaded
        summary = {
            "schema_version": 1,
            "complete": len(summaries) == len(items),
            "planned_experiments": len(items),
            "completed_experiments": len(summaries),
            "total_mapping_rows": total_rows,
            "unique_normalized_source_groups": len(cumulative),
            "grouping": "SHA-256 of whitespace-normalized source; comments retained",
            "index_sha256": {
                name: digest_file(stage / name)
                for name in ("source-groups.jsonl", "variant-index.jsonl")
            },
            "builds_in_collection_order": summaries,
            "missing_experiments": missing,
            "invalid_experiments": invalid,
            "limitations": [
                "Source coverage is not semantic novelty or retrieval accuracy.",
                "No Ghidra decompilation, module extraction, training pairs or train/test split yet.",
                "Incremental gains depend on manifest order.",
            ],
        }
        write_json(stage / "collection-summary.json", summary)
        fields = [
            "experiment",
            "family",
            "arch",
            "accepted_mapping_rows",
            "unique_normalized_source_groups",
            "additional_groups_in_collection_order",
            "cumulative_unique_groups",
        ]
        csv_rows(
            stage / "build-summary.csv",
            [{key: row[key] for key in fields} for row in summaries],
            fields,
        )
        lines = [
            "# Broad ARM kernel collection",
            "",
            f"Completed: **{len(summaries)} / {len(items)}** experiments.",
            f"Validated mappings: **{total_rows:,}**; unique normalized source groups: **{len(cumulative):,}**.",
            "",
            "| Experiment | Mappings | Unique groups | Added in collection order |",
            "| --- | ---: | ---: | ---: |",
        ]
        lines += [
            f"| {row['experiment']} | {row['accepted_mapping_rows']:,} | {row['unique_normalized_source_groups']:,} | {row['additional_groups_in_collection_order']:,} |"
            for row in summaries
        ]
        lines += ["", "## Pending experiments", ""] + [f"- {name}" for name in missing]
        lines += [f"- Invalid: {row['experiment']}: {row['error']}" for row in invalid]
        lines += [
            "",
            "`source-groups.jsonl` contains deduplicated sources with blank summaries; `variant-index.jsonl` preserves every mapped binary variant.",
            "These are source-to-binary mappings. Decompilation and grouped splitting remain separate steps.",
            "",
        ]
        (stage / "README.md").write_text("\n".join(lines))
        # The shell holds the collection lock. Publish only after all files are written.
        archive_existing(destination)
        stage.rename(destination)
        return summary
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def recorded_status(locations):
    """Cheap display only; resume decisions use full validation."""
    try:
        metadata = read_json(locations["artifacts"] / "metadata.json")
        build = metadata.get("results", {}).get("status", "INCOMPLETE")
    except (OSError, ValueError):
        build = "MISSING"
    extraction = (
        "present (validation pending)"
        if (locations["output"] / "extraction/report.json").is_file()
        else "missing"
    )
    return build, extraction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("plan", "run", "extract", "compare"), required=True
    )
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=Path(__file__).resolve().parents[3] / "scripts/kernel_dataset",
        help="Directory with broad-experiments.json and the config fragments",
    )
    parser.add_argument("--tuxmake", default="tuxmake")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--only", action="append", default=[])
    args = parser.parse_args()
    if args.jobs < 1 or args.parallel < 1:
        parser.error("--jobs and --parallel must be positive")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s"
    )
    args.config_dir = args.config_dir.resolve()
    items = experiments(args.config_dir / "broad-experiments.json")
    selected = [
        item
        for item in items
        if not args.only
        or any(fnmatch.fnmatchcase(item["id"], glob) for glob in args.only)
    ]
    if not selected:
        parser.error("--only patterns matched no experiments")
    args.work = args.work.expanduser().resolve()
    args.outputs = args.outputs.expanduser().resolve()
    if args.mode == "plan":
        for item in items:
            build, extraction = recorded_status(paths(item, args.work, args.outputs))
            print(
                f"{'*' if item in selected else ' '} {item['id']}: build={build}; extraction={extraction}"
            )
        print(
            f"Selected {len(selected)}/{len(items)} experiments; concurrency={args.parallel}, make jobs/build={args.jobs}."
        )
        print("No downloads or writes performed.")
        return 0
    failures = []
    if args.mode != "compare":

        def process(item):
            locations = paths(item, args.work, args.outputs)
            try:
                if args.mode == "run":
                    args.work.mkdir(parents=True, exist_ok=True)
                    source_identity = prepare_source(item, args.work)
                    locations["output"].mkdir(parents=True, exist_ok=True)
                    write_json(
                        locations["output"] / "source-provenance.json", source_identity
                    )
                    try:
                        validate_build(item, locations, args.config_dir)
                        LOG.info("%s: reusing completed build", item["id"])
                    except EXPERIMENT_ERRORS as exc:
                        LOG.info("%s: build required: %s", item["id"], exc)
                        with reserve_build_space(args.work):
                            build_experiment(
                                item,
                                locations,
                                args.config_dir,
                                args.work,
                                args.tuxmake,
                                args.jobs,
                            )
                elif not (locations["artifacts"] / "metadata.json").is_file():
                    LOG.info("%s: no build yet; skipping extraction", item["id"])
                    return None
                locations["output"].mkdir(parents=True, exist_ok=True)
                ensure_extraction(item, locations, args.config_dir)
                (locations["output"] / "last-failure.json").unlink(missing_ok=True)
            except EXPERIMENT_ERRORS as exc:
                LOG.error("%s: %s", item["id"], exc)
                failure = {"experiment": item["id"], "error": str(exc)}
                locations["output"].mkdir(parents=True, exist_ok=True)
                write_json(locations["output"] / "last-failure.json", failure)
                return failure
            return None

        # Workers spend most time in subprocesses. Each owns separate build,
        # artifact and extraction paths; shared checkouts/images have file locks.
        with ThreadPoolExecutor(max_workers=args.parallel) as executor:
            futures = [executor.submit(process, item) for item in selected]
            for future in as_completed(futures):
                failure = future.result()
                if failure:
                    failures.append(failure)
        write_json(
            args.outputs / "kernel-broad-run-status.json",
            {
                "failures": failures,
                "selected_experiments": [item["id"] for item in selected],
            },
        )
    summary = write_collection(items, args.work, args.outputs, args.config_dir)
    print(
        json.dumps(
            {
                key: summary[key]
                for key in (
                    "complete",
                    "completed_experiments",
                    "planned_experiments",
                    "total_mapping_rows",
                    "unique_normalized_source_groups",
                    "missing_experiments",
                    "invalid_experiments",
                )
            },
            indent=2,
        )
    )
    return 1 if failures or summary["invalid_experiments"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
