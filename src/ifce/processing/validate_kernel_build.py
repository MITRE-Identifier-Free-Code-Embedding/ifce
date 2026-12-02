# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The MITRE Corporation
"""Validate kernel build provenance and extracted function mappings."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def digest_bytes(content):
    return hashlib.sha256(content).hexdigest()


def digest_file(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def build_source_revision(metadata):
    commit = (metadata.get("git") or {}).get("git_commit")
    if not commit:
        raise ValueError("TuxMake Git metadata missing the source commit")
    return commit


def read_config(path):
    result = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith("CONFIG_") and "=" in line:
            key, value = line.split("=", 1)
            result[key] = value
        elif line.startswith("# CONFIG_") and line.endswith(" is not set"):
            result[line[2:-11]] = "n"
    return result


def code_inventory(path):
    from elftools.elf.elffile import ELFFile

    with Path(path).open("rb") as handle:
        elf = ELFFile(handle)
        sections = [
            (
                section["sh_addr"],
                section["sh_addr"] + section["sh_size"],
            )
            for section in elf.iter_sections()
            if section["sh_flags"] & 6 == 6 and section["sh_size"]
        ]
        table = elf.get_section_by_name(".symtab")
        symbols = defaultdict(set)
        if table is None:
            raise ValueError("Use an unstripped ELF with .symtab")
        for symbol in table.iter_symbols():
            if (
                symbol["st_info"]["type"] == "STT_FUNC"
                and symbol["st_shndx"] != "SHN_UNDEF"
            ):
                symbols[symbol["st_value"]].add(symbol.name)
        return sections, symbols, elf["e_machine"]


def validate_code_ranges(row, sections):
    ranges = row["address_ranges"]
    if not ranges:
        raise ValueError("Empty mapped code range")
    for item in ranges:
        start, end = int(item["start"], 16), int(item["end"], 16)
        if sum(low <= start < end <= high for low, high in sections) != 1:
            raise ValueError("Mapped code range is not in one executable section")


def load_build(extraction, metadata_path):
    extraction, metadata_path = Path(extraction), Path(metadata_path)
    report = json.loads((extraction / "report.json").read_text())
    metadata = json.loads(metadata_path.read_text())
    if report.get("partial_run") is not False:
        raise ValueError("Validation requires complete extractions")
    if metadata["results"]["status"] != "PASS":
        raise ValueError("TuxMake build did not pass")
    revision = build_source_revision(metadata)
    if report["source_git_revision"] != revision:
        raise ValueError(
            "Extraction and build metadata reference different source commits"
        )
    elf = Path(report["elf_path"])
    if digest_file(elf) != report["binary_id"]:
        raise ValueError("ELF hash does not match extraction")
    config_path = Path(report["build_root"]) / ".config"
    if digest_file(config_path) != report["kernel_config_sha256"]:
        raise ValueError("Build configuration changed after extraction")
    artifact_config = metadata_path.parent / "config"
    if (
        artifact_config.exists()
        and digest_file(artifact_config) != report["kernel_config_sha256"]
    ):
        raise ValueError("TuxMake configuration does not match extraction")
    sections, symbols, machine = code_inventory(elf)
    normalized, entries = set(), set()
    counts = Counter()
    source_cache = {}
    with (extraction / "functions.jsonl").open() as handle:
        for line in handle:
            row = json.loads(line)
            entry = int(row["entry_address"], 16)
            if row["binary_id"] != report["binary_id"] or entry in entries:
                raise ValueError("Duplicate mapping entry or wrong binary identity")
            entries.add(entry)
            if row["function_name"] not in symbols.get(entry, set()):
                raise ValueError("Mapped name does not match ELF function symbol")
            path = row["source_path"]
            if path not in source_cache:
                content = Path(path).read_bytes()
                if digest_bytes(content) != row["source_file_sha256"]:
                    raise ValueError(f"Source file changed after extraction: {path}")
                source_cache[path] = content
            source = row["source"].encode()
            if (
                source
                != source_cache[path][row["source_start_byte"] : row["source_end_byte"]]
            ):
                raise ValueError("Mapped snippet differs from original source bytes")
            validate_code_ranges(row, sections)
            normalized.add(digest_bytes(" ".join(row["source"].split()).encode()))
            counts[row["source_file"].split("/")[0]] += 1
    if len(entries) != report["counts"]["accepted"]:
        raise ValueError("Mapping count differs from extraction report")
    return {
        "report": report,
        "normalized": normalized,
        "summary": {
            "binary_id": report["binary_id"],
            "source_git_revision": report["source_git_revision"],
            "source_revision_origin": "tuxmake_git",
            "functions_sha256": digest_file(extraction / "functions.jsonl"),
            "metadata_sha256": digest_file(metadata_path),
            "extractor_dependency_versions": report["versions"],
            "compiler": metadata["compiler"]["version_full"],
            "machine": machine,
            "elf_bytes": elf.stat().st_size,
            "defined_function_entry_addresses": len(symbols),
            "accepted_mapping_rows": len(entries),
            "unique_normalized_source_groups": len(normalized),
            "source_files": len(source_cache),
            "subsystems": dict(counts),
            "extraction_counts": report["counts"],
            "rejection_reasons": report["rejection_reasons"],
            "container_image_digest": metadata["runtime"].get("image_digest")
            or metadata["runtime"].get("image_name"),
            "tools": metadata.get("tools", {}),
        },
    }
