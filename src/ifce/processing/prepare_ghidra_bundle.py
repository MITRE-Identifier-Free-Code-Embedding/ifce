# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The MITRE Corporation
"""Prepare a verified stripped kernel and its source mappings for Ghidra."""

import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from ifce.processing.validate_kernel_build import build_source_revision

STRIP_TOOLS = {
    "arm32": "arm-linux-gnueabihf-strip",
    "arm64": "aarch64-linux-gnu-strip",
}


def strip_tool_for(arch):
    """Return the cross strip tool for an experiment architecture."""
    try:
        return STRIP_TOOLS[arch]
    except KeyError:
        raise ValueError(f"No strip tool known for architecture: {arch!r}") from None


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def section_inventory(path):
    from elftools.elf.elffile import ELFFile

    with Path(path).open("rb") as handle:
        elf = ELFFile(handle)
        allocated, forbidden = {}, []
        for section in elf.iter_sections():
            if section.name.startswith(
                (".debug", ".zdebug", ".BTF")
            ) or section.name in {
                ".symtab",
                ".gnu_debuglink",
                ".gnu_debugaltlink",
                ".gnu_debugdata",
                ".gdb_index",
            }:
                forbidden.append(section.name)
            if section["sh_type"] == "SHT_DYNSYM" and any(
                symbol.name for symbol in section.iter_symbols()
            ):
                forbidden.append(section.name)
            if section["sh_flags"] & 2:  # SHF_ALLOC
                allocated[section.name] = {
                    "address": hex(section["sh_addr"]),
                    "size": section["sh_size"],
                    "flags": section["sh_flags"],
                    "type": section["sh_type"],
                    "sha256": None
                    if section["sh_type"] == "SHT_NOBITS"
                    else hashlib.sha256(section.data()).hexdigest(),
                }
        return {
            "machine": elf["e_machine"],
            "entry": hex(elf["e_entry"]),
            "sections": allocated,
            "forbidden": forbidden,
        }


def verify_stripped(original, stripped):
    before, after = section_inventory(original), section_inventory(stripped)
    if (before["machine"], before["entry"]) != (after["machine"], after["entry"]):
        raise ValueError("Stripping changed the ELF architecture or entry point")
    if after["forbidden"]:
        raise ValueError(
            f"Stripped ELF retains symbols/debug metadata: {after['forbidden']}"
        )
    expected = {
        name: section
        for name, section in before["sections"].items()
        if name != ".note.gnu.build-id"
    }
    if expected != after["sections"]:
        raise ValueError(
            "Stripping changed a loaded section's address, size, flags, type, or contents"
        )
    return {
        "machine": after["machine"],
        "elf_entry": after["entry"],
        "verified_loaded_sections": after["sections"],
    }


def write_function_boundaries(rows, output):
    """Write address-only DWARF bodies; end addresses remain exclusive."""
    with Path(output).open("w") as handle:
        for row in rows:
            entry = int(row["entry_address"], 16)
            ranges = row["address_ranges"]
            if not ranges or any(
                int(r["end"], 16) <= int(r["start"], 16) for r in ranges
            ):
                raise ValueError("Invalid function address ranges")
            if not any(
                int(r["start"], 16) <= entry < int(r["end"], 16) for r in ranges
            ):
                raise ValueError("Function entry is outside its address ranges")
            handle.write(
                json.dumps(
                    {
                        "entry_address": row["entry_address"],
                        "address_ranges": [
                            {"start": r["start"], "end": r["end"]} for r in ranges
                        ],
                    }
                )
                + "\n"
            )


def prepare(elf, extraction, output, *args, **kwargs):
    """Build a bundle in a private temporary sibling, then rename it into place.

    Every call uses its own directory and only ever removes that one, so
    concurrent calls cannot delete each other's output.
    """
    output = Path(output).resolve()
    if output.exists():
        raise ValueError(
            "Use a new output location; refusing to overwrite Ghidra bundle files"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=output.parent, prefix=f"{output.name}.partial-"))
    try:
        result = _prepare(elf, extraction, work, *args, **kwargs)
        work.rename(output)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return {**result, "bundle": str(output)}


def _prepare(
    elf,
    extraction,
    output,
    strip_tool,
    repo=None,
    build_artifacts=None,
):
    elf, extraction, output = (
        Path(elf).resolve(),
        Path(extraction).resolve(),
        Path(output).resolve(),
    )
    repo = Path(repo).resolve() if repo else Path(__file__).resolve().parents[3]
    report = json.loads((extraction / "report.json").read_text())
    if report.get("partial_run") is not False:
        raise ValueError("Use a complete extraction, not a limited smoke test")
    binary_id = digest(elf)
    if binary_id != report["binary_id"]:
        raise ValueError("ELF hash does not match the source extraction")
    rows = [
        json.loads(line)
        for line in (extraction / "functions.jsonl").read_text().splitlines()
        if line.strip()
    ]
    addresses = []
    for row in rows:
        if (
            row.get("binary_id") != binary_id
            or not isinstance(row.get("source"), str)
            or not row["source"].strip()
        ):
            raise ValueError("Invalid source mapping or mixed binary identities")
        addresses.append(int(row["entry_address"], 16))
    if (
        not addresses
        or len(addresses) != len(set(addresses))
        or len(rows) != report["counts"]["accepted"]
    ):
        raise ValueError(
            "Mapping entries are empty, duplicated, or inconsistent with the report"
        )
    output.mkdir(parents=True, exist_ok=True)
    for name in ("input", "mapping", "provenance"):
        (output / name).mkdir()
    stripped = output / "input/vmlinux.stripped"
    shutil.copyfile(elf, stripped)
    subprocess.run(
        [
            strip_tool,
            "--strip-all",
            "--remove-section=.note.gnu.build-id",
            "--remove-section=.gnu_debuglink",
            "--remove-section=.gnu_debugaltlink",
            "--remove-section=.gnu_debugdata",
            "--remove-section=.gdb_index",
            str(stripped),
        ],
        check=True,
    )
    verification = verify_stripped(elf, stripped)
    shutil.copy2(extraction / "functions.jsonl", output / "mapping/functions.jsonl")
    for name in ("report.json", "rejected.jsonl", "validation.json"):
        if (extraction / name).is_file():
            shutil.copy2(extraction / name, output / "provenance" / name)
    (output / "input/entrypoints.txt").write_text(
        "".join(f"{address:#x}\n" for address in sorted(addresses))
    )
    write_function_boundaries(rows, output / "input/function-boundaries.jsonl")
    scripts = output / "scripts"
    scripts.mkdir()
    for name in (
        "dataset_tools.py",
        "run_ghidra.sh",
        "DisableDebugInfo.java",
        "SeedMappedFunctions.java",
        "ExportMappedFunctions.java",
    ):
        shutil.copy2(repo / "scripts/kernel_dataset" / name, scripts / name)
    shutil.copy2(repo / "LICENSE", output / "provenance/IFCE-LICENSE")
    shutil.copy2(repo / "NOTICE", output / "provenance/IFCE-NOTICE")
    source_root = Path(report["source_root"])
    source_provenance = extraction.parent / "source-provenance.json"
    source_record = (
        json.loads(source_provenance.read_text()) if source_provenance.exists() else {}
    )
    for name in (
        "source-provenance.json",
        "build-validation.json",
        "build-command.json",
    ):
        if (extraction.parent / name).is_file():
            shutil.copy2(extraction.parent / name, output / "provenance" / name)
    if (source_root / "COPYING").is_file():
        shutil.copy2(source_root / "COPYING", output / "provenance/KERNEL-COPYING")
    if (source_root / "LICENSES").is_dir():
        shutil.copytree(source_root / "LICENSES", output / "provenance/KERNEL-LICENSES")
    if report.get("build_root"):
        config = Path(report["build_root"]) / ".config"
        if config.is_file():
            if digest(config) != report.get("kernel_config_sha256"):
                raise ValueError("Kernel config changed since extraction")
            shutil.copy2(config, output / "provenance/kernel.config")
    build_metadata = None
    if build_artifacts:
        build_artifacts = Path(build_artifacts)
        build_metadata = json.loads((build_artifacts / "metadata.json").read_text())
        if (
            report["source_git_revision"]
            and build_source_revision(build_metadata) != report["source_git_revision"]
        ):
            raise ValueError("TuxMake metadata references a different kernel commit")
        if (
            report.get("kernel_config_sha256")
            and (build_artifacts / "config").is_file()
        ):
            if digest(build_artifacts / "config") != report["kernel_config_sha256"]:
                raise ValueError("TuxMake artifact config does not match extraction")
        provenance = output / "provenance/tuxmake"
        provenance.mkdir()
        for name in ("metadata.json", "reproducer.sh", "build.log", "build-debug.log"):
            if (build_artifacts / name).is_file():
                shutil.copy2(build_artifacts / name, provenance / name)
    manifest = {
        "format_version": 1,
        "binary_id": binary_id,
        "analysis_input_sha256": digest(stripped),
        "functions_sha256": digest(output / "mapping/functions.jsonl"),
        "mapped_functions": len(rows),
        "source_git_revision": report["source_git_revision"],
        "source_repository": source_record.get("url")
        or ((build_metadata or {}).get("git") or {}).get("git_url"),
        "source_revision_origin": "git",
        "source_provenance": source_record,
        "original_elf_bytes": elf.stat().st_size,
        "stripped_elf_bytes": stripped.stat().st_size,
        "debug_elf_included": False,
        "function_seeding": True,
        "function_boundaries_sha256": digest(
            output / "input/function-boundaries.jsonl"
        ),
        "function_boundary_source": "DWARF address ranges; no names or types",
        "container_image_digest": (
            build_metadata.get("runtime", {}).get("image_digest")
            or build_metadata.get("runtime", {}).get("image_name")
        )
        if build_metadata
        else None,
        "verification": verification,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    files = sorted(path for path in output.rglob("*") if path.is_file())
    (output / "SHA256SUMS").write_text(
        "".join(
            f"{digest(path)}  {path.relative_to(output).as_posix()}\n" for path in files
        )
    )
    return {
        "bundle": str(output),
        "mapped_functions": len(rows),
        "stripped_elf_bytes": stripped.stat().st_size,
        "verified_loaded_sections": len(verification["verified_loaded_sections"]),
    }
