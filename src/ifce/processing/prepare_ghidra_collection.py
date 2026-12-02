# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The MITRE Corporation
"""Prepare local Ghidra bundles for the validated kernel collection."""

import argparse
import fcntl
import json
import logging
import shutil
from pathlib import Path

from ifce.processing.kernel_collection import (
    experiments,
    paths,
    validate_build,
    write_json,
)
from ifce.processing.prepare_ghidra_bundle import prepare, strip_tool_for
from ifce.processing.validate_kernel_build import (
    digest_file,
    load_build,
)

LOG = logging.getLogger(__name__)


def inventory(root):
    return {
        p.relative_to(root).as_posix(): digest_file(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p != root / "SHA256SUMS"
    }


def checksum_inventory(root):
    checks = inventory(root)
    (root / "SHA256SUMS").write_text(
        "".join(f"{value}  {key}\n" for key, value in checks.items())
    )
    return checks


def prepare_collection(work, outputs, repo, strip_tool, config_dir=None):
    config_dir = Path(config_dir) if config_dir else repo / "scripts/kernel_dataset"
    items = experiments(config_dir / "broad-experiments.json")
    collection = outputs / "kernel-broad-comparison"
    final_bundle = outputs / "kernel-broad-ghidra-transfer"
    if final_bundle.exists():
        raise ValueError(f"Output already exists: {final_bundle}")
    # Build beside the final location and rename on success, so a failure
    # never leaves a directory that blocks the retry.
    ghidra_bundle = outputs / "kernel-broad-ghidra-transfer.partial"
    shutil.rmtree(ghidra_bundle, ignore_errors=True)
    summary = json.loads((collection / "collection-summary.json").read_text())
    build_hashes = {
        row["experiment"]: row["functions_sha256"]
        for row in summary["builds_in_collection_order"]
    }
    if (
        not summary["complete"]
        or summary["completed_experiments"] != len(items)
        or build_hashes.keys() != {item["id"] for item in items}
    ):
        raise ValueError("Prepare only a complete collection matching the manifest")
    for name in ("source-groups.jsonl", "variant-index.jsonl"):
        if digest_file(collection / name) != summary["index_sha256"][name]:
            raise ValueError(f"Collection index checksum mismatch: {name}")
    try:
        ghidra_bundle.mkdir()
        shutil.copy2(repo / "LICENSE", ghidra_bundle / "IFCE-LICENSE")
        shutil.copy2(repo / "NOTICE", ghidra_bundle / "IFCE-NOTICE")
        manifest = {
            "format_version": 1,
            "function_seeding": True,
            "function_boundary_source": "DWARF address ranges",
            "unique_source_groups": summary["unique_normalized_source_groups"],
            "mapping_rows": summary["total_mapping_rows"],
            "builds": [],
        }
        source_hashes = {}
        for item in items:
            LOG.info("Validating and preparing %s", item["id"])
            locations = paths(item, work, outputs)
            validate_build(item, locations, config_dir)
            loaded = load_build(
                locations["output"] / "extraction",
                locations["artifacts"] / "metadata.json",
            )
            for name, checksum in loaded["report"]["source_files_sha256"].items():
                if name in source_hashes and source_hashes[name] != checksum:
                    raise ValueError("Conflicting source-file identities across builds")
                source_hashes[name] = checksum
            if loaded["summary"]["functions_sha256"] != build_hashes[item["id"]]:
                raise ValueError("Extraction changed after combined comparison")
            del loaded
            result = prepare(
                locations["build"] / "vmlinux",
                locations["output"] / "extraction",
                ghidra_bundle / "builds" / item["id"],
                strip_tool=strip_tool or strip_tool_for(item["arch"]),
                repo=repo,
                build_artifacts=locations["artifacts"],
            )
            manifest["builds"].append(
                {
                    "experiment": item["id"],
                    "family": item["family"],
                    "arch": item["arch"],
                    "mapped_functions": result["mapped_functions"],
                    "stripped_elf_bytes": result["stripped_elf_bytes"],
                }
            )
        write_json(ghidra_bundle / "collection-manifest.json", manifest)
        checksummed = len(checksum_inventory(ghidra_bundle))
        ghidra_bundle.rename(final_bundle)
        return {
            "status": "PASS",
            "bundle": str(final_bundle),
            "experiments": len(items),
            "checksummed_files": checksummed,
        }
    except BaseException:
        shutil.rmtree(ghidra_bundle, ignore_errors=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--config-dir",
        type=Path,
        help="Directory with broad-experiments.json and the config fragments "
        "(default: scripts/kernel_dataset); use the one the collection was built with",
    )
    parser.add_argument(
        "--strip-tool",
        help="Override the strip tool for every build (default: per experiment architecture)",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s"
    )
    repo = Path(__file__).resolve().parents[3]
    outputs = args.outputs.resolve()
    with (outputs / ".kernel-broad-runner.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = prepare_collection(
            args.work.expanduser().resolve(),
            outputs,
            repo,
            args.strip_tool,
            args.config_dir.resolve() if args.config_dir else None,
        )
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
