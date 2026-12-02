# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The MITRE Corporation
"""Verify Ghidra bundles and join decompilations to source mappings."""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    with Path(path).open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def source_group(source):
    # Match the guide's conservative whitespace-normalized duplicate policy.
    return hashlib.sha256(" ".join(source.split()).encode()).hexdigest()


def verify(bundle):
    bundle = Path(bundle).resolve()
    manifest = json.loads((bundle / "manifest.json").read_text())
    checked = 0
    for line in (bundle / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        path = (bundle / name).resolve()
        if not path.is_relative_to(bundle) or digest(path) != expected:
            raise ValueError(f"Checksum mismatch or unsafe path: {name}")
        checked += 1
    if checked == 0:
        raise ValueError("Empty checksum inventory")
    if digest(bundle / "input/vmlinux.stripped") != manifest["analysis_input_sha256"]:
        raise ValueError("Analysis ELF does not match manifest")
    if digest(bundle / "mapping/functions.jsonl") != manifest["functions_sha256"]:
        raise ValueError("Source mapping does not match manifest")
    return {"files_verified": checked, "binary_id": manifest["binary_id"]}


def join(bundle, decompiled, report_path, output):
    bundle, output = Path(bundle), Path(output)
    verify(bundle)
    if output.exists():
        raise ValueError("Use a new output directory; refusing to overwrite pairs")
    manifest = json.loads((bundle / "manifest.json").read_text())
    report = json.loads(Path(report_path).read_text())
    for key in ("binary_id", "analysis_input_sha256"):
        if report.get(key) != manifest[key]:
            raise ValueError(f"Ghidra report has the wrong {key}")
    if report.get("complete") is not True:
        raise ValueError("Ghidra export did not complete")
    if digest(decompiled) != report.get("output_sha256"):
        raise ValueError("Ghidra output checksum does not match its report")
    mapping = {}
    for row in read_jsonl(bundle / "mapping/functions.jsonl"):
        address = int(row["entry_address"], 16)
        if row["binary_id"] != manifest["binary_id"] or address in mapping:
            raise ValueError("Conflicting source mapping or wrong binary identity")
        mapping[address] = row
    statuses, seen, pairs = Counter(), set(), []
    for row in read_jsonl(decompiled):
        for key in ("binary_id", "analysis_input_sha256"):
            if row.get(key) != manifest[key]:
                raise ValueError(f"Ghidra row has the wrong {key}")
        address = int(row["entry_address"], 16)
        if address in seen or address not in mapping:
            raise ValueError("Duplicate or unmapped decompilation address")
        seen.add(address)
        status = row.get("status")
        if status not in {
            "success",
            "missing_function",
            "function_seeding_failed",
            "thunk",
            "decompilation_failed",
        }:
            raise ValueError(f"Unknown export status: {status}")
        statuses[status] += 1
        if status != "success":
            continue
        code = row.get("decompilation")
        if not isinstance(code, str) or not code.strip():
            raise ValueError("Successful export has no decompilation")
        pair = dict(mapping[address])
        pair.update(decompilation=code, summary="", entry_address=hex(address))
        pairs.append(pair)
    if len(seen) != report.get("attempted") or len(pairs) != report.get("successful"):
        raise ValueError("Export record counts do not match its completion report")
    if not pairs:
        raise ValueError("No successfully paired functions")
    pairs.sort(key=lambda row: int(row["entry_address"], 16))
    output.mkdir(parents=True)
    write_jsonl(output / "pairs.jsonl", pairs)
    # A deterministic small review set; manually check sizes and subsystems too.
    sample = random.Random(42).sample(pairs, min(200, len(pairs)))
    write_jsonl(output / "review-sample.jsonl", sample)
    result = {
        "binary_id": manifest["binary_id"],
        "mapping_rows": len(mapping),
        "attempted": len(seen),
        "paired": len(pairs),
        "statuses": dict(statuses),
        "export_limit": report.get("limit"),
        "pairs_sha256": digest(output / "pairs.jsonl"),
        "ghidra_version": report.get("ghidra_version"),
    }
    write_json(output / "join-report.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("verify")
    check.add_argument("bundle", type=Path)
    pair = commands.add_parser("join")
    pair.add_argument("--bundle", type=Path, required=True)
    pair.add_argument("--decompiled", type=Path, required=True)
    pair.add_argument("--report", type=Path, required=True)
    pair.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "verify":
        result = verify(args.bundle)
    else:
        result = join(args.bundle, args.decompiled, args.report, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
