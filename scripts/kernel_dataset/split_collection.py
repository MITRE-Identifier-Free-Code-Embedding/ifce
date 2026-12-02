# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The MITRE Corporation
"""Split the combined kernel corpus while retaining all successful variants."""

import argparse
import hashlib
import json
import random
import re
import tempfile
from bisect import bisect_left
from collections import Counter
from contextlib import ExitStack
from itertools import accumulate
from pathlib import Path, PurePosixPath

from dataset_tools import source_group, write_json
from datasets import Dataset, DatasetDict, load_from_disk
from datasets.arrow_writer import ArrowWriter

SPLITS = ("train", "validation", "test")
QUALITY_MARKERS = {
    "warning_comment": re.compile(r"/\*\s*WARNING:"),
    "unrecovered_jump_table": re.compile(r"WARNING: Could not recover jumptable"),
    "bad_instruction_halt": re.compile(r"\bhalt_baddata\s*\("),
    "unrecovered_register_value": re.compile(r"\bunaff_[A-Za-z0-9_]+"),
}


def pairs(path):
    with path.open("rb") as stream:
        for raw in stream:
            yield raw, json.loads(raw)


def find_root(parents, group):
    while group != parents[group]:
        parents[group] = parents[parents[group]]
        group = parents[group]
    return group


def index_pairs(corpus, reports):
    """Connect exact-source groups through their file/function names."""
    parents, lineages = {}, {}
    counts, quality, builds = Counter(), Counter(), Counter()
    hashes = {binary: hashlib.sha256() for binary in reports}
    input_digest = hashlib.sha256()
    for raw, row in pairs(corpus / "combined-pairs.jsonl"):
        binary = row["binary_id"]
        hashes[binary].update(raw)
        input_digest.update(raw)
        builds[binary] += 1
        if not row["source"].strip() or not row["decompilation"].strip():
            raise ValueError(f"Empty pair for {binary} at {row['entry_address']}")
        group = source_group(row["source"])
        lineage = (str(PurePosixPath(row["source_file"])), row["function_name"])
        parents.setdefault(group, group)
        related = lineages.setdefault(lineage, group)
        left, right = sorted((find_root(parents, group), find_root(parents, related)))
        parents[right] = left
        counts[group] += 1
        quality.update(
            name
            for name, marker in QUALITY_MARKERS.items()
            if marker.search(row["decompilation"])
        )

    for binary, (_, report) in reports.items():
        if (
            report["export_limit"] != 0
            or report["attempted"] != report["mapping_rows"]
            or report["paired"] != builds[binary]
            or report["pairs_sha256"] != hashes[binary].hexdigest()
        ):
            raise ValueError(f"Combined pairs differ from the full join for {binary}")

    families = {group: find_root(parents, group) for group in parents}
    family_rows = Counter()
    for group, count in counts.items():
        family_rows[families[group]] += count
    return families, family_rows, input_digest.hexdigest(), quality


def assign_families(family_rows, validation_fraction, test_fraction, seed):
    families = sorted(family_rows)
    if len(families) < len(SPLITS):
        raise ValueError("Need at least three source function families")
    random.Random(seed).shuffle(families)
    cumulative = list(accumulate((family_rows[f] for f in families), initial=0))

    def cut(fraction, lower, upper):
        target = cumulative[-1] * fraction
        higher = min(bisect_left(cumulative, target, lower, upper + 1), upper)
        lower = max(lower, higher - 1)
        return min((lower, higher), key=lambda i: abs(cumulative[i] - target))

    test_end = cut(test_fraction, 1, len(families) - 2)
    val_end = cut(test_fraction + validation_fraction, test_end + 1, len(families) - 1)
    return {
        family: name
        for name, section in (
            ("test", families[:test_end]),
            ("validation", families[test_end:val_end]),
            ("train", families[val_end:]),
        )
        for family in section
    }


def write_splits(corpus, stage, reports, families, assignments, expected, checksum):
    counts = Counter()
    actual_digest = hashlib.sha256()
    paths = {name: stage / f"{name}.arrow" for name in SPLITS}
    with ExitStack() as stack:
        writers = {
            name: stack.enter_context(ArrowWriter(path=str(path)))
            for name, path in paths.items()
        }
        for raw, row in pairs(corpus / "combined-pairs.jsonl"):
            actual_digest.update(raw)
            group = source_group(row["source"])
            family = families[group]
            name = assignments[family]
            index = counts[name]
            counts[name] += 1
            writers[name].write(
                dict(
                    row,
                    experiment=reports[row["binary_id"]][0],
                    source_group_id=group,
                    source_family_id=family,
                    function_id=index,
                    source_id=index,
                    decompilation_id=expected[name] + index,
                )
            )
        for writer in writers.values():
            writer.finalize()

    if counts != expected or actual_digest.hexdigest() != checksum:
        raise ValueError("The combined input changed between passes")

    datasets = DatasetDict(
        {name: Dataset.from_file(str(p)) for name, p in paths.items()}
    )
    datasets.save_to_disk(str(stage / "dataset"))


def verify_splits(path, families, assignments, expected):
    saved = load_from_disk(str(path))
    if set(saved) != set(SPLITS):
        raise ValueError("Saved dataset is missing a partition")
    checked = set()
    for name in SPLITS:
        partition = saved[name]
        if len(partition) != expected[name]:
            raise ValueError(f"Unexpected saved row count for {name}")
        columns = partition.select_columns(["source_group_id", "source_family_id"])
        for batch in columns.iter(batch_size=8192):
            for group, family in zip(
                batch["source_group_id"], batch["source_family_id"], strict=True
            ):
                if families[group] != family or assignments[family] != name:
                    raise ValueError(f"Source family leaked into {name}: {family}")
                checked.add(group)
    if checked != families.keys():
        raise ValueError("Some source groups are missing from the saved dataset")


def split_collection(corpus, output, validation_fraction, test_fraction, seed):
    if not (0 < validation_fraction and 0 < test_fraction < 1 - validation_fraction):
        raise ValueError(
            "Validation and test fractions must be positive and sum to less than one"
        )
    if output.exists():
        raise FileExistsError(output)
    reports = {}
    for build in sorted((corpus / "builds").iterdir()):
        if build.is_dir():
            report = json.loads(
                (build / "work/pairs-full/join-report.json").read_text()
            )
            if report["binary_id"] in reports:
                raise ValueError(f"Duplicate binary ID in {build}")
            reports[report["binary_id"]] = (build.name, report)
    if not reports:
        raise ValueError("No full join reports found")

    families, family_rows, checksum, quality = index_pairs(corpus, reports)
    assignments = assign_families(family_rows, validation_fraction, test_fraction, seed)
    expected = Counter()
    for family, count in family_rows.items():
        expected[assignments[family]] += count
    group_counts = Counter(assignments[family] for family in families.values())
    family_counts = Counter(assignments.values())
    result = {
        "seed": seed,
        "input_sha256": checksum,
        "builds": len(reports),
        "input_rows": expected.total(),
        "grouping": "Connected components of whitespace-normalized source hashes and repository-relative file/function-name lineages",
        "quality_flags": {name: quality[name] for name in QUALITY_MARKERS},
        "largest_family_rows": max(family_rows.values()),
        "splits": {
            name: {
                "pairs": expected[name],
                "exact_source_groups": group_counts[name],
                "source_families": family_counts[name],
                "target_fraction": fraction,
            }
            for name, fraction in (
                ("train", 1 - validation_fraction - test_fraction),
                ("validation", validation_fraction),
                ("test", test_fraction),
            )
        },
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".kernel-split-", dir=output.parent
    ) as temp:
        stage = Path(temp)
        write_splits(corpus, stage, reports, families, assignments, expected, checksum)
        dataset = stage / "dataset"
        verify_splits(dataset, families, assignments, expected)
        write_json(dataset / "split-manifest.json", result)
        dataset.rename(output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-fraction", type=float, default=0.0095)
    parser.add_argument("--test-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = split_collection(
        args.corpus,
        args.output,
        args.validation_fraction,
        args.test_fraction,
        args.seed,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
