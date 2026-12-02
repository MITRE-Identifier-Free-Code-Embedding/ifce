# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The MITRE Corporation
"""Conservative DWARF-to-C mapping for linked ELF files (no ML dependencies).

Run ``python -m ifce.processing.extract_dwarf --help``. Install the ``extract``
extra, or install pyelftools, tree-sitter, and tree-sitter-c in a small venv.
"""

import argparse
import bisect
import gc
import hashlib
import importlib.metadata
import json
import logging
import subprocess
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

LOG = logging.getLogger(__name__)


class Rejected(ValueError):
    """A function cannot be paired confidently."""


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def text(value):
    return (
        value.decode("utf-8", errors="surrogateescape")
        if isinstance(value, bytes)
        else str(value)
    )


def inherited(die, name, visited=None):
    """Return (attribute, owning DIE), preserving the file-table CU context."""
    visited = set() if visited is None else visited
    key = (die.cu.cu_offset, die.offset)
    if key in visited:
        return None
    visited.add(key)
    if name in die.attributes:
        return die.attributes[name], die
    for reference in ("DW_AT_abstract_origin", "DW_AT_specification"):
        if reference in die.attributes:
            result = inherited(die.get_DIE_from_attribute(reference), name, visited)
            if result is not None:
                return result
    return None


def address_ranges(die, dwarf):
    """Decode concrete PC ranges; never inherit code ranges from abstract DIEs."""
    from elftools.dwarf.descriptions import describe_form_class

    attrs = die.attributes
    if "DW_AT_ranges" in attrs:
        lists = dwarf.range_lists()
        if lists is None:
            raise Rejected("missing_range_section")
        top = die.cu.get_top_DIE().attributes
        base = top["DW_AT_low_pc"].value if "DW_AT_low_pc" in top else 0
        ranges = []
        for entry in lists.get_range_list_at_offset(
            attrs["DW_AT_ranges"].value, cu=die.cu
        ):
            if hasattr(entry, "base_address"):
                base = entry.base_address
            else:
                offset = 0 if entry.is_absolute else base
                ranges.append((offset + entry.begin_offset, offset + entry.end_offset))
    elif "DW_AT_low_pc" in attrs and "DW_AT_high_pc" in attrs:
        low = attrs["DW_AT_low_pc"].value
        high_attr = attrs["DW_AT_high_pc"]
        kind = describe_form_class(high_attr.form)
        if kind not in ("address", "constant"):
            raise Rejected("unsupported_high_pc")
        high = high_attr.value + (low if kind == "constant" else 0)
        ranges = [(low, high)]
    else:
        return []
    if any(low < 0 or high < low for low, high in ranges):
        raise Rejected("invalid_address_range")
    # Empty linker-discarded ranges do not describe emitted instructions.
    return sorted(set((low, high) for low, high in ranges if high > low))


def declaration_path(owner, index, dwarf):
    """Resolve a decl_file in its owning CU (DWARF 4 and 5 use different indices)."""
    cu = owner.cu
    line = dwarf.line_program_for_CU(cu)
    if line is None:
        raise Rejected("missing_file_table")
    version = line.header.version
    file_index = index - 1 if version < 5 else index
    files = line.header.file_entry
    if file_index < 0 or file_index >= len(files):
        raise Rejected("invalid_file_index")
    entry = files[file_index]
    name = Path(text(entry.name))
    top = cu.get_top_DIE().attributes
    comp_dir = (
        Path(text(top["DW_AT_comp_dir"].value))
        if "DW_AT_comp_dir" in top
        else Path(".")
    )
    if name.is_absolute():
        return name, comp_dir
    directory_index = entry.dir_index
    directories = line.header.include_directory
    if version < 5 and directory_index == 0:
        directory = comp_dir
    else:
        position = directory_index - 1 if version < 5 else directory_index
        if position < 0 or position >= len(directories):
            raise Rejected("invalid_directory_index")
        directory = Path(text(directories[position]))
        if not directory.is_absolute():
            directory = comp_dir / directory
    return directory / name, comp_dir


class SourceResolver:
    def __init__(self, source_root, build_root=None, path_maps=()):
        self.source_root = Path(source_root).resolve()
        self.roots = [self.source_root]
        if build_root:
            self.roots.append(Path(build_root).resolve())
        self.path_maps = sorted(
            path_maps, key=lambda pair: len(str(pair[0])), reverse=True
        )

    def remap(self, path):
        for old, new in self.path_maps:
            if path.is_relative_to(old):
                return new / path.relative_to(old)
        return path

    def resolve(self, raw_path):
        path = self.remap(Path(raw_path))
        # Never search by basename: repeated kernel filenames are common.
        candidates = (
            [path] if path.is_absolute() else [root / path for root in self.roots]
        )
        matches = {
            candidate.resolve()
            for candidate in candidates
            if candidate.is_file()
            and any(candidate.resolve().is_relative_to(root) for root in self.roots)
        }
        if not matches:
            raise Rejected("source_not_found_in_roots")
        if len(matches) != 1:
            raise Rejected("ambiguous_source_path")
        result = matches.pop()
        if result.suffix.lower() not in (".c", ".h"):
            raise Rejected("not_c_source")
        return result


class SourceIndex:
    """Cache only extracted definition metadata, not large syntax trees."""

    def __init__(self):
        import tree_sitter_c
        from tree_sitter import Language, Parser

        self.parser = Parser(Language(tree_sitter_c.language()))
        self.file_hashes = {}
        self.definitions = lru_cache(maxsize=128)(self._definitions)

    def _definitions(self, path):
        content = path.read_bytes()
        self.file_hashes[str(path)] = hashlib.sha256(content).hexdigest()
        tree = self.parser.parse(content)
        definitions = []
        stack = [(tree.root_node, False)]
        while stack:
            node, bad_parent = stack.pop()
            bad_parent = bad_parent or node.type == "ERROR" or node.is_missing
            if node.type != "function_definition":
                stack.extend(
                    (child, bad_parent) for child in reversed(node.named_children)
                )
                continue
            declarator = node.child_by_field_name("declarator")
            body = node.child_by_field_name("body")
            name_node = declarator
            while name_node is not None and name_node.type != "identifier":
                name_node = name_node.child_by_field_name("declarator")
            if name_node is None or body is None:
                continue
            # An annotation macro can make the parser start halfway through a
            # signature. Such snippets are not complete source definitions.
            line_start = content.rfind(b"\n", 0, node.start_byte) + 1
            partial_prefix = bool(content[line_start : node.start_byte].strip())
            previous = node.prev_named_sibling
            while previous is not None and previous.type == "comment":
                previous = previous.prev_named_sibling
            # A multiline annotation prefix can become a separate malformed
            # declaration while the following function node looks error-free.
            partial_prefix |= previous is not None and previous.has_error
            clean = not (bad_parent or node.has_error or partial_prefix)
            definitions.append(
                {
                    "name": content[name_node.start_byte : name_node.end_byte].decode(
                        "utf-8"
                    ),
                    "start_line": node.start_point.row + 1,
                    "signature_end_line": body.start_point.row + 1,
                    "end_line": node.end_point.row + 1,
                    "start_byte": node.start_byte,
                    "end_byte": node.end_byte,
                    "clean": clean,
                }
            )
        return content, definitions

    def extract(self, path, name, line):
        content, definitions = self.definitions(path)
        matches = [
            item
            for item in definitions
            if item["name"] == name
            and item["start_line"] <= line <= item["signature_end_line"]
        ]
        if not matches:
            raise Rejected("definition_not_found")
        if len(matches) != 1:
            raise Rejected("ambiguous_definition")
        item = matches[0]
        if not item["clean"]:
            raise Rejected("source_parse_error_or_partial_signature")
        try:
            source = content[item["start_byte"] : item["end_byte"]].decode("utf-8")
        except UnicodeDecodeError as error:
            raise Rejected("source_not_utf8") from error
        return source, item


def executable_ranges(elf):
    # SHF_ALLOC | SHF_EXECINSTR. Sections provide unambiguous file-backed ranges.
    return sorted(
        (section["sh_addr"], section["sh_addr"] + section["sh_size"])
        for section in elf.iter_sections()
        if section["sh_flags"] & 6 == 6 and section["sh_size"]
    )


def in_executable_section(low, high, sections):
    index = bisect.bisect_right(sections, (low, float("inf"))) - 1
    return index >= 0 and sections[index][0] <= low < high <= sections[index][1]


def function_symbols(elf):
    symbols = defaultdict(set)
    table = elf.get_section_by_name(".symtab")
    if table is not None:
        for symbol in table.iter_symbols():
            if (
                symbol["st_info"]["type"] == "STT_FUNC"
                and symbol["st_shndx"] != "SHN_UNDEF"
            ):
                symbols[symbol["st_value"]].add(symbol.name)
    return symbols


def mapped_function(die, dwarf, resolver, sources, sections, symbols):
    ranges = address_ranges(die, dwarf)
    if not ranges:
        raise Rejected("no_emitted_code")
    if not all(in_executable_section(low, high, sections) for low, high in ranges):
        raise Rejected("range_outside_executable_sections")
    # Keep the first version conservative: split fragments may not be recovered
    # as one complete Ghidra function. Still decode range lists correctly above.
    if len(ranges) != 1:
        raise Rejected("noncontiguous_ranges")
    low = ranges[0][0]
    entry_attr = die.attributes.get("DW_AT_entry_pc")
    entry = entry_attr.value if entry_attr else low
    if entry != low:
        raise Rejected("entry_not_range_start")
    name_attr = inherited(die, "DW_AT_name")
    file_attr = inherited(die, "DW_AT_decl_file")
    line_attr = inherited(die, "DW_AT_decl_line")
    if not all((name_attr, file_attr, line_attr)):
        raise Rejected("missing_declaration")
    name = text(name_attr[0].value)
    linkage = inherited(die, "DW_AT_linkage_name")
    if linkage and text(linkage[0].value) != name:
        raise Rejected("clone_or_renamed_linkage")
    aliases = symbols.get(entry, set())
    if not aliases:
        raise Rejected("no_function_symbol_at_entry")
    if len(aliases) > 1:
        raise Rejected("aliased_entry")
    if name not in aliases:
        raise Rejected("clone_or_symbol_name_mismatch")
    raw_path, comp_dir = declaration_path(file_attr[1], file_attr[0].value, dwarf)
    path = resolver.resolve(raw_path)
    line = line_attr[0].value
    source, definition = sources.extract(path, name, line)
    source_file = (
        str(path.relative_to(resolver.source_root))
        if path.is_relative_to(resolver.source_root)
        else str(path)
    )
    return {
        "entry_address": hex(entry),
        "address_ranges": [
            {"start": hex(start), "end": hex(end)} for start, end in ranges
        ],
        "function_name": name,
        "source_file": source_file,
        "source_path": str(path),
        "source_file_sha256": sources.file_hashes[str(path)],
        "source_start_line": definition["start_line"],
        "source_end_line": definition["end_line"],
        "source_start_byte": definition["start_byte"],
        "source_end_byte": definition["end_byte"],
        "declaration_line": line,
        "dwarf_source_path": str(raw_path),
        "compilation_directory": str(comp_dir),
        "source": source,
        "summary": "",
        "mapping_confidence": "exact_name_and_declaration_in_clean_definition",
    }


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def git_revision(root):
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def extract(elf_path, source_root, output, build_root=None, path_maps=(), max_cus=None):
    from elftools.common.exceptions import DWARFError
    from elftools.elf.elffile import ELFFile

    elf_path = Path(elf_path).resolve()
    output = Path(output)
    resolver = SourceResolver(source_root, build_root, path_maps)
    if not resolver.source_root.is_dir():
        raise ValueError("Source root must be an existing directory")
    if output.exists():
        raise ValueError("Use a new output directory; refusing to overwrite extraction")
    if max_cus is not None and max_cus < 1:
        raise ValueError("--max-cus must be positive")
    sources = SourceIndex()
    candidates, rejected, counts = [], [], Counter()
    # Track all concrete claims, including rejected ones, so an accepted record
    # cannot hide another DWARF function claiming the same entry.
    claims = Counter()
    binary_id = sha256(elf_path)
    with elf_path.open("rb") as handle:
        elf = ELFFile(handle)
        if elf["e_type"] not in ("ET_EXEC", "ET_DYN"):
            raise ValueError(
                "Expected a linked ELF (ET_EXEC/ET_DYN), not a relocatable object"
            )
        if not elf.has_dwarf_info(strict=True):
            raise ValueError(
                "ELF has no DWARF .debug_info; use the unstripped debug build"
            )
        dwarf = elf.get_dwarf_info(follow_links=False)
        sections = executable_ranges(elf)
        symbols = function_symbols(elf)
        machine = elf["e_machine"]
        for cu_index, cu in enumerate(dwarf.iter_CUs()):
            if max_cus is not None and cu_index >= max_cus:
                break
            counts["compilation_units"] += 1
            # C definitions are direct CU children. Skip type members, formal
            # parameters and inline call-site trees (not standalone functions).
            for die in cu.iter_DIE_children(cu.get_top_DIE()):
                if die.tag != "DW_TAG_subprogram":
                    continue
                counts["subprograms"] += 1
                # Abstract/declaration-only entries are normal, not failed pairs.
                if not ({"DW_AT_low_pc", "DW_AT_ranges"} & die.attributes.keys()):
                    counts["without_concrete_ranges"] += 1
                    continue
                context = {
                    "cu_offset": hex(cu.cu_offset),
                    "die_offset": hex(die.offset),
                }
                try:
                    ranges = address_ranges(die, dwarf)
                    if ranges:
                        entry = die.attributes.get("DW_AT_entry_pc")
                        address = entry.value if entry else ranges[0][0]
                        claims[address] += 1
                        context["entry_address"] = hex(address)
                    row = mapped_function(
                        die, dwarf, resolver, sources, sections, symbols
                    )
                    candidates.append(dict(row, **context, binary_id=binary_id))
                except Rejected as error:
                    rejected.append(dict(context, reason=str(error)))
                except (
                    DWARFError,
                    KeyError,
                    IndexError,
                    UnicodeError,
                    OSError,
                ) as error:
                    rejected.append(
                        dict(context, reason="dwarf_or_source_error", detail=str(error))
                    )
            # pyelftools retains every visited DIE through its CU cache. Release
            # those lists after processing a CU to bound memory on kernel ELFs.
            # Cross-CU references can lazily reload them if required later.
            cu._dielist.clear()
            cu._diemap.clear()
            if counts["compilation_units"] % 25 == 0:
                gc.collect()
                LOG.info(
                    "%d CUs: %d candidate mappings, %d rejections",
                    counts["compilation_units"],
                    len(candidates),
                    len(rejected),
                )

    accepted = []
    for row in candidates:
        if claims[int(row["entry_address"], 16)] != 1:
            rejected.append(
                {key: row[key] for key in ("cu_offset", "die_offset", "entry_address")}
                | {"reason": "multiple_dwarf_claims_for_entry"}
            )
        else:
            accepted.append(row)
    accepted.sort(key=lambda row: int(row["entry_address"], 16))
    counts["accepted"] = len(accepted)
    counts["rejected"] = len(rejected)
    report = {
        "elf_path": str(elf_path),
        "binary_id": binary_id,
        "machine": machine,
        "source_root": str(resolver.source_root),
        "source_git_revision": git_revision(resolver.source_root),
        "build_root": str(Path(build_root).resolve()) if build_root else None,
        "path_maps": [[str(old), str(new)] for old, new in resolver.path_maps],
        "partial_run": max_cus is not None,
        "max_cus": max_cus,
        "counts": dict(counts),
        "rejection_reasons": dict(Counter(row["reason"] for row in rejected)),
        "source_files_sha256": sources.file_hashes,
        "versions": {
            package: importlib.metadata.version(package)
            for package in ("pyelftools", "tree-sitter", "tree-sitter-c")
        },
        "policy": "clean C definitions only; no aliases, clones, split ranges or ambiguous entries",
    }
    if build_root and (config := Path(build_root) / ".config").is_file():
        report["kernel_config_sha256"] = sha256(config)
    output.mkdir(parents=True, exist_ok=False)
    write_jsonl(output / "functions.jsonl", accepted)
    write_jsonl(output / "rejected.jsonl", rejected)
    (output / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def path_mapping(value):
    old, separator, new = value.partition("=")
    if not separator or not Path(old).is_absolute() or not Path(new).is_absolute():
        raise argparse.ArgumentTypeError("Use an absolute OLD_PREFIX=NEW_PREFIX")
    return Path(old), Path(new)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--elf", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--build-root", type=Path)
    parser.add_argument(
        "--output", type=Path, required=True, help="New extraction directory"
    )
    parser.add_argument("--path-map", action="append", type=path_mapping, default=[])
    parser.add_argument(
        "--max-cus",
        type=int,
        help="Only inspect this many compilation units (smoke test)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    report = extract(
        args.elf,
        args.source_root,
        args.output,
        args.build_root,
        args.path_map,
        args.max_cus,
    )
    print(
        json.dumps(
            {
                key: report[key]
                for key in ("counts", "rejection_reasons", "partial_run")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
