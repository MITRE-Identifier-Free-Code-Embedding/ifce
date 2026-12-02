# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The MITRE Corporation
"""Exercise source pairing against real compiler-produced DWARF, without GPUs."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("elftools")
pytest.importorskip("tree_sitter")
pytest.importorskip("tree_sitter_c")

from ifce.processing.extract_dwarf import (  # noqa: E402
    Rejected,
    SourceIndex,
    SourceResolver,
    address_ranges,
    declaration_path,
    extract,
    inherited,
    mapped_function,
)


def attr(value, form="DW_FORM_addr"):
    return SimpleNamespace(value=value, form=form)


@pytest.mark.parametrize("form,value", [("DW_FORM_addr", 120), ("DW_FORM_data4", 20)])
def test_high_pc_address_and_offset(form, value):
    die = SimpleNamespace(
        attributes={"DW_AT_low_pc": attr(100), "DW_AT_high_pc": attr(value, form)}
    )
    assert address_ranges(die, None) == [(100, 120)]


def test_range_lists_follow_base_selection_and_absolute_entries():
    entries = [
        SimpleNamespace(begin_offset=2, end_offset=4, is_absolute=False),
        SimpleNamespace(base_address=200),
        SimpleNamespace(begin_offset=4, end_offset=9, is_absolute=False),
        SimpleNamespace(begin_offset=300, end_offset=310, is_absolute=True),
    ]
    cu = SimpleNamespace(
        get_top_DIE=lambda: SimpleNamespace(attributes={"DW_AT_low_pc": attr(100)})
    )
    die = SimpleNamespace(attributes={"DW_AT_ranges": attr(12)}, cu=cu)
    lists = SimpleNamespace(get_range_list_at_offset=lambda offset, cu: entries)
    assert address_ranges(die, SimpleNamespace(range_lists=lambda: lists)) == [
        (102, 104),
        (204, 209),
        (300, 310),
    ]


def test_emitted_range_without_function_entry_symbol_is_rejected():
    die = SimpleNamespace(
        cu=SimpleNamespace(cu_offset=0),
        offset=1,
        attributes={
            "DW_AT_low_pc": attr(100),
            "DW_AT_high_pc": attr(120),
            "DW_AT_name": attr(b"possibly_inline"),
            "DW_AT_decl_file": attr(1),
            "DW_AT_decl_line": attr(1),
        },
    )
    with pytest.raises(Rejected, match="no_function_symbol_at_entry"):
        mapped_function(die, None, None, None, [(100, 200)], {})


def test_inherited_declaration_preserves_owning_cu_and_stops_cycles():
    owner = SimpleNamespace(
        cu=SimpleNamespace(cu_offset=100),
        offset=110,
        attributes={"DW_AT_decl_file": attr(2)},
    )
    concrete = SimpleNamespace(
        cu=SimpleNamespace(cu_offset=200),
        offset=210,
        attributes={"DW_AT_abstract_origin": attr(110)},
    )
    concrete.get_DIE_from_attribute = lambda name: owner
    owner.attributes["DW_AT_specification"] = attr(210)
    owner.get_DIE_from_attribute = lambda name: concrete
    assert inherited(concrete, "DW_AT_decl_file")[1] is owner
    assert inherited(concrete, "DW_AT_name") is None


@pytest.mark.parametrize("version,index,dir_index", [(4, 1, 1), (5, 0, 0)])
def test_file_and_directory_indices(version, index, dir_index):
    line = SimpleNamespace(
        header=SimpleNamespace(
            version=version,
            file_entry=[SimpleNamespace(name=b"unit.c", dir_index=dir_index)],
            include_directory=[b"/original/source"],
        )
    )
    cu = SimpleNamespace(
        get_top_DIE=lambda: SimpleNamespace(
            attributes={"DW_AT_comp_dir": attr(b"/build")}
        )
    )
    dwarf = SimpleNamespace(line_program_for_CU=lambda unit: line)
    assert declaration_path(SimpleNamespace(cu=cu), index, dwarf)[0] == Path(
        "/original/source/unit.c"
    )


def test_source_boundaries_comments_and_conditional_definitions(tmp_path):
    source = tmp_path / "unit.c"
    source.write_text(
        "#if MODE\nint example(int x)\n{\n /* preserve me */\n return x + 1;\n}\n"
        "#else\nint example(int x) { return x - 1; }\n#endif\n"
    )
    index = SourceIndex()
    snippet, definition = index.extract(source, "example", 2)
    assert snippet == "int example(int x)\n{\n /* preserve me */\n return x + 1;\n}"
    assert definition["end_line"] == 6
    assert "x - 1" in index.extract(source, "example", 8)[0]
    with pytest.raises(Rejected, match="definition_not_found"):
        index.extract(source, "example", 5)  # body lines are not declaration lines


def test_parser_errors_and_partial_signatures_are_rejected(tmp_path):
    source = tmp_path / "unit.c"
    source.write_text(
        "static noinline void __ref __noreturn rest_init(void) { int x = ; }\n"
    )
    with pytest.raises(Rejected):
        SourceIndex().extract(source, "rest_init", 1)


def test_multiline_annotation_prefix_is_not_silently_dropped(tmp_path):
    source = tmp_path / "unit.c"
    source.write_text(
        "asmlinkage __visible __init __no_sanitize_address __noreturn __no_stack_protector\n"
        "void start_kernel(void) { initialize(); }\n"
    )
    with pytest.raises(Rejected, match="source_parse_error_or_partial_signature"):
        SourceIndex().extract(source, "start_kernel", 2)


def test_paths_require_explicit_remapping_and_never_search_by_basename(tmp_path):
    root = tmp_path / "source"
    (root / "subdir").mkdir(parents=True)
    source = root / "subdir" / "unit.c"
    source.write_text("int f(void) { return 1; }\n")
    resolver = SourceResolver(root, path_maps=[(Path("/container/linux"), root)])
    assert resolver.resolve(Path("/container/linux/subdir/unit.c")) == source
    with pytest.raises(Rejected, match="source_not_found_in_roots"):
        resolver.resolve(Path("unit.c"))
    outside = tmp_path / "outside.c"
    outside.write_text("int other(void) { return 0; }")
    with pytest.raises(Rejected):
        resolver.resolve(outside)


@pytest.mark.skipif(sys.platform != "linux", reason="Requires a Linux ELF compiler")
@pytest.mark.parametrize("version", [4, 5])
def test_real_optimized_elf_maps_exact_bodies_and_rejects_aliases(tmp_path, version):
    gcc = shutil.which("gcc")
    if not gcc:
        pytest.skip("gcc is needed for real DWARF fixtures")
    source = tmp_path / "unit.c"
    source.write_text(
        "static inline int helper(int x) { return x + 7; }\n"
        "__attribute__((noinline)) int plain(int x) { /* original */ return helper(x); }\n"
        "int original(int x) { return x * 3; }\n"
        'extern int alias(int) __attribute__((alias("original")));\n'
        "int main(int argc, char **argv) { return plain(argc) + original(argc); }\n"
    )
    elf = tmp_path / "program"
    subprocess.run(
        [
            gcc,
            f"-gdwarf-{version}",
            "-O2",
            "-fno-pie",
            "-no-pie",
            str(source),
            "-o",
            str(elf),
        ],
        check=True,
    )
    out = tmp_path / "mapping"
    report = extract(elf, tmp_path, out)
    rows = [
        json.loads(line) for line in (out / "functions.jsonl").read_text().splitlines()
    ]
    names = {row["function_name"] for row in rows}
    assert {"plain", "main"} <= names
    assert not names & {"original", "alias", "helper"}
    plain = next(row for row in rows if row["function_name"] == "plain")
    assert plain["summary"] == ""
    assert "/* original */" in plain["source"]
    assert (
        plain["source"]
        == source.read_bytes()[
            plain["source_start_byte"] : plain["source_end_byte"]
        ].decode()
    )
    assert report["rejection_reasons"]["aliased_entry"] >= 1
    assert not report["partial_run"]
    assert len({row["entry_address"] for row in rows}) == len(rows)
    with pytest.raises(ValueError, match="refusing to overwrite"):
        extract(elf, tmp_path, out)


@pytest.mark.skipif(sys.platform != "linux", reason="Requires a Linux ELF compiler")
def test_stripped_elf_fails_without_creating_output(tmp_path):
    gcc = shutil.which("gcc")
    if not gcc:
        pytest.skip("gcc is needed for real ELF fixtures")
    source = tmp_path / "unit.c"
    source.write_text("int main(void) { return 0; }\n")
    elf = tmp_path / "program"
    subprocess.run([gcc, "-s", str(source), "-o", str(elf)], check=True)
    out = tmp_path / "mapping"
    with pytest.raises(ValueError, match="no DWARF"):
        extract(elf, tmp_path, out)
    assert not out.exists()
