#
# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
#

"""Tests for the ``migrate_connectivities`` dev script."""

from __future__ import annotations

import importlib.util
import pathlib
import textwrap

import migrate_connectivities
import pytest
from typer.testing import CliRunner


# The scripts environment does not contain gt4py: executing migrated code needs the dev one.
requires_gt4py = pytest.mark.skipif(
    importlib.util.find_spec("gt4py") is None, reason="gt4py is not installed"
)


DIMENSIONS = textwrap.dedent(
    """\
    import gt4py.next as gtx

    KDim = gtx.Dimension("K", kind=gtx.DimensionKind.VERTICAL)
    EdgeDim = gtx.Dimension("Edge")
    CellDim = gtx.Dimension("Cell")
    CEDim = gtx.Dimension("CE")
    E2CDim = gtx.Dimension("E2C", gtx.DimensionKind.LOCAL)
    C2EDim = gtx.Dimension("C2E", gtx.DimensionKind.LOCAL)
    E2C = gtx.FieldOffset("E2C", source=CellDim, target=(EdgeDim, E2CDim))
    C2E = gtx.FieldOffset("C2E", source=EdgeDim, target=(CellDim, C2EDim))
    C2CE = gtx.FieldOffset("C2CE", source=CEDim, target=(CellDim, C2EDim))
    Koff = gtx.FieldOffset("Koff", source=KDim, target=(KDim,))
    """
)

STENCIL = textwrap.dedent(
    """\
    import gt4py.next as gtx
    from gt4py.next.ffront.experimental import as_offset

    from pkg import dimension as dims
    from pkg.dimension import E2C, KDim, Koff


    def stencil(a, k):
        b = a(Koff[1]) + a(Koff[-1]) + a(Koff[k]) + a(dims.Koff[1])
        return b(as_offset(Koff, k)) + b(as_offset(dims.Koff, k))


    def run(prog, grid):
        prog(offset_provider={"E2C": grid.e2c, "Koff": KDim})
        return KDim.value
    """
)


def _migrate(**sources: str) -> tuple[dict[str, str], list[str]]:
    results, notes = migrate_connectivities.migrate(
        {pathlib.Path(name): source for name, source in sources.items()}
    )
    return {str(path): source for path, source in results.items()}, notes


def test_declarations():
    results, _ = _migrate(dimension=DIMENSIONS)

    assert results["dimension"] == textwrap.dedent(
        """\
        import typing
        import gt4py.next as gtx

        class KDim(gtx.CartesianIndex, kind=gtx.DimensionKind.VERTICAL): ...
        class EdgeDim(gtx.Index): ...
        class CellDim(gtx.Index): ...
        class CEDim(gtx.Index): ...
        class E2CDim(gtx.LocalIndex): ...
        class C2EDim(gtx.LocalIndex): ...
        class E2C(gtx.NeighborConnectivity[EdgeDim, CellDim]):
            Local: typing.TypeAlias = E2CDim
        class C2E(gtx.NeighborConnectivity[CellDim, EdgeDim]):
            Local: typing.TypeAlias = C2EDim
        class C2CE(gtx.NeighborConnectivity[CellDim, CEDim]):
            Local: typing.TypeAlias = C2EDim
        """
    )


@requires_gt4py
def test_declarations_run():
    results, _ = _migrate(dimension=DIMENSIONS)
    namespace: dict = {"__name__": "migrated_dimension"}
    exec(results["dimension"], namespace)
    gtx = namespace["gtx"]

    assert issubclass(namespace["KDim"], gtx.CartesianIndex)
    assert namespace["KDim"].kind is gtx.DimensionKind.VERTICAL
    assert not issubclass(namespace["EdgeDim"], gtx.CartesianIndex)
    # the connectivity adopts the local dimension that was declared on its own
    assert namespace["E2C"].Local is namespace["E2CDim"]
    assert gtx.common.local_dimension_of(namespace["E2C"]) is namespace["E2CDim"]
    assert namespace["E2CDim"].kind is gtx.DimensionKind.LOCAL
    # `C2CE` shares `C2E`'s local dimension; each is named in the IR by its own tag
    assert namespace["C2CE"].Local is namespace["C2E"].Local is namespace["C2EDim"]
    for connectivity in ("E2C", "C2E", "C2CE"):
        assert namespace[connectivity].offset_tag == namespace[connectivity].tag
        assert namespace[connectivity].tag == f"migrated_dimension:{connectivity}"


def test_cartesian_offset_uses_across_modules():
    results, _ = _migrate(dimension=DIMENSIONS, stencil=STENCIL)

    stencil = results["stencil"]
    assert "from pkg.dimension import E2C, KDim\n" in stencil
    # a simple expression needs no parentheses, others do
    assert "a(KDim + 1) + a(KDim - 1) + a(KDim + k) + a(dims.KDim + 1)" in stencil
    assert "b(as_offset(KDim, k)) + b(as_offset(dims.KDim, k))" in stencil
    assert "Koff" not in stencil.replace('"Koff"', "")
    assert "Koff" not in results["dimension"]


def test_cartesian_offset_slice_expressions_and_aliased_import():
    source = textwrap.dedent(
        """\
        from pkg.dimension import Koff as K


        def f(a, n):
            return a(K[n - 1]) + a(K[-2]) + a(K[n]) + as_offset(K, a)
        """
    )
    results, _ = _migrate(dimension=DIMENSIONS, user=source)

    assert "from pkg.dimension import KDim\n" in results["user"]
    assert (
        "return a(KDim + (n - 1)) + a(KDim - 2) + a(KDim + n) + as_offset(KDim, a)"
        in results["user"]
    )


def test_what_is_left_is_reported():
    _, notes = _migrate(dimension=DIMENSIONS, stencil=STENCIL)

    assert any("offset-provider key 'E2C'" in note for note in notes)
    assert any(
        "offset-provider key 'Koff'" in note and "remove the entry" in note for note in notes
    )
    assert any("'KDim.value'" in note and "'KDim.tag'" in note for note in notes)
    # reported with the line of the original file
    assert any(note.startswith("stencil:14: offset-provider key 'E2C'") for note in notes)


def test_provider_keys_are_reported_whatever_their_spelling():
    user = textwrap.dedent(
        """\
        from pkg.dimension import E2C, E2CDim, KDim, Koff

        by_string = {"E2C": t}
        by_tag_of_the_offset = {"C2E": t}
        by_value = {E2C.value: t}
        by_local_dimension = {E2CDim.value: t}
        by_local_dimension_attribute = {dims.E2CDim.value: t}
        cartesian = {"Koff": KDim}
        lookup = provider["E2C"]
        unrelated = {"other": 1}
        by_tag_of_the_local_dimension = {E2CDim.tag: t}
        lookup_by_tag = provider[dims.E2CDim.tag]
        """
    )
    _, notes = _migrate(dimension=DIMENSIONS, user=user)
    notes = [note for note in notes if note.startswith("user:")]

    suffix = "is keyed by the connectivity class now"
    expected = {
        3: f"offset-provider key 'E2C' {suffix}, e.g. '{{E2C: table}}'",
        4: f"offset-provider key 'C2E' {suffix}, e.g. '{{C2E: table}}'",
        5: f"offset-provider key 'E2C.value' {suffix}, e.g. '{{E2C: table}}'",
        6: f"offset-provider key 'E2CDim.value' {suffix}, e.g. '{{E2C: table}}'",
        7: f"offset-provider key 'dims.E2CDim.value' {suffix}, e.g. '{{E2C: table}}'",
        8: "offset-provider key 'Koff': remove the entry",
        9: f"offset-provider key 'E2C' {suffix}, e.g. '{{E2C: table}}'",
        11: f"offset-provider key 'E2CDim.tag' {suffix}, e.g. '{{E2C: table}}'",
        12: f"offset-provider key 'dims.E2CDim.tag' {suffix}, e.g. '{{E2C: table}}'",
    }
    for line, message in expected.items():
        assert any(note.startswith(f"user:{line}: {message}") for note in notes), (line, notes)
    assert len([note for note in notes if "offset-provider key" in note]) == len(expected)


def test_a_local_dimension_shared_by_connectivities_names_them_all():
    _, notes = _migrate(dimension=DIMENSIONS, user="table = {C2EDim.value: t}\n")

    assert any("one of '{C2E: table}', '{C2CE: table}'" in note for note in notes), notes


def test_a_local_dimension_shared_across_domains_is_reported():
    dimensions = textwrap.dedent(
        """\
        import gt4py.next as gtx

        EdgeDim = gtx.Dimension("Edge")
        CellDim = gtx.Dimension("Cell")
        VertexDim = gtx.Dimension("Vertex")
        NbDim = gtx.Dimension("Nb", gtx.DimensionKind.LOCAL)
        C2E = gtx.FieldOffset("C2E", source=EdgeDim, target=(CellDim, NbDim))
        V2E = gtx.FieldOffset("V2E", source=EdgeDim, target=(VertexDim, NbDim))
        """
    )
    _, notes = _migrate(dimension=dimensions)

    shared = [note for note in notes if "shared by connectivities with other domains" in note]
    assert [note.split(":")[1] for note in shared] == ["7", "8"], notes
    assert all("(CellDim, VertexDim)" in note for note in shared), shared


def test_value_of_a_dimension_and_isinstance_are_reported():
    user = textwrap.dedent(
        """\
        import gt4py.next as gtx
        from gt4py.next import Dimension

        from pkg.dimension import KDim, E2CDim

        name = KDim.value
        local_name = E2CDim.value
        by_attribute = named_range.dim.value
        a = isinstance(x, gtx.Dimension)
        b = isinstance(x, Dimension)
        c = isinstance(x, (int, gtx.Dimension))
        d = isinstance(x, int)
        e = x.value
        """
    )
    _, notes = _migrate(dimension=DIMENSIONS, user=user)
    notes = [note for note in notes if note.startswith("user:")]

    assert any("user:6: 'KDim.value': a dimension's name is 'KDim.tag' now." in n for n in notes)
    assert any("user:7: 'E2CDim.value'" in n and "{E2C: table}" in n for n in notes)
    assert any("user:8: 'named_range.dim.value'" in n and "'.tag' now" in n for n in notes)
    for line in (9, 10, 11):
        assert any(f"user:{line}: 'isinstance(..., Dimension)'" in n for n in notes)
    assert not any("user:12" in n or "user:13" in n for n in notes)


BARE = textwrap.dedent(
    """\
    from gt4py.next import Dimension, DimensionKind, FieldOffset as FO

    LOCAL = DimensionKind.LOCAL
    Vertex = Dimension("Vertex")
    Edge = Dimension("Edge")
    V2EDim = Dimension("V2E", LOCAL)
    V2E = FO("V2E_TAG", source=Edge, target=(Vertex, V2EDim))
    """
)


def test_unqualified_names_and_aliases():
    results, notes = _migrate(bare=BARE, user='table = {"V2E_TAG": t}\n')
    migrated = results["bare"]

    assert "FO" not in migrated
    assert "from gt4py.next import Dimension, DimensionKind\n" in migrated
    assert "from gt4py.next import Index, LocalIndex, NeighborConnectivity\n" in migrated
    assert "class V2EDim(LocalIndex): ..." in migrated
    assert "class V2E(NeighborConnectivity[Vertex, Edge]):" in migrated
    assert "    Local: typing.TypeAlias = V2EDim" in migrated
    # a key spelled with the offset's tag is reported, naming the class
    assert any("'V2E_TAG'" in note and "{V2E: table}" in note for note in notes)


@requires_gt4py
def test_unqualified_names_and_aliases_run():
    results, _ = _migrate(bare=BARE)
    namespace: dict = {"__name__": "migrated_bare"}
    exec(results["bare"], namespace)

    assert namespace["V2E"].Local is namespace["V2EDim"]


def test_typing_is_imported_after_the_future_imports():
    source = textwrap.dedent(
        """\
        from __future__ import annotations

        import gt4py.next as gtx

        Cell = gtx.Dimension("Cell")
        Edge = gtx.Dimension("Edge")
        C2EDim = gtx.Dimension("C2E", gtx.DimensionKind.LOCAL)
        C2E = gtx.FieldOffset("C2E", source=Edge, target=(Cell, C2EDim))
        """
    )
    results, _ = _migrate(declarations=source)
    imports = results["declarations"].splitlines()[:4]

    assert imports == [
        "from __future__ import annotations",
        "",
        "import typing",
        "import gt4py.next as gtx",
    ]

    # `typing` imported under another name is not the one the declarations spell
    results, _ = _migrate(declarations="import typing as t\n" + source)
    assert "import typing\nimport typing as t\n" in results["declarations"]

    # an import that is there already is not repeated
    results, _ = _migrate(declarations="import typing\n" + source)
    assert results["declarations"].count("import typing\n") == 1


def test_shadowed_names_and_all_are_left_alone():
    source = textwrap.dedent(
        """\
        from pkg.dimension import KDim, Koff

        __all__ = ["Koff"]


        def helper(Koff):
            return Koff + 1


        def uses(a):
            return a(Koff[1]) + a(dims.KDim.value)
        """
    )
    results, notes = _migrate(dimension=DIMENSIONS, user=source)

    assert "return Koff + 1" in results["user"]
    assert "a(KDim + 1)" in results["user"]
    assert any("'__all__' lists the removed offset 'Koff'" in note for note in notes)
    assert any("'KDim.value'" in note for note in notes)


def test_table_types_rename():
    gt4py_calls = textwrap.dedent(
        """\
        from gt4py.next import common
        from gt4py.next.common import OffsetProviderType, NeighborConnectivityType as NCT


        def types_of(args) -> OffsetProviderType:
            assert common.is_offset_provider_type(args.offset_provider_type)
            assert isinstance(common.NeighborConnectivityType, type)
            return infer(program, offset_provider_type=args.offset_provider_type)
        """
    )
    own_function = textwrap.dedent(
        """\
        def run(program, offset_provider_type): ...


        run(program, offset_provider_type=types)
        """
    )
    results, notes = _migrate(gt4py_calls=gt4py_calls, own_function=own_function)

    assert results["gt4py_calls"] == textwrap.dedent(
        """\
        from gt4py.next import common
        from gt4py.next.common import TableTypes, NeighborTableType as NCT


        def types_of(args) -> TableTypes:
            assert common.is_table_types(args.table_types)
            assert isinstance(common.NeighborTableType, type)
            return infer(program, table_types=args.table_types)
        """
    )
    # the keyword may be the user's own parameter: left alone, and noted
    assert results["own_function"] == own_function
    assert any("'offset_provider_type='" in note for note in notes)


def test_renamed_names_are_only_those_imported_from_gt4py():
    source = textwrap.dedent(
        """\
        from icon4py.model.common import NamedRange
        from gt4py.next.common import NamedRange as GtNamedRange


        class OffsetProviderType: ...


        def f(x: NamedRange, y: OffsetProviderType) -> GtNamedRange: ...
        """
    )
    results, notes = _migrate(user=source)

    assert results["user"] == source.replace("import NamedRange as", "import IndexRange as")
    assert any("user:1: 'NamedRange' is imported from outside 'gt4py'" in n for n in notes)


def test_named_range_is_an_index_range():
    source = textwrap.dedent(
        """\
        import gt4py.next as gtx
        from gt4py.next import common
        from gt4py.next.common import NamedRange


        def f(domain: common.NamedRange, i: gtx.common.NamedRange) -> NamedRange:
            first = domain.ranges[0].unit_range
            size = len(named.unit_range) + common.unit_range(3).start
            return NamedRange(i, unit_range=gtx.unit_range(0, 3))


        g = [nr.unit_range for nr in common.NamedRange(dim, rng)]
        h = gtx.unit_range(0, 2).start
        convert = map(common.unit_range, values)
        keywords = other(unit_range=1)
        """
    )
    results, notes = _migrate(user=source)

    assert results["user"] == textwrap.dedent(
        """\
        import gt4py.next as gtx
        from gt4py.next import common
        from gt4py.next.common import IndexRange


        def f(domain: common.IndexRange, i: gtx.common.IndexRange) -> IndexRange:
            first = domain.ranges[0].value
            size = len(named.value) + common.unit_range(3).start
            return IndexRange(i, value=gtx.unit_range(0, 3))


        g = [nr.value for nr in common.IndexRange(dim, rng)]
        h = gtx.unit_range(0, 2).start
        convert = map(common.unit_range, values)
        keywords = other(unit_range=1)
        """
    )
    # `common.unit_range` passed on may be the function or a read of a named range, and the
    # keyword of an unknown call may be one of a named range
    assert any("user:14: 'common.unit_range': the function 'unit_range'" in n for n in notes)
    assert any("user:15: 'unit_range=':" in n for n in notes)
    assert len(notes) == 2


def test_range_and_slice_names_of_main_are_renamed():
    source = textwrap.dedent(
        """\
        from gt4py.next import common
        from gt4py.next.common import DimensionRange, DimensionSlice, FiniteDimensionRange
        from gt4py.next.common import FiniteNamedRange, NamedIndex, NamedSlice


        def f(r: DimensionRange, s: DimensionSlice, f: common.FiniteDimensionRange) -> NamedSlice:
            p = common.NamedIndex(dim, 3)
            return common.DimensionRange(dim, value=r.value)
        """
    )
    results, notes = _migrate(user=source)

    assert results["user"] == textwrap.dedent(
        """\
        from gt4py.next import common
        from gt4py.next.common import IndexRange, IndexSlice, FiniteIndexRange
        from gt4py.next.common import FiniteIndexRange, NamedIndex, IndexSlice


        def f(r: IndexRange, s: IndexSlice, f: common.FiniteIndexRange) -> IndexSlice:
            p = common.NamedIndex(dim, 3)
            return common.IndexRange(dim, value=r.value)
        """
    )
    assert sum("'NamedIndex' is removed" in note for note in notes) == 2


def test_unit_range_is_not_rewritten_if_the_module_has_its_own():
    source = textwrap.dedent(
        """\
        import dataclasses


        @dataclasses.dataclass
        class Window:
            unit_range: tuple[int, int]


        def f(window: Window, other):
            return window.unit_range, (
                other.unit_range
            )
        """
    )
    results, notes = _migrate(user=source)

    assert results["user"] == source
    assert len(notes) == 2
    assert all("'.unit_range': this module defines" in note for note in notes)


AXES = textwrap.dedent(
    """\
    import gt4py.next as gtx
    from gt4py.next.ffront.experimental import as_offset

    IDim = gtx.Dimension("I")
    JDim = gtx.Dimension("J")
    HDim = gtx.Dimension("H")
    XDim = gtx.Dimension("X")
    Cell = gtx.Dimension("Cell")
    Odd = gtx.Dimension("Odd")
    Unknown = gtx.Dimension("Unknown")
    C2ODim = gtx.Dimension("C2O", gtx.DimensionKind.LOCAL)
    C2O = gtx.FieldOffset("C2O", source=Odd, target=(Cell, C2ODim))
    Ooff = gtx.FieldOffset("Ooff", source=Odd, target=(Odd,))
    Ioff = gtx.FieldOffset("Ioff", source=IDim, target=(IDim,))


    def f(a, b, k):
        return a(JDim + 1), b(as_offset(HDim, k)), gtx.flip_staggered(XDim), a(Ioff[1])
    """
)


def test_axis_or_mesh_location_is_decided_per_declaration():
    results, notes = _migrate(axes=AXES)
    migrated = results["axes"]

    # Cartesian axes: a Cartesian offset, index arithmetic, `as_offset`, `flip_staggered`
    for axis in ("IDim", "JDim", "HDim", "XDim"):
        assert f"class {axis}(gtx.CartesianIndex): ..." in migrated
    # a mesh location: the target dimension of a neighbor offset
    assert "class Cell(gtx.Index): ..." in migrated
    # evidence for both is reported, not decided
    assert "class Odd(gtx.Index): ..." in migrated
    assert any("'Odd': conflicting evidence" in note for note in notes)
    # no evidence: an `Index`, reported
    assert "class Unknown(gtx.Index): ..." in migrated
    assert any(
        "'Unknown': declared as 'Index'; declare it as 'CartesianIndex'" in note for note in notes
    )
    assert not any("'Cell'" in note or "'IDim'" in note for note in notes)


def test_a_staggered_spelling_of_the_old_encoding_is_no_evidence():
    # `"_Staggered<name>"` was internal: user code went through `flip_staggered`
    source = textwrap.dedent(
        """\
        import gt4py.next as gtx

        IDim = gtx.Dimension("I")
        IHalf = gtx.Dimension("_StaggeredI")
        """
    )
    results, notes = _migrate(axes=source)

    assert "class IDim(gtx.Index): ..." in results["axes"]
    assert any("'IDim': declared as 'Index'" in note for note in notes)


def test_local_kind_is_valid_and_not_reported():
    source = BARE + textwrap.dedent(
        """\
        is_local = Vertex.kind == DimensionKind.LOCAL
        local_dims = [d for d in dims if d.kind is gtx.DimensionKind.LOCAL]
        """
    )
    results, notes = _migrate(bare=source)

    # the alias stays: `DimensionKind.LOCAL` still exists, and a local dimension has that kind
    assert "LOCAL = DimensionKind.LOCAL\n" in results["bare"]
    assert "is_local = Vertex.kind == DimensionKind.LOCAL\n" in results["bare"]
    assert "d.kind is gtx.DimensionKind.LOCAL" in results["bare"]
    assert not any("LOCAL" in note for note in notes)


def test_local_dimensions_are_declared_without_a_size_whatever_their_spelling():
    source = textwrap.dedent(
        """\
        import gt4py.next as gtx
        from gt4py.next import DimensionKind

        A = gtx.Dimension("A", kind=gtx.DimensionKind.LOCAL)
        B = gtx.Dimension("B", gtx.DimensionKind.LOCAL)
        C = gtx.Dimension("C", kind=DimensionKind.LOCAL)
        D = gtx.Dimension("D", kind=DimensionKind.LOCAL, size=4)
        """
    )
    results, notes = _migrate(local=source)

    for name in "ABCD":
        assert f"class {name}(gtx.LocalIndex): ...\n" in results["local"]
    assert "size" not in results["local"]
    assert any("local:7: 'D': dropped the arguments size" in note for note in notes)


def test_declarations_that_are_not_module_level_statements_are_reported():
    source = textwrap.dedent(
        """\
        import gt4py.next as gtx

        Edge = gtx.Dimension("Edge")


        def make(name):
            return gtx.Dimension(name)


        Dims = [gtx.Dimension("A"), gtx.Dimension("B")]
        Off = gtx.FieldOffset("Off", source=Edge, target=(Edge, Edge, Edge))
        """
    )
    results, notes = _migrate(user=source)

    assert "class Edge(gtx.Index): ..." in results["user"]
    assert "return gtx.Dimension(name)" in results["user"]
    assert "Dims = [gtx.Dimension" in results["user"]
    assert any("user:7: 'Dimension(...)' is not a module-level" in note for note in notes)
    assert any("user:10: 'Dimension(...)'" in note for note in notes)
    assert any("user:11: 'Off': a cross-dimension offset" in note for note in notes)


def test_rewrites_with_non_ascii_text_on_the_line():
    source = textwrap.dedent(
        """\
        from pkg.dimension import KDim, Koff

        x = ("é", Koff[1], "ü", Koff[-1])
        """
    )
    results, _ = _migrate(dimension=DIMENSIONS, user=source)

    assert 'x = ("é", KDim + 1, "ü", KDim - 1)' in results["user"]


def test_unrelated_input_is_left_alone():
    source = "x = 1\n"
    results, notes = _migrate(user=source)

    assert results["user"] == source
    assert notes == []


def test_command_line(tmp_path: pathlib.Path):
    path = tmp_path / "dimension.py"
    path.write_text(DIMENSIONS)
    runner = CliRunner()

    # a dry run prints the diff, and leaves the file as it is; `run` may be left out
    for arguments in ([str(path)], ["run", str(path)]):
        result = runner.invoke(migrate_connectivities.cli, arguments)
        assert result.exit_code == 0, result.output
        assert (
            "+class KDim(gtx.CartesianIndex, kind=gtx.DimensionKind.VERTICAL): ..." in result.stdout
        )
        assert path.read_text() == DIMENSIONS

    result = runner.invoke(migrate_connectivities.cli, ["--write", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert f"migrated {path}" in result.stdout
    assert "class E2C(gtx.NeighborConnectivity[EdgeDim, CellDim]):" in path.read_text()

    # a second run finds nothing to do
    result = runner.invoke(migrate_connectivities.cli, [str(path)])
    assert result.exit_code == 0
    assert result.stdout.strip() == ""


def test_command_line_help_lists_the_command():
    result = CliRunner().invoke(migrate_connectivities.cli, ["--help"])

    assert result.exit_code == 0
    assert "run" in result.stdout
