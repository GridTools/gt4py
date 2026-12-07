# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import dataclasses
import pickle
import sys
import textwrap
import threading
import types
import typing

import numpy as np
import pytest

from gt4py._core import definitions as core_defs
from gt4py.next import common, constructors, fingerprinting
from gt4py.next.common import (
    CartesianAxisIndex,
    ConnectivityRef,
    DimensionIndex,
    DimensionKind,
    LocalDimensionIndex,
    NeighborConnectivity,
    NeighborTableType,
)
from gt4py.next.ffront import transform_utils
from gt4py.next.type_system import type_specifications as ts, type_translation


class Vertex(DimensionIndex): ...


class Edge(DimensionIndex): ...


class KDim(CartesianAxisIndex, kind=DimensionKind.VERTICAL): ...


class V2E(NeighborConnectivity[Vertex, Edge], max_neighbors=4, min_neighbors=3):
    class Local(LocalDimensionIndex): ...


class E2V(NeighborConnectivity[Edge, Vertex]):
    class Local(LocalDimensionIndex): ...


#: A local dimension declared on its own, for a local axis that indexes no table.
class LsqCoeff(LocalDimensionIndex): ...


#: A local dimension declared with the kind, rather than with `LocalDimensionIndex`.
class KindLocal(DimensionIndex, kind=DimensionKind.LOCAL): ...


def _declare(source: str) -> dict:
    """
    Run `source` as the body of a throwaway module.

    Declarations have to be at module level, so error cases cannot simply be written inside
    the test function: the `<locals>` check would fire before the one under test.
    """
    namespace = {
        "__name__": __name__,
        "typing": typing,
        "DimensionIndex": DimensionIndex,
        "DimensionKind": DimensionKind,
        "LocalDimensionIndex": LocalDimensionIndex,
        "NeighborConnectivity": NeighborConnectivity,
        "Vertex": Vertex,
        "Edge": Edge,
        "KDim": KDim,
        "V2E": V2E,
        "LsqCoeff": LsqCoeff,
        "KindLocal": KindLocal,
    }
    exec(textwrap.dedent(source), namespace)
    return namespace


def _declare_in_module(monkeypatch, name: str, source: str) -> types.ModuleType:
    """Run `source` in a module registered under `name`, as a (re-run) notebook cell would."""
    module = sys.modules.get(name)
    if module is None:
        module = types.ModuleType(name)
        monkeypatch.setitem(sys.modules, name, module)
    exec(textwrap.dedent(source), module.__dict__)
    return module


class TestLocalDimensionIndex:
    def test_kind(self):
        assert V2E.Local.kind is DimensionKind.LOCAL
        assert LsqCoeff.kind is DimensionKind.LOCAL
        assert issubclass(V2E.Local, DimensionIndex)
        assert str(LsqCoeff) == "LsqCoeff[local]"

    @pytest.mark.parametrize("kind", ["DimensionKind.LOCAL", "'local'"])
    def test_explicit_local_kind(self, kind):
        ns = _declare(f"class L(LocalDimensionIndex, kind={kind}): ...")
        assert ns["L"].kind is DimensionKind.LOCAL

    @pytest.mark.parametrize("bases", ["LsqCoeff", "V2E.Local", "Mixin, LocalDimensionIndex"])
    def test_must_subclass_one_declaration_base(self, bases):
        with pytest.raises(TypeError, match="must subclass exactly one"):
            _declare(f"class Mixin: ...\nclass L({bases}): ...")

    def test_is_not_a_dimension(self):
        with pytest.raises(TypeError, match="not a dimension"):
            common.dimension_definition(LocalDimensionIndex)
        assert LocalDimensionIndex != LsqCoeff
        assert hash(LocalDimensionIndex) == hash(LocalDimensionIndex)
        assert pickle.loads(pickle.dumps(LocalDimensionIndex)) is LocalDimensionIndex
        assert str(LocalDimensionIndex) == repr(LocalDimensionIndex)
        assert fingerprinting.strict_fingerprinter(LocalDimensionIndex)
        assert fingerprinting.strict_fingerprinter(type[LocalDimensionIndex])

    @pytest.mark.parametrize(
        "source",
        [
            "class L(LocalDimensionIndex, kind=DimensionKind.HORIZONTAL): ...",
            "class L(LocalDimensionIndex):\n    kind = DimensionKind.HORIZONTAL",
        ],
    )
    def test_other_kind_is_rejected(self, source):
        with pytest.raises(TypeError, match="is a local dimension: its kind is 'local'"):
            _declare(source)

    def test_stand_in_is_local_and_equal(self):
        stand_in = common.synthesize_dimension(common.dimension_definition(V2E.Local))
        assert stand_in == V2E.Local
        assert stand_in.kind is DimensionKind.LOCAL
        # a stand-in is a plain `DimensionIndex`: localness is the kind, not the class
        assert not issubclass(stand_in, LocalDimensionIndex)

    def test_cannot_be_staggered(self):
        with pytest.raises(TypeError, match="not a declared Cartesian axis"):
            common.Staggered[V2E.Local]

    def test_layout_order_is_horizontal_local_vertical(self):
        assert common.order_dimensions([KDim, LsqCoeff, Vertex]) == [Vertex, LsqCoeff, KDim]


class TestDeclaration:
    def test_dimensions(self):
        # equal, not necessarily identical: see `NeighborConnectivity`
        assert V2E.domain == Vertex
        assert V2E.codomain == Edge
        assert common.local_dimension_of(V2E) is V2E.Local

    def test_ref(self):
        ref = common.connectivity_ref(V2E)
        assert ref == ConnectivityRef(
            module=__name__,
            qualname="V2E",
            domain=common.dimension_definition(Vertex),
            codomain=common.dimension_definition(Edge),
            local=common.dimension_definition(V2E.Local),
            max_neighbors=4,
            min_neighbors=3,
        )
        assert ref is common.connectivity_ref(V2E)
        assert common.connectivity_ref(ref) is ref
        assert (ref.max_neighbors, ref.min_neighbors) == (4, 3)
        e2v = common.connectivity_ref(E2V)
        assert (e2v.max_neighbors, e2v.min_neighbors) == (None, None)

    def test_tags(self):
        assert V2E.tag == f"{__name__}:V2E"
        assert V2E.Local.tag == f"{__name__}:V2E.Local"
        # the connectivity declaring its local dimension is named by it in the IR
        assert V2E.offset_tag == V2E.Local.tag
        assert common.connectivity_ref(V2E).owns_local
        assert str(V2E) == "V2E"
        assert repr(V2E) == V2E.tag

    def test_pickle(self):
        # a declaration by reference, like any class; its ref by value
        assert pickle.loads(pickle.dumps(V2E)) is V2E
        assert pickle.loads(pickle.dumps(V2E.Local)) is V2E.Local
        ref = common.connectivity_ref(V2E)
        assert pickle.loads(pickle.dumps(ref)) is ref

    def test_hashable(self):
        assert {V2E: 1}[V2E] == 1
        assert V2E != E2V
        assert hash(NeighborConnectivity) == hash(NeighborConnectivity)
        assert NeighborConnectivity == NeighborConnectivity
        assert NeighborConnectivity != V2E

    def test_type_parameter_subscription(self):
        alias = NeighborConnectivity[Vertex, Edge]
        assert typing.get_origin(alias) is NeighborConnectivity
        assert typing.get_args(alias) == (Vertex, Edge)

    def test_bool_is_not_a_neighbor_index(self):
        with pytest.raises(TypeError, match="indexed by an integer"):
            V2E[True]

    def test_non_integer_index(self):
        with pytest.raises(TypeError, match="indexed by an integer"):
            V2E[Vertex]

    def test_not_instantiable(self):
        with pytest.raises(TypeError, match="cannot be instantiated"):
            V2E()

    def test_local_declared_by_kind(self):
        ns = _declare(
            """
            class C(NeighborConnectivity[Vertex, Edge]):
                class Local(DimensionIndex, kind=DimensionKind.LOCAL): ...
            """
        )
        assert ns["C"].offset_tag == ns["C"].Local.tag

    def test_docstring_is_allowed(self):
        ns = _declare(
            '''
            class C(NeighborConnectivity[Vertex, Edge]):
                """The neighbors."""

                class Local(LocalDimensionIndex): ...
            '''
        )
        assert ns["C"].__doc__ == "The neighbors."


class TestSharingAndAdopting:
    def test_sharing_a_local_dimension(self):
        ns = _declare(
            """
            class V2EShared(NeighborConnectivity[Vertex, Edge]):
                Local: typing.TypeAlias = V2E.Local
            """
        )
        shared = ns["V2EShared"]
        assert common.local_dimension_of(shared) is V2E.Local
        assert not common.connectivity_ref(shared).owns_local
        # named by its own tag: the local dimension's tag names the table of `V2E`
        assert shared.offset_tag == shared.tag == f"{__name__}:V2EShared"
        assert V2E.offset_tag == V2E.Local.tag

    def test_adopting_a_local_dimension(self):
        ns = _declare(
            """
            class C(NeighborConnectivity[Vertex, Edge]):
                Local: typing.TypeAlias = LsqCoeff
            """
        )
        assert common.local_dimension_of(ns["C"]) is LsqCoeff
        assert ns["C"].offset_tag == ns["C"].tag

    def test_nested_local_of_another_class_is_not_owned(self):
        # the owner is the connectivity the `Local` is nested in, by qualified name
        ns = _declare(
            """
            class Holder:
                class Local(LocalDimensionIndex): ...

            class C(NeighborConnectivity[Vertex, Edge]):
                Local: typing.TypeAlias = Holder.Local
            """
        )
        assert ns["C"].offset_tag == ns["C"].tag


class TestDeclarationErrors:
    @pytest.mark.parametrize(
        "source, match",
        [
            (
                """
                class C(NeighborConnectivity[Vertex, Edge]): ...
                """,
                "must declare its local dimension",
            ),
            (
                """
                class C(NeighborConnectivity[Vertex, Edge]):
                    class Local(DimensionIndex): ...
                """,
                "must declare its local dimension",
            ),
            (
                """
                class C(NeighborConnectivity):
                    class Local(LocalDimensionIndex): ...
                """,
                "must derive from 'NeighborConnectivity\\[Domain, Codomain\\]'",
            ),
            (
                """
                class C(V2E):
                    class Local(LocalDimensionIndex): ...
                """,
                "must derive from 'NeighborConnectivity\\[Domain, Codomain\\]'",
            ),
            (
                """
                class C(NeighborConnectivity[V2E.Local, Edge]):
                    class Local(LocalDimensionIndex): ...
                """,
                "'Domain' must be a non-local dimension",
            ),
            (
                """
                class C(NeighborConnectivity[Vertex, int]):
                    class Local(LocalDimensionIndex): ...
                """,
                "'Codomain' must be a non-local dimension",
            ),
            (
                """
                class C(NeighborConnectivity[Vertex, Edge], max_neighbors=1.5):
                    class Local(LocalDimensionIndex): ...
                """,
                "must be an integer",
            ),
            (
                """
                class C(NeighborConnectivity[Vertex, Edge]):
                    class Local(LocalDimensionIndex): ...

                    def method(self): ...
                """,
                "declares 'method'",
            ),
        ],
    )
    def test_rejected(self, source, match):
        with pytest.raises(TypeError, match=match):
            _declare(source)

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ("max_neighbors=-1", "non-negative"),
            ("max_neighbors=2, min_neighbors=3", "exceeds 'max_neighbors'"),
        ],
    )
    def test_invalid_counts(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            _declare(
                f"""
                class C(NeighborConnectivity[Vertex, Edge], {kwargs}):
                    class Local(LocalDimensionIndex): ...
                """
            )

    def test_function_local_declaration(self):
        with pytest.raises(TypeError, match="module level"):

            class C(NeighborConnectivity[Vertex, Edge]):
                Local: typing.TypeAlias = LsqCoeff

    def test_metaclass_call(self):
        with pytest.raises(TypeError, match="'class' statement"):
            common.ConnectivityMeta("C", (NeighborConnectivity,), {"Local": LsqCoeff})

    def test_base_is_not_a_declaration(self):
        with pytest.raises(TypeError, match="not a connectivity declaration"):
            common.connectivity_ref(NeighborConnectivity)
        with pytest.raises(TypeError, match="not a connectivity declaration"):
            common.local_dimension_of(NeighborConnectivity)


class TestRedefinition:
    """A declaration compares by its ref, like a dimension (ADR 0030, ADR 0031)."""

    SOURCE = """
        from gt4py.next.common import DimensionIndex, LocalDimensionIndex, NeighborConnectivity

        class V(DimensionIndex): ...
        class E(DimensionIndex): ...
        class V2E(NeighborConnectivity[V, E]{counts}):
            class Local(LocalDimensionIndex): ...
        """

    def test_same_declaration_is_the_same_connectivity(self, monkeypatch):
        name = "_redefined_connectivity_module"
        old = _declare_in_module(monkeypatch, name, self.SOURCE.format(counts="")).V2E
        new = _declare_in_module(monkeypatch, name, self.SOURCE.format(counts="")).V2E
        assert old is not new
        assert old == new and hash(old) == hash(new)
        assert common.connectivity_ref(old) is common.connectivity_ref(new)
        assert fingerprinting.lenient_fingerprinter(old) == fingerprinting.lenient_fingerprinter(
            new
        )

    def test_a_redefined_declaration_is_pickled_by_reference(self, monkeypatch):
        name = "_repickled_connectivity_module"
        old = _declare_in_module(monkeypatch, name, self.SOURCE.format(counts="")).V2E
        new = _declare_in_module(monkeypatch, name, self.SOURCE.format(counts="")).V2E
        assert pickle.loads(pickle.dumps(new)) is new
        with pytest.raises(pickle.PicklingError):
            pickle.dumps(old)
        # what the toolchain carries is the ref, which is pickled by value
        ref = common.connectivity_ref(old)
        assert pickle.loads(pickle.dumps(ref)) is ref

    def test_other_counts_make_another_connectivity(self, monkeypatch):
        name = "_recounted_connectivity_module"
        old = _declare_in_module(monkeypatch, name, self.SOURCE.format(counts="")).V2E
        new = _declare_in_module(
            monkeypatch, name, self.SOURCE.format(counts=", max_neighbors=3")
        ).V2E
        assert old != new
        assert old.offset_tag == new.offset_tag  # bound under the same key
        assert fingerprinting.lenient_fingerprinter(old) != fingerprinting.lenient_fingerprinter(
            new
        )


def _table_type(
    domain=(Vertex, V2E.Local),
    codomain=Edge,
    max_neighbors=4,
    skip_value=common._DEFAULT_SKIP_VALUE,
    dtype=np.int32,
) -> NeighborTableType:
    """The type of a table bound to no declaration, as `neighbor_table_type` describes it."""
    structure = common.ConnectivityType(
        domain=domain, codomain=codomain, skip_value=skip_value, dtype=core_defs.dtype(dtype)
    )
    return NeighborTableType(
        connectivity=structure,
        skip_value=skip_value,
        dtype=core_defs.dtype(dtype),
        max_neighbors=max_neighbors,
    )


class TestCheckNeighborTable:
    def test_matching_type(self):
        table_type = common.check_neighbor_table(V2E, _table_type())
        assert table_type.connectivity is common.connectivity_ref(V2E)

    def test_matching_table(self):
        table = constructors.as_connectivity(
            domain={Edge: 2, E2V.Local: 2}, codomain=Vertex, data=np.array([[0, 1], [1, 2]])
        )
        common.check_neighbor_table(E2V, table)

    def test_ref_is_accepted(self):
        common.check_neighbor_table(common.connectivity_ref(V2E), _table_type())

    def test_undeclared_counts_accept_any_table(self):
        common.check_neighbor_table(
            E2V, _table_type(domain=(Edge, E2V.Local), codomain=Vertex, max_neighbors=7)
        )

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"domain": (Vertex, E2V.Local)}, "its domain is"),
            ({"domain": (Edge, V2E.Local)}, "its domain is"),
            ({"codomain": Vertex}, "its codomain is"),
            ({"dtype": np.float64}, "is not integral"),
            ({"dtype": bool}, "is not integral"),
            ({"max_neighbors": 5}, "expected max_neighbors=4"),
            ({"skip_value": None}, "requires a skip value"),
        ],
    )
    def test_mismatch(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            common.check_neighbor_table(V2E, _table_type(**kwargs))

    def test_min_neighbors_exceeds_table(self):
        min_only = _declare(
            """
            class MinOnly(NeighborConnectivity[Vertex, Edge], min_neighbors=5):
                class Local(LocalDimensionIndex): ...
            """
        )["MinOnly"]
        for skip_value in (None, common._DEFAULT_SKIP_VALUE):
            with pytest.raises(ValueError, match="min_neighbors=5 exceeds"):
                common.check_neighbor_table(
                    min_only,
                    _table_type(
                        domain=(Vertex, min_only.Local), max_neighbors=3, skip_value=skip_value
                    ),
                )

    def test_not_a_neighbor_table(self):
        with pytest.raises(ValueError, match="expected a neighbor table"):
            common.check_neighbor_table(V2E, common.CartesianConnectivity(Vertex, 1))

    def test_skip_value_without_missing_neighbors(self):
        full = _declare(
            """
            class Full(NeighborConnectivity[Vertex, Edge], max_neighbors=2, min_neighbors=2):
                class Local(LocalDimensionIndex): ...
            """
        )["Full"]
        with pytest.raises(ValueError, match="has skip value"):
            common.check_neighbor_table(
                full, _table_type(domain=(Vertex, full.Local), max_neighbors=2)
            )

    def test_a_type_bound_to_another_declaration(self):
        sharer = _declare(
            """
            class V2EShared(NeighborConnectivity[Vertex, Edge]):
                Local: typing.TypeAlias = V2E.Local
            """
        )["V2EShared"]
        v2e_type = common.check_neighbor_table(V2E, _table_type())
        with pytest.raises(ValueError, match="bound to 'V2E'"):
            common.check_neighbor_table(sharer, v2e_type)


class TestNeighborTableType:
    @staticmethod
    def _v2e_shaped_table(codomain=Edge):
        return constructors.as_connectivity(
            domain={Vertex: 2, V2E.Local: 4},
            codomain=codomain,
            data=np.array([[0, 1, 2, -1], [1, 2, 3, 0]]),
            skip_value=common._DEFAULT_SKIP_VALUE,
        )

    def test_domain_and_codomain_come_from_the_declaration(self):
        table_type = common.check_neighbor_table(V2E, self._v2e_shaped_table())
        assert table_type.connectivity == common.connectivity_ref(V2E)
        assert table_type.domain == (
            common.dimension_definition(Vertex),
            common.dimension_definition(V2E.Local),
        )
        assert table_type.codomain == common.dimension_definition(Edge)
        assert table_type.max_neighbors == 4 and table_type.has_skip_values

    def test_a_declaration_class_is_converted_to_its_ref(self):
        table_type = NeighborTableType(
            connectivity=V2E, dtype=core_defs.dtype(np.int32), skip_value=-1, max_neighbors=4
        )
        assert table_type.connectivity is common.connectivity_ref(V2E)

    @pytest.mark.parametrize(
        "domain, skip_value, dtype, match",
        [
            ((Vertex,), None, np.int32, "two-dimensional"),
            ((Vertex, V2E.Local), -1, np.int32, "disagree"),
            ((Vertex, V2E.Local), None, np.int64, "disagree"),
        ],
    )
    def test_a_structure_must_agree(self, domain, skip_value, dtype, match):
        structure = common.ConnectivityType(
            domain=domain, codomain=Edge, skip_value=None, dtype=core_defs.dtype(np.int32)
        )
        with pytest.raises(ValueError, match=match):
            NeighborTableType(
                connectivity=structure,
                dtype=core_defs.dtype(dtype),
                skip_value=skip_value,
                max_neighbors=4,
            )

    def test_a_table_alone_has_its_structural_type(self):
        table = self._v2e_shaped_table()
        structure = table.__gt_type__()
        assert type(structure) is common.ConnectivityType
        assert common.neighbor_table_type(table).connectivity == structure
        assert common.neighbor_table_type(table).domain == structure.domain

    def test_structural_without_declarations(self):
        table = self._v2e_shaped_table()
        table_types = common.offset_provider_to_type({V2E.offset_tag: table})
        assert table_types[V2E.offset_tag].connectivity == table.__gt_type__()

    def test_bound_by_the_provider_key(self):
        # a sharer's table looks like its owner's but for the codomain: only the key tells
        # which declaration it is bound to
        sharer = _declare(
            """
            class V2V(NeighborConnectivity[Vertex, Vertex]):
                Local: typing.TypeAlias = V2E.Local
            """
        )["V2V"]
        v2e_table, v2v_table = self._v2e_shaped_table(), self._v2e_shaped_table(Vertex)
        table_types = common.offset_provider_to_type(
            {V2E.offset_tag: v2e_table, sharer.offset_tag: v2v_table, "undeclared": v2e_table},
            [V2E, sharer],
        )
        assert table_types[V2E.offset_tag].connectivity == common.connectivity_ref(V2E)
        assert table_types[sharer.offset_tag].connectivity == common.connectivity_ref(sharer)
        assert table_types[sharer.offset_tag].domain == table_types[V2E.offset_tag].domain
        assert table_types[sharer.offset_tag].codomain == common.dimension_definition(Vertex)
        # a key no declaration answers to leaves the table typed by its structure
        assert table_types["undeclared"].connectivity == v2e_table.__gt_type__()
        assert table_types["undeclared"].domain == table_types[V2E.offset_tag].domain

    def test_a_table_that_does_not_match_its_key(self):
        with pytest.raises(ValueError, match="its codomain is"):
            common.offset_provider_to_type({V2E.offset_tag: self._v2e_shaped_table(Vertex)}, [V2E])

    def test_two_declarations_under_one_offset_tag(self, monkeypatch):
        name = "_twice_declared_connectivity_module"
        source = TestRedefinition.SOURCE
        old = _declare_in_module(monkeypatch, name, source.format(counts="")).V2E
        new = _declare_in_module(monkeypatch, name, source.format(counts=", max_neighbors=3")).V2E
        with pytest.raises(ValueError, match="Two different declarations of 'V2E'"):
            common.offset_provider_to_type({}, [old, new])

    def test_sharers_must_agree_on_the_domain(self):
        sharer = _declare(
            """
            class E2EShared(NeighborConnectivity[Edge, Edge]):
                Local: typing.TypeAlias = V2E.Local
            """
        )["E2EShared"]
        with pytest.raises(ValueError, match="share the local dimension"):
            common.offset_provider_to_type({}, [V2E, sharer])

    def test_sharers_must_agree_on_the_counts(self):
        sharer = _declare(
            """
            class V2EShared(NeighborConnectivity[Vertex, Edge], max_neighbors=5):
                Local: typing.TypeAlias = V2E.Local
            """
        )["V2EShared"]
        with pytest.raises(ValueError, match="declare max_neighbors=4 and max_neighbors=5"):
            common.offset_provider_to_type({}, [sharer, V2E])

    def test_counts_are_compared_between_all_sharers(self):
        ns = _declare(
            """
            class Shared4(NeighborConnectivity[Vertex, Edge], max_neighbors=4):
                Local: typing.TypeAlias = LsqCoeff

            class Shared5(NeighborConnectivity[Vertex, Edge], max_neighbors=5):
                Local: typing.TypeAlias = LsqCoeff

            class Uncounted(NeighborConnectivity[Vertex, Edge]):
                Local: typing.TypeAlias = LsqCoeff
            """
        )
        common.offset_provider_to_type({}, [ns["Uncounted"], ns["Shared4"], ns["Uncounted"]])
        with pytest.raises(ValueError, match="declare max_neighbors=5 and max_neighbors=4"):
            common.offset_provider_to_type({}, [ns["Uncounted"], ns["Shared4"], ns["Shared5"]])

    def test_fingerprint_tells_the_declarations_apart(self):
        sharer = _declare(
            """
            class V2EShared(NeighborConnectivity[Vertex, Edge]):
                Local: typing.TypeAlias = V2E.Local
            """
        )["V2EShared"]
        table = self._v2e_shaped_table()
        owner_type = common.check_neighbor_table(V2E, table)
        sharer_type = common.check_neighbor_table(sharer, table)
        assert fingerprinting.strict_fingerprinter(
            owner_type
        ) != fingerprinting.strict_fingerprinter(sharer_type)
        assert fingerprinting.strict_fingerprinter(
            owner_type
        ) == fingerprinting.strict_fingerprinter(common.check_neighbor_table(V2E, table))


def _table(domain=(Vertex, V2E.Local), codomain=Edge, data=((0, 1, 2, 3), (1, 2, 3, 0))):
    """A table matching `V2E` by default, with skip values as `min_neighbors=3` requires."""
    data = np.array(data, dtype=np.int32)
    return constructors.as_connectivity(
        domain=dict(zip(domain, data.shape)),
        codomain=codomain,
        data=data,
        skip_value=common._DEFAULT_SKIP_VALUE,
    )


def _sharer(name: str = "V2EShared", counts: str = "") -> type[NeighborConnectivity]:
    return _declare(
        f"""
        class {name}(NeighborConnectivity[Vertex, Edge]{counts}):
            Local: typing.TypeAlias = V2E.Local
        """
    )[name]


class TestOffsetProvider:
    """Offset providers keyed by declarations (ADR 0031): normalization and checks."""

    def test_declaration_keys_become_offset_tags(self):
        sharer = _sharer()
        v2e_table, shared_table = _table(), _table()
        provider = common.as_tag_keyed_offset_provider({V2E: v2e_table, sharer: shared_table})
        assert provider == {V2E.Local.tag: v2e_table, sharer.tag: shared_table}

    def test_tag_keys_pass_through_where_not_strict(self):
        provider = {V2E.offset_tag: _table()}
        assert common.as_tag_keyed_offset_provider(provider, strict=False) is provider
        assert common.as_tag_keyed_offset_provider({}) == {}

    @pytest.mark.parametrize("key", [V2E.offset_tag, V2E.Local.tag, V2E.tag, "foo:bar"])
    def test_tag_keys_are_rejected_where_strict(self, key):
        # a tag is not resolved to the declaration it names, so its table could not be checked
        with pytest.raises(TypeError, match="not by names or tags"):
            common.as_tag_keyed_offset_provider({key: _table()})

    def test_bare_name_is_rejected_where_strict(self):
        with pytest.raises(TypeError, match=r"keyed by the 'NeighborConnectivity' declarations"):
            common.as_tag_keyed_offset_provider({"V2E": _table()})
        with pytest.raises(TypeError, match=r"\{V2E: v2e_table\}"):
            common.as_tag_keyed_offset_provider({V2E: _table(), "E2V": _table()})
        # the IR names offsets by any string
        provider = {"V2E": _table()}
        assert common.as_tag_keyed_offset_provider(provider, strict=False) is provider

    @pytest.mark.parametrize("strict", [True, False])
    @pytest.mark.parametrize(
        "key, match",
        [
            (V2E.Local, "it is a local dimension"),
            (common.dimension_definition(V2E.Local), "it is a local dimension"),
            (Vertex, "it is a dimension"),
            (1, "keyed by the 'NeighborConnectivity' declarations"),
        ],
    )
    def test_other_keys_are_rejected(self, key, match, strict):
        with pytest.raises(TypeError, match=match):
            common.as_tag_keyed_offset_provider({key: _table()}, strict=strict)

    def test_bare_base_class_is_rejected(self):
        with pytest.raises(TypeError, match="not a connectivity declaration"):
            common.as_tag_keyed_offset_provider({NeighborConnectivity: _table()})

    def test_binding_twice_is_rejected(self):
        with pytest.raises(ValueError, match="two tables under the offset tag"):
            common.as_tag_keyed_offset_provider(
                {V2E: _table(), V2E.offset_tag: _table()}, strict=False
            )

    def test_tables_are_checked(self):
        with pytest.raises(ValueError, match="'V2E' does not match its declaration"):
            common.as_tag_keyed_offset_provider({V2E: _table(codomain=Vertex)})
        # no skip values, as `min_neighbors=3 < max_neighbors=4` requires
        no_skips = constructors.as_connectivity(
            domain={Vertex: 2, V2E.Local: 4},
            codomain=Edge,
            data=np.zeros((2, 4), dtype=np.int32),
        )
        with pytest.raises(ValueError, match="requires a skip value"):
            common.as_tag_keyed_offset_provider({V2E: no_skips}, strict=False)

    def test_table_types_are_checked(self):
        table = _table()
        table_type = NeighborTableType(
            connectivity=V2E, dtype=table.dtype, skip_value=table.skip_value, max_neighbors=4
        )
        assert common.as_tag_keyed_offset_provider({V2E: table_type}) == {
            V2E.offset_tag: table_type
        }
        with pytest.raises(ValueError, match="'V2E' does not match its declaration"):
            common.as_tag_keyed_offset_provider(
                {V2E: dataclasses.replace(table_type, max_neighbors=5)}
            )

    def test_tag_keys_are_not_checked(self):
        # a tag is not resolved to the declaration it names
        common.as_tag_keyed_offset_provider({V2E.offset_tag: _table(codomain=Vertex)}, strict=False)

    def test_sharers_are_checked(self):
        sharer = _sharer()
        with pytest.raises(ValueError, match="'V2EShared' does not match its declaration"):
            common.as_tag_keyed_offset_provider({V2E: _table(), sharer: _table(codomain=Vertex)})
        # tables over one local dimension need one neighbor structure, also next to a tag key
        five = _table(data=((0, 1, 2, 3, 4), (1, 2, 3, 0, 4)))
        with pytest.raises(ValueError, match="4 and 5 neighbors per element"):
            common.as_tag_keyed_offset_provider({V2E: _table(), "some:tag": five}, strict=False)

    def test_sharer_declarations_must_agree(self):
        sharer = _sharer("V2EFive", counts=", max_neighbors=5")
        with pytest.raises(ValueError, match="declare max_neighbors=5 and max_neighbors=4"):
            common.as_tag_keyed_offset_provider(
                {V2E: _table(), sharer: _table(data=((0, 1, 2, 3, 4), (1, 2, 3, 0, 4)))}
            )

    def test_skip_positions_are_compared_only_on_request(self):
        sharer = _sharer()
        owner = _table(data=((0, 1, 2, -1), (1, 2, 3, 0)))
        consistent = _table(data=((3, 2, 1, -1), (0, 3, 2, 1)))
        inconsistent = _table(data=((3, 2, 1, 0), (0, 3, 2, -1)))
        common.check_shared_skip_positions(
            common.as_tag_keyed_offset_provider({V2E: owner, sharer: consistent})
        )
        # the call path does not read the tables
        provider = common.as_tag_keyed_offset_provider({V2E: owner, sharer: inconsistent})
        with pytest.raises(ValueError, match="skip values at different positions"):
            common.check_shared_skip_positions(provider)
        three_rows = _table(data=((0, 1, 2, -1), (1, 2, 3, 0), (2, 3, 0, 1)))
        with pytest.raises(ValueError, match=r"have the shapes \(2, 4\) and \(3, 4\)"):
            common.check_shared_skip_positions(
                {V2E.offset_tag: owner, sharer.offset_tag: three_rows}
            )

    def test_a_checked_provider_is_remembered(self, monkeypatch):
        calls = []
        check = common.connectivities.check_neighbor_table

        def counting_check(connectivity, table):
            calls.append(connectivity)
            return check(connectivity, table)

        monkeypatch.setattr(common.connectivities, "check_neighbor_table", counting_check)
        good = {V2E: _table()}
        common.as_tag_keyed_offset_provider(good)
        common.as_tag_keyed_offset_provider(good)
        common.as_tag_keyed_offset_provider(dict(good))  # other mapping, same tables
        assert len(calls) == 1
        # a failure is not remembered
        bad = {V2E: _table(codomain=Vertex)}
        for _ in range(2):
            with pytest.raises(ValueError, match="does not match its declaration"):
                common.as_tag_keyed_offset_provider(bad)
        assert len(calls) == 3
        # other tables are checked anew
        common.as_tag_keyed_offset_provider({V2E: _table()})
        assert len(calls) == 4

    def test_a_table_at_a_reused_address_is_checked_anew(self):
        V2E_REF = common.connectivity_ref(V2E)
        good = _table()
        common.as_tag_keyed_offset_provider({V2E: good})
        # the memo trusts an id only while that very table is alive
        (ref,) = common.offset_providers._CHECKED_OFFSET_PROVIDERS[(id(V2E_REF), id(good))]
        del good
        assert ref() is None
        # a mismatching table which happens to get the same id is not taken as checked
        bad = _table(codomain=Vertex)
        common.offset_providers._CHECKED_OFFSET_PROVIDERS[(id(V2E_REF), id(bad))] = (ref,)
        with pytest.raises(ValueError, match="does not match its declaration"):
            common.as_tag_keyed_offset_provider({V2E: bad})

    def test_checks_from_many_threads(self):
        # more tables than the memo holds, so that threads evict each other's entries
        tables = [
            _table() for _ in range(common.offset_providers._CHECKED_OFFSET_PROVIDERS_MAX + 44)
        ]
        errors: list[BaseException] = []

        def bind(seed: int) -> None:
            rng = np.random.default_rng(seed)
            try:
                for _ in range(500):
                    common.as_tag_keyed_offset_provider({V2E: tables[rng.integers(len(tables))]})
            except BaseException as error:
                errors.append(error)

        switch_interval = sys.getswitchinterval()
        sys.setswitchinterval(1e-6)
        try:
            threads = [threading.Thread(target=bind, args=(seed,)) for seed in range(8)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        finally:
            sys.setswitchinterval(switch_interval)
        assert errors == []

    def test_a_redefined_declaration_is_checked_anew(self, monkeypatch):
        name = "_rechecked_connectivity_module"
        source = TestRedefinition.SOURCE
        old = _declare_in_module(monkeypatch, name, source.format(counts="")).V2E
        table = _table(domain=(old.domain, old.Local), codomain=old.codomain)
        common.as_tag_keyed_offset_provider({old: table})
        new = _declare_in_module(monkeypatch, name, source.format(counts=", max_neighbors=3")).V2E
        with pytest.raises(ValueError, match="expected max_neighbors=3"):
            common.as_tag_keyed_offset_provider({new: table})

    def test_missing_entry_error_is_actionable(self):
        with pytest.raises(KeyError, match=r"keyed by the 'NeighborConnectivity' declarations"):
            common.get_offset({E2V.offset_tag: _table()}, V2E.offset_tag)

    def test_embedded_context_checks_declaration_keys(self):
        from gt4py.next import embedded

        with pytest.raises(ValueError, match="does not match its declaration"):
            with embedded.context.update(offset_provider={V2E: _table(codomain=Vertex)}):
                pass
        table = _table()
        with embedded.context.update(offset_provider={V2E: table}):
            assert embedded.context.get_offset_provider() == {V2E.offset_tag: table}

    def test_program_and_field_operator_calls(self):
        from gt4py.next import Dims, Field, field_operator, program

        @field_operator(backend=None)
        def first_neighbor(a: Field[Dims[Edge], np.float64]) -> Field[Dims[Vertex], np.float64]:
            return a(V2E[0])

        @program(backend=None)
        def prog(a: Field[Dims[Edge], np.float64], out: Field[Dims[Vertex], np.float64]):
            first_neighbor(a, out=out)

        a = constructors.as_field([Edge], np.arange(4, dtype=np.float64))
        for entry_point in (first_neighbor, prog):
            out = constructors.zeros({Vertex: 2}, dtype=np.float64)
            with pytest.raises(TypeError, match=r"\{V2E: v2e_table\}"):
                entry_point(a, out=out, offset_provider={"V2E": _table()})
            with pytest.raises(TypeError, match="it is a local dimension"):
                entry_point(a, out=out, offset_provider={V2E.Local: _table()})
            with pytest.raises(ValueError, match="does not match its declaration"):
                entry_point(a, out=out, offset_provider={V2E: _table(codomain=Vertex)})
            entry_point(a, out=out, offset_provider={V2E: _table()})
            assert np.array_equal(out.asnumpy(), [0.0, 1.0])


class TestConnectivityKeyOver:
    @staticmethod
    def _type(connectivity):
        return _table_type(domain=(connectivity.domain, common.local_dimension_of(connectivity)))

    def test_owner_is_preferred(self):
        shared = _declare(
            """
            class V2EShared(NeighborConnectivity[Vertex, Edge]):
                Local: typing.TypeAlias = V2E.Local
            """
        )["V2EShared"]
        provider = {shared.offset_tag: self._type(shared), V2E.offset_tag: self._type(V2E)}
        assert common.connectivity_key_over(provider, V2E.Local) == V2E.offset_tag
        assert (
            common.connectivity_key_over(provider, common.dimension_definition(V2E.Local))
            == V2E.offset_tag
        )
        with pytest.raises(TypeError, match="Expected a dimension"):
            common.connectivity_key_over(provider, V2E.Local.tag)

    def test_sharers_are_picked_independently_of_order(self):
        ns = _declare(
            """
            class SharedA(NeighborConnectivity[Vertex, Edge]):
                Local: typing.TypeAlias = V2E.Local

            class SharedB(NeighborConnectivity[Vertex, Edge]):
                Local: typing.TypeAlias = V2E.Local
            """
        )
        a, b = ns["SharedA"], ns["SharedB"]
        forward = {a.offset_tag: self._type(a), b.offset_tag: self._type(b)}
        backward = dict(reversed(forward.items()))
        assert (
            common.connectivity_key_over(forward, V2E.Local)
            == common.connectivity_key_over(backward, V2E.Local)
            == common.connectivity_key_over(backward, common.dimension_definition(V2E.Local))
            == min(a.offset_tag, b.offset_tag)
        )

    def test_sharers_are_matched_by_the_full_definition(self):
        shared = _declare(
            """
            class V2EShared(NeighborConnectivity[Vertex, Edge]):
                Local: typing.TypeAlias = V2E.Local
            """
        )["V2EShared"]
        provider = {shared.offset_tag: self._type(shared)}
        local = common.dimension_definition(V2E.Local)
        # the same tag with another kind is another dimension
        other_kind = common.DimensionDefinition(
            local.module, local.qualname, DimensionKind.HORIZONTAL
        )
        with pytest.raises(KeyError, match="No connectivity over the local dimension"):
            common.connectivity_key_over(provider, other_kind)

    def test_tables_are_searched_too(self):
        table = constructors.as_connectivity(
            domain={Vertex: 2, V2E.Local: 4}, codomain=Edge, data=np.zeros((2, 4), dtype=np.int32)
        )
        assert common.connectivity_key_over({"some.key": table}, V2E.Local) == "some.key"

    def test_nothing_bound(self):
        with pytest.raises(KeyError, match="No connectivity over the local dimension"):
            common.connectivity_key_over({E2V.offset_tag: self._type(E2V)}, V2E.Local)


class TestFrontendIntegration:
    def test_from_value_is_a_shift(self):
        assert type_translation.from_value(V2E) == ts.ShiftType(
            codomain=Edge, domain=(Vertex, V2E.Local), tag=V2E.Local.tag
        )

    def test_shift_type_str(self):
        assert str(type_translation.from_value(V2E)) == (
            f"Shift[{V2E.Local.tag}: {Edge} -> ({Vertex}, {V2E.Local})]"
        )
        assert str(ts.ShiftType(codomain=KDim, domain=(KDim,))) == f"Shift[{KDim} -> {KDim}]"

    def test_neighbor_index_accepts_numpy_integers(self):
        from gt4py.next import embedded

        table = constructors.as_connectivity(
            domain={Vertex: 2, V2E.Local: 4},
            codomain=Edge,
            data=np.array([[0, 1, 2, 3], [1, 2, 3, 0]]),
            skip_value=common._DEFAULT_SKIP_VALUE,
        )
        with embedded.context.update(offset_provider={V2E: table}):
            assert np.array_equal(V2E[np.int32(1)].asnumpy(), V2E[1].asnumpy())
            assert np.array_equal(V2E[1].asnumpy(), [1, 2])

    def test_neighbor_index_outside_embedded_execution(self):
        from gt4py.next.errors.exceptions import EmbeddedExecutionError

        with pytest.raises(EmbeddedExecutionError, match=r"'V2E\[1\]' selects neighbors"):
            V2E[1]

    def test_attribute_errors_are_dsl_errors(self):
        from gt4py.next import Dims, Field, errors
        from gt4py.next.ffront.func_to_foast import FieldOperatorParser

        def domain_of(a: Field[Dims[Edge], float]) -> Field[Dims[Vertex], float]:
            return a(V2E.domain)

        # NOTE: `V2E` is typed as a `ts.ShiftType`, whose `domain` is a field of the type, not a
        # value in DSL code
        with pytest.raises(errors.DSLError, match="has no attribute 'domain'"):
            FieldOperatorParser.apply_to_function(domain_of)

    def test_fingerprint_covers_the_declaration(self):
        def fingerprint_of(source: str) -> str:
            # lenient: `_declare` classes are not importable, as in a re-run notebook cell
            return fingerprinting.lenient_fingerprinter(_declare(source)["C"])

        base = fingerprint_of(
            """
            class C(NeighborConnectivity[Vertex, Edge]):
                class Local(LocalDimensionIndex): ...
            """
        )
        swapped = fingerprint_of(
            """
            class C(NeighborConnectivity[Edge, Vertex]):
                class Local(LocalDimensionIndex): ...
            """
        )
        counted = fingerprint_of(
            """
            class C(NeighborConnectivity[Vertex, Edge], max_neighbors=3):
                class Local(LocalDimensionIndex): ...
            """
        )
        assert len({base, swapped, counted}) == 3
        # strict: by the ref, without resolving the name
        assert fingerprinting.strict_fingerprinter(V2E) != fingerprinting.strict_fingerprinter(E2V)

    def test_grid_type_deduction(self):
        assert (
            transform_utils._deduce_grid_type(None, [Vertex, V2E]) is common.GridType.UNSTRUCTURED
        )
        with pytest.raises(ValueError, match="CARTESIAN"):
            transform_utils._deduce_grid_type(common.GridType.CARTESIAN, [V2E])


class TestMultiDimensionIndex:
    def test_indexes_a_neighbor_table(self):
        position = common.MultiDimensionIndex(Vertex(1), V2E.Local(2))
        assert position.dims == (Vertex, V2E.Local)
        assert _table()[position].as_scalar() == 3

    def test_indexes_a_sparse_field(self):
        sparse = constructors.as_field([Vertex, V2E.Local], np.arange(8.0).reshape(2, 4))
        assert sparse[common.MultiDimensionIndex(Vertex(1), V2E.Local(2))].as_scalar() == 6.0

    def test_is_a_tuple_of_indices(self):
        position = common.MultiDimensionIndex(Vertex(1), V2E.Local(2))
        assert position == (Vertex(1), V2E.Local(2))
        assert hash(position) == hash((Vertex(1), V2E.Local(2)))
        assert type(position[:1]) is tuple

    def test_pickle_and_copy(self):
        import copy

        position = common.MultiDimensionIndex(Vertex(1), V2E.Local(2))
        for clone in (
            pickle.loads(pickle.dumps(position)),
            copy.copy(position),
            copy.deepcopy(position),
        ):
            assert type(clone) is common.MultiDimensionIndex
            assert clone == position

    @pytest.mark.parametrize(
        "indices",
        [
            (V2E.Local(0),),
            (Vertex(0), Edge(1)),
            (Vertex(0), 1),
            (0,),
            (Vertex(0),),  # a position in a product needs a local index
            (LsqCoeff(0), V2E.Local(1)),  # the primary index is non-local
        ],
    )
    def test_rejects_other_shapes(self, indices):
        with pytest.raises(TypeError, match="MultiDimensionIndex"):
            common.MultiDimensionIndex(*indices)

    @pytest.mark.parametrize(
        "local_dim",
        [
            LsqCoeff,  # declared on its own
            KindLocal,  # local by its kind, not by `LocalDimensionIndex`
            common.synthesize_dimension(common.dimension_definition(V2E.Local)),  # a stand-in
        ],
    )
    def test_any_local_dimension(self, local_dim):
        position = common.MultiDimensionIndex(Vertex(1), local_dim(2))
        assert position.dims == (Vertex, local_dim)

    def test_does_not_check_which_connectivity_indexes_the_local_dimension(self):
        # A local dimension does not know its connectivities (ADR 0031), so `V2E.Local` is not
        # known to run over the neighbors of a vertex.
        position = common.MultiDimensionIndex(Edge(0), V2E.Local(1))
        assert position.dims == (Edge, V2E.Local)
