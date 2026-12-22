# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import copy
import enum
import numbers
import sys
import types
import typing
from typing import (
    Any,
    Callable,
    ClassVar,
    Dict,
    Final,
    ForwardRef,
    Generic,
    List,
    Literal,
    MutableSequence,
    Optional,
    Sequence,
    Set,  # noqa: F401 [unused-import] used in exec() context
    Tuple,
    Type,
    TypeVar,
    Union,
    cast,
    no_type_check,
)

import devtools
import factory
import frozendict
import pytest
import pytest_factoryboy as pytfboy

from gt4py.eve import datamodels, exceptions, utils


T = TypeVar("T")
U = TypeVar("U")


SAMPLE_MODEL_FACTORIES: List[factory.Factory] = []


def register_factory(
    factory_class: Optional[factory.Factory] = None,
    *,
    model_fixture: Optional[str] = None,
    collection: Optional[MutableSequence[factory.Factory]] = None,
) -> Union[factory.Factory, Callable[[factory.Factory], factory.Factory]]:
    def _decorator(factory: factory.Factory) -> factory.Factory:
        if collection is not None:
            collection.append(factory)
        return pytfboy.register(factory, model_fixture)

    return _decorator(factory_class) if factory_class is not None else _decorator


class SampleEnum(enum.Enum):
    FOO = "foo"
    BLA = "bla"


class SampleClass:
    pass


class EmptyModel(datamodels.DataModel):
    pass


@register_factory(collection=SAMPLE_MODEL_FACTORIES)
class EmptyModelFactory(factory.Factory):
    class Meta:
        model = EmptyModel


class IntModel(datamodels.DataModel):
    value: int


@register_factory(collection=SAMPLE_MODEL_FACTORIES)
class IntModelFactory(factory.Factory):
    class Meta:
        model = IntModel

    value = 1


class AnyModel(datamodels.DataModel):
    value: Any


@register_factory(collection=SAMPLE_MODEL_FACTORIES)
class AnyModelFactory(factory.Factory):
    class Meta:
        model = AnyModel

    value = ("any", "value")


class GenericModel(datamodels.GenericDataModel, Generic[T]):
    value: T


@register_factory(collection=SAMPLE_MODEL_FACTORIES)
class GenericModelFactory(factory.Factory):
    class Meta:
        model = GenericModel

    value = "generic value"


@pytest.fixture(params=SAMPLE_MODEL_FACTORIES)
def example_model_factory(request) -> datamodels.DataModel:
    return request.param


# --- Tests ---
# Test generated members
def test_datamodel_class_members(example_model_factory):
    model = example_model_factory()
    model_class = model.__class__

    assert hasattr(model_class, "__init__")
    assert hasattr(model_class, "__datamodel_fields__")
    assert isinstance(model_class.__datamodel_fields__, utils.FrozenNamespace)
    assert hasattr(model_class, "__datamodel_params__")
    assert isinstance(model_class.__datamodel_params__, utils.FrozenNamespace)
    assert hasattr(model_class, "__datamodel_root_validators__")
    assert isinstance(model_class.__datamodel_root_validators__, tuple)


def test_devtools_compatibility(example_model_factory):
    model = example_model_factory()
    model_class = model.__class__
    formatted_string = devtools.pformat(model)

    assert hasattr(model_class, "__pretty__")
    assert callable(model_class.__pretty__)
    assert f"{model_class.__name__}(" in formatted_string
    for name in model_class.__datamodel_fields__.keys():
        assert f"{name}=" in formatted_string


class TestInitialization:
    def test_init(self):
        @datamodels.datamodel
        class Model:
            value: int
            enum_value: SampleEnum
            list_value: List[int]

        model = Model(value=1, enum_value=SampleEnum.FOO, list_value=[1, 2, 3])
        assert model.value == 1
        assert model.enum_value == SampleEnum.FOO
        assert model.list_value == [1, 2, 3]

    def test_custom_init(self):
        @no_type_check
        @datamodels.datamodel
        class ModelWithCustomInit:
            value: float
            enum_value: SampleEnum
            list_value: List[float]

            def __init__(self: datamodels.DataModel, single_value: float) -> None:
                self.__auto_init__(single_value, SampleEnum.BLA, [1.0] * int(single_value))

        model = ModelWithCustomInit(3.5)
        assert model.value == 3.5
        assert model.enum_value == SampleEnum.BLA
        assert model.list_value == [1.0, 1.0, 1.0]

    def test_init_hooks(self):
        @datamodels.datamodel
        class ModelWithInitHooks:
            value: float
            STATIC_INT: ClassVar[int] = 0

            def __pre_init__(self) -> None:
                self.__class__.STATIC_INT += 1

            def __post_init__(self) -> None:
                self.value *= 10

        assert ModelWithInitHooks.STATIC_INT == 0
        model = ModelWithInitHooks(3.5)
        assert ModelWithInitHooks.STATIC_INT == 1
        assert model.value == 3.5 * 10

    def test_custom_init_and_hooks(self):
        @datamodels.datamodel
        class ModelWithCustomInitAndHooks:
            value: float
            STATIC_INT: ClassVar[int] = 0

            def __init__(self: datamodels.DataModel, str_value: str) -> None:
                self.__auto_init__(float(str_value))

            def __pre_init__(self) -> None:
                self.__class__.STATIC_INT += 1

            def __post_init__(self) -> None:
                self.value *= 10

        assert ModelWithCustomInitAndHooks.STATIC_INT == 0
        model = ModelWithCustomInitAndHooks("-5.25")
        assert ModelWithCustomInitAndHooks.STATIC_INT == 1
        assert model.value == -5.25 * 10

    def test_non_datamodels_init(self):
        @datamodels.datamodel
        class ModelWithReallyCustomInit:
            value: float
            STATIC_INT: ClassVar[int] = 0

            def __init__(self, str_value: str) -> None:
                self.value = float(str_value)

            def __pre_init__(self) -> None:
                self.__class__.STATIC_INT += 1

            def __post_init__(self) -> None:
                self.value *= 10

        assert ModelWithReallyCustomInit.STATIC_INT == 0
        model = ModelWithReallyCustomInit("-5.25")
        assert ModelWithReallyCustomInit.STATIC_INT == 0
        assert model.value == -5.25


def test_kw_only_model():
    @datamodels.datamodel
    class Model:
        int_value: int
        str_value: str

    @datamodels.datamodel(kw_only=True)
    class KwModel:
        int_value: int
        str_value: str

    @datamodels.datamodel(kw_only=False)
    class NotKwModel:
        int_value: int
        str_value: str

    model = Model(1, "foo")
    kw_model = KwModel(int_value=1, str_value="foo")
    not_kw_model = NotKwModel(1, str_value="foo")
    assert (model.int_value, model.str_value) == (kw_model.int_value, kw_model.str_value)
    assert (model.int_value, model.str_value) == (not_kw_model.int_value, not_kw_model.str_value)

    with pytest.raises(TypeError, match="takes 1 positional argument but 3 were given"):
        KwModel(1, "foo")

    with pytest.raises(TypeError, match="takes 1 positional argument but 2 positional"):
        KwModel(1, str_value="foo")

    @datamodels.datamodel
    class MixedModel:
        int_value: int
        str_value: str = datamodels.field(kw_only=True)

    assert MixedModel(int_value=3, str_value="foo") == MixedModel(3, str_value="foo")

    with pytest.raises(TypeError, match="takes 2 positional arguments but 3 were given"):
        MixedModel(3, "foo")


def test_slots():
    class Model:
        as_int: int
        a_str: str

    assert "__dict__" in dir(Model)
    assert "__slots__" not in Model.__dict__

    SlottedModel = datamodels.datamodel(Model, slots=True)
    model = SlottedModel(33, "foo")

    assert (model.as_int, model.a_str) == (33, "foo")
    assert "__dict__" not in dir(model)
    assert "__slots__" in SlottedModel.__dict__
    assert SlottedModel is not Model

    class OtherModel:
        as_int: int
        a_str: str

    assert "__dict__" in dir(OtherModel)
    assert "__dicts__" not in OtherModel.__dict__

    DataModel = datamodels.datamodel(OtherModel, slots=False)
    model = DataModel(33, "foo")

    assert (model.as_int, model.a_str) == (33, "foo")
    assert "__dict__" in dir(model)
    assert "__slots__" not in DataModel.__dict__
    assert DataModel is OtherModel


class TestConversion:
    def test_simple_coertion_in_decorator(self):
        @datamodels.datamodel(coerce=True)
        class CoercedModel:
            as_int: int
            a_str: str

        instance = CoercedModel(-2, "2")
        assert instance.as_int == -2
        assert instance.a_str == "2"

        instance = CoercedModel(-2, 2)
        assert instance.as_int == -2
        assert instance.a_str == "2"

        A_STR = """
            Lorem ipsum dolor sit amet, nonumy accusam suscipit et mei, ipsum saperet no nec,
            te volumus insolens nam. Verear scripserit delicatissimi cu vis, eam graeci facete in.
            Atqui inani maiorum sea ex. Vim vidit intellegam eu. Mei dico lorem eu, at per paulo
            aperiri admodum. Summo iriure consequuntur per ea, his ex amet tacimates.
        """
        instance = CoercedModel("-2", A_STR)
        assert instance.as_int == -2
        assert instance.a_str == A_STR
        assert instance.a_str is A_STR

    def test_simple_coertion_in_fields(self):
        class PartiallyCoercedModel(datamodels.DataModel):
            as_int: int = datamodels.field(converter="coerce")
            only_int: int

        instance = PartiallyCoercedModel(-2, 2)
        assert instance.as_int == -2
        assert instance.only_int == 2

        instance = PartiallyCoercedModel("-2", 2)
        assert instance.as_int == -2
        assert instance.only_int == 2

        with pytest.raises(TypeError, match="only_int"):
            PartiallyCoercedModel("-2", "2")

        class PartiallyCoercedModel(datamodels.DataModel):
            as_int: datamodels.Coerced[int]
            only_int: int

        instance = PartiallyCoercedModel(-2, 2)
        assert instance.as_int == -2
        assert instance.only_int == 2

        instance = PartiallyCoercedModel("-2", 2)
        assert instance.as_int == -2
        assert instance.only_int == 2

        with pytest.raises(TypeError, match="only_int"):
            PartiallyCoercedModel("-2", "2")

    def test_custom_coertion_in_fields(self):
        class CustomCoercedModel(datamodels.DataModel):
            as_int: int = datamodels.field(converter=int)
            only_int: int

        instance = CustomCoercedModel(-2, 2)
        assert instance.as_int == -2
        assert instance.only_int == 2

        instance = CustomCoercedModel("-2", 2)
        assert instance.as_int == -2
        assert instance.only_int == 2

        with pytest.raises(TypeError, match="only_int"):
            CustomCoercedModel("-2", "2")

        with pytest.raises(
            TypeError, match="'CustomCoercedModel.as_int' which already defines a custom converter"
        ):

            class CustomCoercedModel(datamodels.DataModel):
                as_int: datamodels.Coerced[int] = datamodels.field(converter=int)
                only_int: int

    def test_coertion_of_collections(self):
        @datamodels.datamodel(coerce=True)
        class ModelWithCollections:
            items: List[int]
            table: Dict[int, Tuple[str, str]]

        instance = ModelWithCollections([], {})
        assert instance.items == []
        assert instance.table == {}

        instance = ModelWithCollections([1, 2], {2: ("two", "zwei")})
        assert instance.items == [1, 2]
        assert instance.table == {2: ("two", "zwei")}

        instance = ModelWithCollections((-1, -2), [(2, ("two", "zwei")), (3, ("three", "drei"))])
        assert instance.items == [-1, -2]
        assert instance.table == {2: ("two", "zwei"), 3: ("three", "drei")}

        with pytest.raises(TypeError, match="items"):
            instance = ModelWithCollections(["1", "2"], {})
        with pytest.raises(TypeError, match="items"):
            instance = ModelWithCollections(("1", "2"), {})


class TestAnnotationMarkers:
    def test_coerced_marker(self):
        @datamodels.datamodel
        class CoercedModel:
            as_int: datamodels.Coerced[int]
            only_str: str

        instance = CoercedModel(-2, "2")
        assert instance.as_int == -2
        assert instance.only_str == "2"

        instance = CoercedModel("-2", "2")
        assert instance.as_int == -2
        assert instance.only_str == "2"

        with pytest.raises(TypeError, match="only_str"):
            CoercedModel("-2", 2)

    def test_unchecked_marker(self):
        @datamodels.datamodel
        class UncheckedModel:
            as_int: datamodels.Unchecked[int]
            only_int: int

        instance = UncheckedModel(-2, 2)
        assert instance.as_int == -2
        assert instance.only_int == 2

        instance = UncheckedModel(-2.5, 2)
        assert instance.as_int == -2.5
        assert instance.only_int == 2

        with pytest.raises(TypeError, match="only_int"):
            instance = UncheckedModel(-2.5, 2.5)

    def test_combined_markers(self):
        @datamodels.datamodel
        class UncheckedAndCoercedModel:
            a: datamodels.Unchecked[datamodels.Coerced[int]]
            b: datamodels.Coerced[datamodels.Unchecked[int]]

        instance = UncheckedAndCoercedModel(-2.5, "-2")
        assert instance.a == -2 == instance.b

        instance = UncheckedAndCoercedModel("-2", -2.5)
        assert instance.a == -2 == instance.b


class TestTypeValidationFactory:
    def test_no_factory(self):
        @datamodels.datamodel(type_validation_factory=None)
        class UnsafeModel:
            an_int: int
            a_float: float

        model = UnsafeModel("foo", "bar")
        assert isinstance(model, UnsafeModel)
        assert model.an_int, model.a_float == ("foo", "bar")

    def test_custom_type_validation_factory(self):
        def custom_factory(type_hint, name):
            if type_hint is int:

                def _validator(model, attrib, value):
                    if value % 2:
                        raise TypeError("FOO")

                return _validator

            else:
                return lambda model, attrib, value: None

        @datamodels.datamodel(type_validation_factory=custom_factory)
        class BooModel:
            an_int: int
            a_float: float

        model = BooModel(2, 2.0)
        assert model.an_int, model.a_float == (2, 2.0)

        model = BooModel(2, "a float")
        assert model.an_int, model.a_float == (2, "a float")

        with pytest.raises(TypeError, match="FOO"):
            model = BooModel(3, 2.0)


def test_default_values():
    @datamodels.datamodel
    class Model:
        bool_value: bool
        int_value: int = 1
        enum_value: SampleEnum = SampleEnum.FOO
        any_value: Any = datamodels.field(default="ANY")

    model = Model(False)
    with pytest.raises(TypeError, match="'bool_value'"):
        Model()

    assert model.bool_value is False
    assert model.int_value == 1
    assert model.enum_value == SampleEnum.FOO
    assert model.any_value == "ANY"

    @datamodels.datamodel
    class WrongModel:
        bool_value: bool = 1

    with pytest.raises(TypeError, match="'WrongModel.bool_value'"):
        WrongModel()


def test_default_factories():
    @datamodels.datamodel
    class Model:
        list_value: List[int] = datamodels.field(default_factory=list)
        dict_value: Dict[str, int] = datamodels.field(default_factory=lambda: {"one": 1})

    model = Model()

    assert model.list_value == []
    assert model.dict_value == {"one": 1}

    @datamodels.datamodel
    class WrongModel:
        list_value: List[int] = datamodels.field(default_factory=tuple)

    with pytest.raises(TypeError, match="'WrongModel.list_value'"):
        WrongModel()


# Test field specification
SAMPLE_TYPE_DATA: Final = [
    ("bool", [True, False], [1, "True"]),
    ("int", [1, -1], [1.0, True, "1"]),
    ("float", [1.0], [1, "1.0"]),
    ("str", ["", "one"], [1, ("one",)]),
    ("complex", [1j], [1, 1.0, "1j"]),
    ("bytes", [b"bytes", b""], ["string", ["a"]]),
    ("typing.Any", ["any"], tuple()),
    ("typing.Literal[1, 1.0, True]", [1, 1.0, True], [False]),
    ("typing.Tuple[int, str]", [(3, "three")], [(), (3, 3)]),
    ("typing.Tuple[int, ...]", [(1, 2, 3), ()], [3, (3, "three")]),
    ("typing.List[int]", ([1, 2, 3], []), (1, [1.0])),
    ("typing.Set[int]", ({1, 2, 3}, set()), (1, [1], (1,), {1: None})),
    ("typing.Dict[int, str]", ({}, {3: "three"}), ([(3, "three")], 3, "three", [])),
    ("typing.Sequence[int]", ([1, 2, 3], [], (1, 2, 3), tuple()), (1, [1.0], {1})),
    ("typing.MutableSequence[int]", ([1, 2, 3], []), ((1, 2, 3), tuple(), 1, [1.0], {1})),
    ("typing.Set[int]", ({1, 2, 3}, set()), (1, [1], (1,), {1: None})),
    ("typing.Union[int, float, str]", [1, 3.0, "one"], [[1], [], 1j]),
    pytest.param(
        "int | float | str",
        [1, 3.0, "one"],
        [[1], [], 1j],
    ),
    pytest.param(
        "typing.List[int|float]",
        [[1, 2.0], []],
        [1, 2.0, [1, "2.0"]],
    ),
    ("typing.Optional[int]", [1, None], [[1], [], 1j]),
    (
        "typing.Dict[Union[int, float, str], Union[Tuple[int, Optional[float]], Set[int]]]",
        [{1: (2, 3.0)}, {1.0: (2, None)}, {"1": {1, 2}}],
        [{(1, 1.0, "1"): set()}, {1: [1]}, {"1": (1,)}],
    ),
]


@pytest.mark.parametrize(["type_hint", "valid_values", "wrong_values"], SAMPLE_TYPE_DATA)
def test_field_type_hint(type_hint: str, valid_values: Sequence[Any], wrong_values: Sequence[Any]):
    context: Dict[str, Any] = {}
    exec(
        f"""
@datamodels.datamodel
class Model:
    value: {type_hint}
""",
        globals(),
        context,
    )
    Model = context["Model"]

    field_type = Model.__datamodel_fields__.value.type
    if isinstance(field_type, str):
        field_type = eval(field_type)
    assert field_type == eval(type_hint)

    for value in valid_values:
        Model(value=value)

    for value in wrong_values:
        with pytest.raises((TypeError, ValueError), match="'Model.value'"):
            Model(value=value)


def test_custom_class_type_hint():
    @datamodels.datamodel
    class Model1:
        value: SampleEnum

    Model1(value=SampleEnum.FOO)

    class SampleClassChild(SampleClass):
        pass

    class SampleClassGrandChild(SampleClassChild):
        pass

    @datamodels.datamodel
    class Model2:
        value: SampleClass

    Model2(value=SampleClass())
    Model2(value=SampleClassChild())
    Model2(value=SampleClassGrandChild())

    class AnotherClass:
        pass

    with pytest.raises(TypeError, match="value"):
        Model1(value=AnotherClass())
    with pytest.raises(TypeError, match="value"):
        Model2(value=AnotherClass())


class MyType:
    def __init__(self, value: Any) -> None:
        self.value = value

    def add(self, something) -> None:
        return self.value + something

    @classmethod
    def __type_validator__(cls) -> datamodels.FieldValidator:
        def _custom_validator(
            instance: datamodels.DataModel, attribute: datamodels.Attribute, value: Any
        ) -> None:
            if not (hasattr(value, "value") and hasattr(value, "add")):
                raise TypeError("Invalid value type for '{attribute.name}' field.")

        return _custom_validator


@datamodels.datamodel
class GlobalRecursiveModel:
    value: Optional[GlobalRecursiveModel] = None
    others: Optional[Dict[Literal["A", "B"], Union[str, GlobalRecursiveModel]]] = None


def test_deferred_class_type_hint():
    # Model defined in a module global context
    assert isinstance(GlobalRecursiveModel.__datamodel_fields__.value.type, ForwardRef)
    assert isinstance(GlobalRecursiveModel.__datamodel_fields__.others.type, ForwardRef)

    m1 = GlobalRecursiveModel()
    m2 = GlobalRecursiveModel(value=m1)
    m3 = GlobalRecursiveModel(value=m2)
    GlobalRecursiveModel(value=m2, others={"A": m3, "B": "something"})

    with pytest.raises(TypeError, match="value"):
        GlobalRecursiveModel(value="wrong_value")
    with pytest.raises(TypeError, match="others"):
        GlobalRecursiveModel(others={"A": -1})
    with pytest.raises(TypeError, match="others"):
        GlobalRecursiveModel(others={"a": "wrong"})

    assert GlobalRecursiveModel.__datamodel_fields__.value.type.__args__[0] == GlobalRecursiveModel
    assert (
        GlobalRecursiveModel.__datamodel_fields__.others.type.__args__[0].__args__[1].__args__[1]
        == GlobalRecursiveModel
    )

    # Models defined in a non-global context
    @datamodels.datamodel
    class RecursiveModel:
        int_value: int
        list_value: List[RecursiveModel]

    assert isinstance(RecursiveModel.__datamodel_fields__.list_value.type, ForwardRef)
    datamodels.update_forward_refs(RecursiveModel, {"RecursiveModel": RecursiveModel})
    assert RecursiveModel.__datamodel_fields__.list_value.type.__args__[0] == RecursiveModel

    m1 = RecursiveModel(int_value=1, list_value=[])
    m2 = RecursiveModel(int_value=1, list_value=[m1])
    RecursiveModel(int_value=1, list_value=[m1, m2])

    with pytest.raises(TypeError, match="list_value"):
        RecursiveModel(int_value=1, list_value=["wrong_value"])

    @datamodels.datamodel
    class CollectorModel:
        value1: NotYetDefinedModel1
        value2: NotYetDefinedModel2

    @datamodels.datamodel
    class NotYetDefinedModel1:
        int_value: int

    @datamodels.datamodel
    class NotYetDefinedModel2:
        int_value: int

    assert isinstance(CollectorModel.__datamodel_fields__.value1.type, ForwardRef)
    assert isinstance(CollectorModel.__datamodel_fields__.value2.type, ForwardRef)
    datamodels.update_forward_refs(
        CollectorModel,
        {"NotYetDefinedModel1": NotYetDefinedModel1, "NotYetDefinedModel2": NotYetDefinedModel2},
    )
    assert CollectorModel.__datamodel_fields__.value1.type == NotYetDefinedModel1
    assert CollectorModel.__datamodel_fields__.value2.type == NotYetDefinedModel2

    CollectorModel(value1=NotYetDefinedModel1(int_value=1), value2=NotYetDefinedModel2(int_value=2))
    with pytest.raises(TypeError, match="value2"):
        CollectorModel(value1=NotYetDefinedModel1(int_value=1), value2=2)


def test_field_redefinition():
    class Model(datamodels.DataModel):
        value: int = 0

    assert Model().value == 0

    # Redefinition with same type
    class ChildModel1(Model):
        value: int = 1

    assert ChildModel1().value == 1

    # Redefinition with different type
    class ChildModel2(Model):
        value: float = 2.2  # type: ignore  # redefining value as float on purpose

    assert ChildModel2().value == 2.2

    with pytest.raises(TypeError, match="value"):
        assert ChildModel2(value=2)


def test_class_vars():
    @datamodels.datamodel
    class Model:
        value: Any
        default_value: Any = None

        class_var: ClassVar[int] = 0

    field_names = set(Model.__datamodel_fields__.keys())
    assert field_names == {"value", "default_value"}
    assert hasattr(Model, "class_var")
    assert Model.class_var == 0


def test_missing_annotations():
    with pytest.raises(TypeError, match="other_value"):

        class Model(datamodels.DataModel):
            other_value = datamodels.field(default=None)


# Test custom validators
class ModelWithValidators(datamodels.DataModel):
    bool_value: bool = False
    int_value: int = 0
    even_int_value: int = 2
    float_value: float = 0.0
    str_value: str = ""
    extra_value: Optional[Any] = None

    @datamodels.validator("bool_value")
    def _bool_value_validator(
        self: datamodels.DataModel, attribute: datamodels.Attribute, value: Any
    ) -> None:
        assert isinstance(self, ModelWithValidators)

    @datamodels.validator("int_value")
    def _int_value_validator(
        self: datamodels.DataModel, attribute: datamodels.Attribute, value: Any
    ) -> None:
        if value < 0:
            raise ValueError(f"'{attribute.name}' must be larger or equal to 0")

    @datamodels.validator("even_int_value")
    def _even_int_value_validator(
        self: datamodels.DataModel, attribute: datamodels.Attribute, value: Any
    ) -> None:
        if value % 2:
            raise ValueError(f"'{attribute.name}' must be an even number")

    @datamodels.validator("float_value")
    def _float_value_validator(
        self: datamodels.DataModel, attribute: datamodels.Attribute, value: Any
    ) -> None:
        if value > 3.14159:
            raise ValueError(f"'{attribute.name}' must be lower or equal to 3.14159")

    @datamodels.validator("str_value")
    def _str_value_validator(
        self: datamodels.DataModel, attribute: datamodels.Attribute, value: Any
    ) -> None:
        # This kind of validation should arguably happen in a root_validator, but
        # since float_value is defined before str_value, it should have been
        # already validated at this point
        if value == str(cast(ModelWithValidators, self).float_value):
            raise ValueError(f"'{attribute.name}' must be different to 'float_value'")

    @datamodels.validator("extra_value")
    def _extra_value_validator(
        self: datamodels.DataModel, attribute: datamodels.Attribute, value: Any
    ) -> None:
        if bool(value):
            raise ValueError(f"'{attribute.name}' must be equivalent to False")


class ChildModelWithValidators(ModelWithValidators):
    pass


@typing.no_type_check
@pytest.mark.parametrize("model_class", [ModelWithValidators, ChildModelWithValidators])
def test_field_validators(model_class: Type[Union[ModelWithValidators, ChildModelWithValidators]]):
    with pytest.raises(ValueError, match="int_value"):
        model_class(int_value=-1)

    model_class(even_int_value=-2)
    with pytest.raises(ValueError, match="even_int_value"):
        model_class(even_int_value=1)

    model_class(float_value=-2.0)
    with pytest.raises(ValueError, match="float_value"):
        model_class(float_value=4.0)

    with pytest.raises(ValueError, match="str_value"):
        model_class(float_value=1.0, str_value="1.0")

    with pytest.raises(ValueError, match="extra_value"):
        model_class(extra_value=1)

    model_class(extra_value=False)
    model_class(extra_value=0)
    model_class(extra_value="")
    model_class(extra_value=[])
    with pytest.raises(ValueError, match="extra_value"):
        model_class(extra_value=1)


def test_new_field_validators_in_subclass():
    class ChildModelWithValidators(ModelWithValidators):
        @datamodels.validator("int_value")
        def _int_value_validator(self, attribute, value) -> None:
            if value > 10:
                raise ValueError(f"'{attribute.name}' must be lower or equal to 10")

    ChildModelWithValidators(int_value=1)
    with pytest.raises(ValueError, match="int_value"):
        ChildModelWithValidators(int_value=-1)
    with pytest.raises(ValueError, match="int_value"):
        ChildModelWithValidators(int_value=11)


def test_field_validators_in_overwritten_field_in_subclass():
    class ChildModelWithValidators(ModelWithValidators):
        int_value: int = 0

        @datamodels.validator("int_value")
        def _int_value_validator(self, attribute, value) -> None:
            if value > 10:
                raise ValueError(f"'{attribute.name}' must be lower or equal to 10")

    ChildModelWithValidators(int_value=1)
    ChildModelWithValidators(int_value=-1)  # Test new field definition
    with pytest.raises(ValueError, match="int_value"):
        ChildModelWithValidators(int_value=11)

    # Overwrite field definition with a new type
    class AnotherChildModelWithValidators(ModelWithValidators):
        extra_value: float = 0.0

        @datamodels.validator("extra_value")
        def _extra_value_validator(self, attribute, value) -> None:
            if value < 0.0:
                raise ValueError(f"'{attribute.name}' must be a positive number")

    AnotherChildModelWithValidators(extra_value=0.0)
    AnotherChildModelWithValidators(extra_value=1.0)
    with pytest.raises(ValueError, match="extra_value"):
        AnotherChildModelWithValidators(extra_value=-1.0)


class ModelWithRootValidators(datamodels.DataModel):
    int_value: int
    float_value: float
    str_value: str

    class_counter: ClassVar[int] = 0

    @datamodels.root_validator
    @classmethod
    def _root_validator(cls: Type[datamodels.DataModel], instance: datamodels.DataModel) -> None:
        assert cls is type(instance)
        assert issubclass(cls, ModelWithRootValidators)
        assert isinstance(instance, ModelWithRootValidators)
        cls.class_counter = 0

    @datamodels.root_validator
    @classmethod
    def _another_root_validator(
        cls: Type[datamodels.DataModel], instance: datamodels.DataModel
    ) -> None:
        cls = cast(Type[ModelWithRootValidators], cls)
        instance = cast(ModelWithRootValidators, instance)
        assert cls.class_counter == 0
        cls.class_counter += 1

    @datamodels.root_validator
    @classmethod
    def _final_root_validator(
        cls: Type[datamodels.DataModel], instance: datamodels.DataModel
    ) -> None:
        cls = cast(Type[ModelWithRootValidators], cls)
        instance = cast(ModelWithRootValidators, instance)
        assert cls.class_counter == 1
        cls.class_counter += 1

        if instance.int_value == instance.float_value:
            raise ValueError("'int_value' and 'float_value' must be different")


class ChildModelWithRootValidators(ModelWithRootValidators):
    pass


@pytest.mark.parametrize("model_class", [ModelWithRootValidators, ChildModelWithRootValidators])
def test_root_validators(model_class: Type[datamodels.DataModel]):
    model_class(int_value=0, float_value=1.1, str_value="")
    with pytest.raises(ValueError, match="float_value"):
        model_class(int_value=1, float_value=1.0, str_value="")


def test_root_validators_in_subclasses():
    class Model(ModelWithRootValidators):
        @datamodels.root_validator
        @classmethod
        def _root_validator(cls, instance):
            assert cls.class_counter == 2
            cls.class_counter += 10

        @datamodels.root_validator
        @classmethod
        def _another_root_validator(cls, instance):
            assert cls.class_counter == 12
            cls.class_counter += 10

        @datamodels.root_validator
        @classmethod
        def _final_root_validator(cls, instance):
            assert cls.class_counter == 22
            if str(instance.int_value) == instance.str_value:
                raise ValueError("'int_value' and 'str_value' must be different")

    with pytest.raises(ValueError, match="str_value"):
        Model(int_value=1, float_value=0.0, str_value="1")
    with pytest.raises(ValueError, match="float_value"):
        Model(int_value=1, float_value=1.0, str_value="1")
    with pytest.raises(ValueError, match="float_value"):
        Model(int_value=1, float_value=1.0, str_value="1")


# Test field options
def test_field_init():
    @datamodels.datamodel
    class Model:
        hidden_value: int = datamodels.field(init=False)
        value: int
        hidden_value_with_default: int = datamodels.field(default=10, init=False)

    model = Model(value=1)
    assert model.value == 1
    assert model.hidden_value_with_default == 10

    model.hidden_value = -1
    assert model.hidden_value == -1


def test_field_metadata():
    @datamodels.datamodel
    class Model:
        value: int = datamodels.field(metadata={"my_metadata": "META"})

    assert isinstance(Model.__datamodel_fields__.value.metadata, types.MappingProxyType)
    assert Model.__datamodel_fields__.value.metadata["my_metadata"] == "META"


# Nested models for the 'frozen="strict"' tests. They have to live at module level:
# this file uses PEP 563 annotations, and forward references are resolved against
# module globals only, so a class defined inside a test method is not visible.
@datamodels.datamodel(frozen="strict")
class StrictFrozenInner:
    value: int


@datamodels.datamodel(frozen=True)
class PlainFrozenInner:
    values: List[int]


MutableBoundT = TypeVar("MutableBoundT", bound=Tuple[List[int], ...])

# Module level, since this file uses PEP 563: a function-local alias would only ever be
# seen as an unresolvable forward reference and the tests below would pass for the wrong
# reason.
type ImmutableAlias = tuple[int, int]
type MutableAlias = tuple[list[int], ...]
type PairAlias[T] = tuple[T, T]
type BrokenAlias = _undefined_alias_target  # noqa: F821 [undefined-name]


# Test datamodel options
class TestDatamodelOptions:
    def test_frozen(self):
        import attr

        @datamodels.datamodel(frozen=True)
        class FrozenModel:
            value: Any = None

        assert FrozenModel.__datamodel_params__.frozen is True
        with pytest.raises(attr.exceptions.FrozenInstanceError):
            FrozenModel().value = 1

        class FrozenModel2(datamodels.DataModel, frozen=True):
            value: Any = None

        assert FrozenModel2.__datamodel_params__.frozen is True
        with pytest.raises(attr.exceptions.FrozenInstanceError):
            FrozenModel2().value = 1

    # Explanation of expected hash() behavior in Python:
    #   https://hynek.me/articles/hashes-and-equality/
    def test_safe_mutable_hash(self):
        string_value = "this is a really long string to avoid string interning 1234567890 +:?.!"

        # Safe mutable case: no hash
        @datamodels.datamodel
        class MutableModel:
            value: Any = None

        with pytest.raises(TypeError, match="unhashable type"):
            hash(MutableModel(value=string_value))

    def test_unsafe_mutable_hash(self):
        # Unsafe mutable case: mutable hash
        @datamodels.datamodel(unsafe_hash=True)
        class MutableModelWithHash:
            value: Any = None

        string_value = "this is a really long string to avoid string interning 1234567890 +:?.!"
        mutable_model = MutableModelWithHash(value=string_value)
        hash_value = hash(mutable_model)
        assert hash_value == hash(MutableModelWithHash(value=string_value))

        # This is the (expected) wrong behaviour with 'unsafe_hash=True',
        # because hash value should not change during lifetime of an object
        mutable_model.value = 42
        assert hash_value != hash(mutable_model)

    def test_safe_frozen_hash(self):
        # Safe frozen case: proper hash
        @datamodels.datamodel(frozen=True)
        class FrozenModel:
            value: Any = None

        string_value = "this is a really long string to avoid string interning 1234567890 +:?.!"

        assert hash(FrozenModel(value=string_value)) == hash(FrozenModel(value=string_value))

    def test_strict_frozen_with_hashable_fields(self):
        @datamodels.datamodel(frozen="strict")
        class StrictModel:
            value: int
            name: str

        assert StrictModel.__datamodel_params__.frozen is True
        assert StrictModel.__datamodel_params__.strict_frozen is True
        assert hash(StrictModel(value=1, name="a")) == hash(StrictModel(value=1, name="a"))

    def test_strict_frozen_rejects_unhashable_fields(self):
        with pytest.raises(exceptions.EveTypeError, match="strictly immutable"):

            @datamodels.datamodel(frozen="strict")
            class StrictModelWithList:
                values: List[int]

    def test_strict_frozen_accepts_nested_strict_frozen_model(self):
        @datamodels.datamodel(frozen="strict")
        class Outer:
            inner: StrictFrozenInner

        assert hash(Outer(inner=StrictFrozenInner(value=1))) == hash(
            Outer(inner=StrictFrozenInner(value=1))
        )

    def test_strict_frozen_rejects_non_strict_datamodel_field(self):
        with pytest.raises(exceptions.EveTypeError, match="strictly immutable"):

            @datamodels.datamodel(frozen="strict")
            class Outer:
                inner: PlainFrozenInner

    def test_strict_frozen_rejects_union_wrapped_unhashable_fields(self):
        # A union member must satisfy the same rules as a bare annotation, otherwise
        # 'Optional[...]' would be a trivial way around the check.
        with pytest.raises(exceptions.EveTypeError, match="strictly immutable"):

            @datamodels.datamodel(frozen="strict")
            class OptionalNonStrictModel:
                inner: Optional[PlainFrozenInner] = None

        with pytest.raises(exceptions.EveTypeError, match="strictly immutable"):

            @datamodels.datamodel(frozen="strict")
            class OptionalListModel:
                values: Optional[List[int]] = None

    def test_strict_frozen_rejects_container_wrapped_unhashable_fields(self):
        # A 'tuple' is hashable only if its items are, so the type arguments of a
        # generic container must satisfy the same rules as a bare annotation.
        with pytest.raises(exceptions.EveTypeError, match="strictly immutable"):

            @datamodels.datamodel(frozen="strict")
            class TupleOfListsModel:
                values: Tuple[List[int], ...]

        with pytest.raises(exceptions.EveTypeError, match="strictly immutable"):

            @datamodels.datamodel(frozen="strict")
            class TupleOfNonStrictModels:
                inners: Tuple[PlainFrozenInner, ...]

    def test_strict_frozen_rejects_unparametrized_container_fields(self):
        # A bare 'tuple' hashes its items, which nothing proves immutable: it must be
        # rejected for exactly the same reason as the explicit 'Tuple[Any, ...]' below.
        with pytest.raises(exceptions.EveTypeError, match="strictly immutable"):

            @datamodels.datamodel(frozen="strict")
            class BareTupleModel:
                values: tuple

        with pytest.raises(exceptions.EveTypeError, match="strictly immutable"):

            @datamodels.datamodel(frozen="strict")
            class BareTypingTupleModel:
                values: Tuple

        with pytest.raises(exceptions.EveTypeError, match="strictly immutable"):

            @datamodels.datamodel(frozen="strict")
            class AnyItemTupleModel:
                values: Tuple[Any, ...]

    def test_strict_frozen_rejects_type_var_with_mutable_bound(self):
        # The bound has to be checked as an annotation, not flattened to its origin,
        # otherwise 'tuple[list[int], ...]' would come back as a plain (hashable) 'tuple'.
        with pytest.raises(exceptions.EveTypeError, match="strictly immutable"):

            @datamodels.datamodel(frozen="strict")
            class TypeVarModel:
                value: MutableBoundT

    def test_strict_frozen_resolves_pep695_type_aliases(self):
        # A PEP 695 alias stands for the annotation it resolves to, so it has to be
        # checked through that: otherwise an alias for an immutable type would be
        # rejected just for being an alias, and one hiding a mutable type would only be
        # rejected by accident.
        @datamodels.datamodel(frozen="strict")
        class ImmutableAliasModel:
            value: ImmutableAlias

        @datamodels.datamodel(frozen="strict")
        class ParametrizedAliasModel:
            value: PairAlias[int]

        assert hash(ImmutableAliasModel(value=(1, 2))) is not None
        assert hash(ParametrizedAliasModel(value=(1, 2))) is not None

        with pytest.raises(exceptions.EveTypeError, match="strictly immutable"):

            @datamodels.datamodel(frozen="strict")
            class MutableAliasModel:
                value: MutableAlias

    def test_strict_frozen_rejects_unevaluable_pep695_type_alias(self):
        # Alias values are evaluated lazily, so a broken one only fails here. It proves
        # nothing about immutability and must be rejected rather than escaping as the
        # raw 'NameError' / 'TypeError' from the alias evaluation.
        with pytest.raises(exceptions.EveTypeError, match="strictly immutable"):

            @datamodels.datamodel(frozen="strict")
            class BrokenAliasModel:
                value: BrokenAlias

    def test_strict_frozen_rejects_unresolved_forward_reference(self):
        # A self-reference cannot be resolved while the class is being created, so it
        # cannot be proven immutable: the check must reject it instead of raising the
        # bare 'NameError' coming from the annotation resolution.
        with pytest.raises(exceptions.EveTypeError, match="strictly immutable"):

            @datamodels.datamodel(frozen="strict")
            class RecursiveModel:
                child: Optional[RecursiveModel] = None

    def test_strict_frozen_accepts_optional_and_literal_fields(self):
        @datamodels.datamodel(frozen="strict")
        class StrictModel:
            value: Optional[int] = None
            mode: Literal["a", "b"] = "a"
            inner: Optional[StrictFrozenInner] = None

        assert hash(StrictModel()) == hash(StrictModel())

    def test_strict_frozen_accepts_container_of_immutable_fields(self):
        @datamodels.datamodel(frozen="strict")
        class StrictModel:
            values: Tuple[int, ...]
            inners: Tuple[StrictFrozenInner, ...] = ()

        model = StrictModel(values=(1, 2), inners=(StrictFrozenInner(value=1),))
        assert hash(model) == hash(StrictModel(values=(1, 2), inners=(StrictFrozenInner(value=1),)))

    def test_strict_frozen_accepts_classes_and_frozendicts(self):
        @datamodels.datamodel(frozen="strict")
        class StrictModel:
            kind: Type[int]
            mapping: frozendict.frozendict[str, StrictFrozenInner]

        model = StrictModel(int, frozendict.frozendict(a=StrictFrozenInner(value=1)))
        assert hash(model) == hash(
            StrictModel(int, frozendict.frozendict(a=StrictFrozenInner(value=1)))
        )

        with pytest.raises(exceptions.EveTypeError, match="strictly immutable"):

            @datamodels.datamodel(frozen="strict")
            class StrictModelWithMutableMapping:
                mapping: frozendict.frozendict[str, List[int]]

        with pytest.raises(exceptions.EveTypeError, match="strictly immutable"):

            @datamodels.datamodel(frozen="strict")
            class StrictModelWithUnparametrizedMapping:
                mapping: frozendict.frozendict

    def test_strict_frozen_is_inherited(self):
        class Base(datamodels.DataModel, frozen="strict"):
            value: int

        class Derived(Base):
            other: Tuple[int, ...]

        assert Derived.__datamodel_params__.strict_frozen is True
        with pytest.raises(exceptions.EveTypeError, match="strictly immutable"):

            class DerivedWithList(Base):
                other: List[int]

    @pytest.mark.parametrize("frozen", [True, False])
    @pytest.mark.parametrize("strict_first", [True, False])
    def test_strict_frozen_is_inherited_from_any_base(self, frozen, strict_first):
        class Strict(datamodels.DataModel, frozen="strict"):
            value: int = 0

        class Other(datamodels.DataModel, frozen=frozen):
            other: int = 0

        class OtherWithList(datamodels.DataModel, frozen=frozen):
            items: List[int] = datamodels.field(default_factory=list)

        def ordered(*bases):
            return bases if strict_first else bases[::-1]

        class Derived(*ordered(Strict, Other)):
            pass

        assert Derived.__datamodel_params__.strict_frozen is True
        model = Derived(value=1, other=2)
        assert copy.deepcopy(model) is model
        with pytest.raises(AttributeError):  # `FrozenInstanceError` of `attrs`
            model.other = 3

        with pytest.raises(exceptions.EveTypeError, match="strictly immutable"):

            class DerivedWithList(*ordered(Strict, OtherWithList)):
                pass

    @pytest.mark.parametrize("frozen", [True, False])
    def test_strict_frozen_cannot_be_downgraded(self, frozen):
        class Base(datamodels.DataModel, frozen="strict"):
            value: int

        with pytest.raises(TypeError, match="frozen"):

            class Derived(Base, frozen=frozen):
                other: List[int]

        @datamodels.datamodel(frozen="strict")
        class DecoratedBase:
            value: int

        with pytest.raises(exceptions.EveTypeError, match="has to be 'frozen=\"strict\"' too"):

            @datamodels.datamodel(frozen=frozen)
            class DecoratedDerived(DecoratedBase):
                other: int

    def test_strict_frozen_instances_are_not_copied(self):
        @datamodels.datamodel(frozen="strict", slots=True)
        class SlottedStrictModel:
            value: int
            inner: Optional[StrictFrozenInner] = None

        class StrictModel(datamodels.DataModel, frozen="strict"):
            value: int
            inner: Optional[StrictFrozenInner] = None

        class DerivedStrictModel(StrictModel):
            other: int = 0

        for instance in (
            SlottedStrictModel(1, StrictFrozenInner(value=2)),
            StrictModel(1, StrictFrozenInner(value=2)),
            DerivedStrictModel(1, StrictFrozenInner(value=2), 3),
        ):
            assert copy.copy(instance) is instance
            assert copy.deepcopy(instance) is instance
            assert copy.deepcopy([instance, instance])[0] is instance

    def test_strict_frozen_keeps_custom_copy_methods(self):
        class StrictModel(datamodels.DataModel, frozen="strict"):
            value: int

            def __copy__(self):
                return type(self)(self.value)

            def __deepcopy__(self, memo=None):
                return type(self)(self.value)

        class DerivedStrictModel(StrictModel):
            pass

        for instance in (StrictModel(1), DerivedStrictModel(1)):
            assert copy.copy(instance) is not instance
            assert copy.deepcopy(instance) is not instance

    def test_strict_frozen_accepts_modules(self):
        @datamodels.datamodel(frozen="strict")
        class StrictModel:
            module: types.ModuleType

        assert copy.deepcopy(StrictModel(enum)).module is enum

    def test_frozendict_default_is_not_mutable(self, recwarn):
        @datamodels.datamodel(frozen="strict")
        class StrictModel:
            mapping: frozendict.frozendict[str, int] = frozendict.frozendict()  # noqa: RUF009

        assert not [w for w in recwarn if "Mutable types" in str(w.message)]

    def test_non_strict_frozen_instances_are_copied(self):
        instance = PlainFrozenInner(values=[1])
        assert copy.copy(instance) is not instance
        assert copy.deepcopy(instance) is not instance
        assert copy.deepcopy(instance).values is not instance.values


# Test module functions
def test_info_functions():
    @datamodels.datamodel
    class Model:
        int_value: int
        float_value: float
        str_value: str
        class_counter: ClassVar[int] = 0

    fields_info = datamodels.fields(Model)
    fields_info_keys = set(fields_info.keys())

    assert isinstance(fields_info, utils.FrozenNamespace)
    assert fields_info_keys == {"int_value", "float_value", "str_value"}
    assert datamodels.get_fields(Model) == fields_info

    model = Model(int_value=1, float_value=2.0, str_value="string")

    assert fields_info == datamodels.fields(model)
    assert datamodels.asdict(model) == {"int_value": 1, "float_value": 2.0, "str_value": "string"}
    assert datamodels.astuple(model) == (1, 2.0, "string")


# Test generic models
CONCRETE_TYPE_SAMPLES: Final = [int, List[float], Tuple[int, ...], Optional[int], Union[int, float]]


@pytest.mark.parametrize("concrete_type", CONCRETE_TYPE_SAMPLES)
def test_generic_model_instantiation_name(concrete_type: Type):
    Model: Type[datamodels.DataModel] = datamodels.concretize(GenericModel, concrete_type)  # type: ignore[misc]
    assert Model.__name__.startswith(GenericModel.__name__)
    assert Model.__name__ != GenericModel.__name__

    Model = datamodels.concretize(GenericModel, concrete_type, class_name="MyNewConcreteClass")  # type: ignore[misc]
    assert Model.__name__ == "MyNewConcreteClass"


@pytest.mark.parametrize("concrete_type", CONCRETE_TYPE_SAMPLES)
def test_generic_model_alias(concrete_type: Type):
    Model: Type[datamodels.DataModel] = datamodels.concretize(GenericModel, concrete_type)  # type: ignore[misc]

    class SubModel(GenericModel[concrete_type]):  # type: ignore  # using run-time type on purpose
        ...

    assert SubModel.__base__ is Model


@pytest.mark.parametrize("concrete_type", CONCRETE_TYPE_SAMPLES)
def test_generic_model_instantiation_cache(concrete_type):
    Model1 = datamodels.concretize(GenericModel, concrete_type)
    Model2 = datamodels.concretize(GenericModel, concrete_type)
    Model3 = datamodels.concretize(GenericModel, concrete_type)

    assert (
        Model1 is Model2
        and Model2 is Model3
        and Model3 is datamodels.concretize(GenericModel, concrete_type)
    )


class TestGenericModelValidation:
    def test_basic_generic_field(self):
        class GenericModel(datamodels.GenericDataModel, Generic[T]):
            value: T

        GenericModel(value=1)
        GenericModel(value="value")
        GenericModel(value=(1.0, "value"))
        GenericModel(value=None)

    def test_partial_generic_field(self):
        class PartialGenericModel(datamodels.GenericDataModel, Generic[T]):
            value: List[T]

        PartialGenericModel(value=[])
        PartialGenericModel(value=[1])
        PartialGenericModel(value=["value"])
        PartialGenericModel(value=[1.0, "value"])
        PartialGenericModel(value=[(1.0, "value")])
        PartialGenericModel(value=[None])
        with pytest.raises(TypeError, match="'PartialGenericModel.value'"):
            PartialGenericModel(value=1)
        with pytest.raises(TypeError, match="'PartialGenericModel.value'"):
            PartialGenericModel(value=(1, 2))

        PartialGenericModel__int = PartialGenericModel[int]
        PartialGenericModel__int(value=[])
        PartialGenericModel__int(value=[1])
        with pytest.raises(TypeError, match="'PartialGenericModel__int.value'"):
            PartialGenericModel__int(value=1)
        with pytest.raises(TypeError, match="'PartialGenericModel__int.value'"):
            PartialGenericModel__int(value=(1, 2))
        with pytest.raises(TypeError, match="'PartialGenericModel__int.value'"):
            PartialGenericModel__int(value=[1.0])
        with pytest.raises(TypeError, match="'PartialGenericModel__int.value'"):
            PartialGenericModel__int(value=["1"])

    def test_partial_concretization(self):
        class BaseGenericModel(datamodels.GenericDataModel, Generic[T, U]):
            value: List[Tuple[T, U]]

        assert len(BaseGenericModel.__parameters__) == 2

        BaseGenericModel(value=[])
        BaseGenericModel(value=[("value", 3)])
        BaseGenericModel(value=[(1, "value")])
        BaseGenericModel(value=[(-1.0, "value")])
        with pytest.raises(TypeError, match="'BaseGenericModel.value'"):
            BaseGenericModel(value=1)
        with pytest.raises(TypeError, match="'BaseGenericModel.value'"):
            BaseGenericModel(value=(1, 2))
        with pytest.raises(TypeError, match="'BaseGenericModel.value'"):
            BaseGenericModel(value=[()])
        with pytest.raises(TypeError, match="'BaseGenericModel.value'"):
            BaseGenericModel(value=[(1,)])

        PartiallyConcretizedGenericModel = BaseGenericModel[int, U]

        assert len(PartiallyConcretizedGenericModel.__parameters__) == 1

        PartiallyConcretizedGenericModel(value=[])
        PartiallyConcretizedGenericModel(value=[(1, 2)])
        PartiallyConcretizedGenericModel(value=[(1, "value")])
        PartiallyConcretizedGenericModel(value=[(1, (11, 12))])
        with pytest.raises(TypeError, match=".value'"):
            PartiallyConcretizedGenericModel(value=1)
        with pytest.raises(TypeError, match=".value'"):
            PartiallyConcretizedGenericModel(value=(1, 2))
        with pytest.raises(TypeError, match=".value'"):
            PartiallyConcretizedGenericModel(value=[1.0])
        with pytest.raises(TypeError, match=".value'"):
            PartiallyConcretizedGenericModel(value=["1"])

        FullyConcretizedGenericModel = PartiallyConcretizedGenericModel[str]

        assert len(FullyConcretizedGenericModel.__parameters__) == 0

        FullyConcretizedGenericModel(value=[])
        FullyConcretizedGenericModel(value=[(1, "value")])
        with pytest.raises(TypeError, match=".value'"):
            FullyConcretizedGenericModel(value=1)
        with pytest.raises(TypeError, match=".value'"):
            FullyConcretizedGenericModel(value=(1, 2))
        with pytest.raises(TypeError, match=".value'"):
            FullyConcretizedGenericModel(value=[1.0])
        with pytest.raises(TypeError, match=".value'"):
            FullyConcretizedGenericModel(value=["1"])
        with pytest.raises(TypeError, match=".value'"):
            FullyConcretizedGenericModel(value=1)
        with pytest.raises(TypeError, match=".value'"):
            FullyConcretizedGenericModel(value=[(1, 2)])
        with pytest.raises(TypeError, match=".value'"):
            FullyConcretizedGenericModel(value=[(1, (11, 12))])

    def test_partial_concretization_with_typevar(self):
        class PartialGenericModel(datamodels.GenericDataModel, Generic[T]):
            a: T
            values: List[T]

        B = TypeVar("B", bound=numbers.Number)
        PartiallyConcretizedGenericModel = PartialGenericModel[B]

        PartiallyConcretizedGenericModel(a=1, values=[2, 3])
        PartiallyConcretizedGenericModel(a=-1.32, values=[2.2, 3j])

        with pytest.raises(TypeError, match=".a'"):
            PartiallyConcretizedGenericModel(a="1", values=[2, 3])
        with pytest.raises(TypeError, match=".values'"):
            PartiallyConcretizedGenericModel(a=1, values=[1, "2"])
        with pytest.raises(TypeError, match=".values'"):
            PartiallyConcretizedGenericModel(a=1, values=(1, 2))

    # Reuse sample_type_data from test_field_type_hint
    @pytest.mark.parametrize(["type_hint", "valid_values", "wrong_values"], SAMPLE_TYPE_DATA)
    def test_concrete_field_type(
        self, type_hint: str, valid_values: Sequence[Any], wrong_values: Sequence[Any]
    ):
        concrete_type: Type = eval(type_hint)
        Model: Type[datamodels.DataModel] = GenericModel[concrete_type]  # type: ignore[valid-type,misc]  # concrete_type

        for value in valid_values:
            Model(value=value)

        for value in wrong_values:
            with pytest.raises((TypeError, ValueError), match=".value'"):
                Model(value=value)


# ---- Validators ----
def test_non_empty():
    @datamodels.datamodel
    class Model:
        str_value: str = datamodels.field(validator=datamodels.validators.non_empty())
        list_value: List[int] = datamodels.field(validator=datamodels.validators.non_empty())

    Model("AAAA", [1])

    with pytest.raises(ValueError, match="Empty"):
        Model("", [])

    with pytest.raises(ValueError, match="Empty"):
        Model("", [1])

    with pytest.raises(ValueError, match="Empty"):
        Model("AAAA", [])


def test_datamodel_abc_virtual_subclasses():
    class Model(datamodels.DataModel):
        value: int

    class Plain:
        value: int

    # Datamodel classes and instances match the ABC via the subclass hook,
    # without inheriting from it.
    assert issubclass(Model, datamodels.DataModelABC)
    assert isinstance(Model(value=1), datamodels.DataModelABC)
    assert not issubclass(Plain, datamodels.DataModelABC)
    assert not isinstance(Plain(), datamodels.DataModelABC)


# -- PEP 695 type aliases --
type SampleAliasInt = int
type SampleAliasNested = typing.List[SampleAliasInt]
type SampleAliasPair[T] = typing.Tuple[T, T]


def test_type_alias_field():
    class Model(datamodels.DataModel):
        value: SampleAliasInt

    assert Model(value=1).value == 1
    with pytest.raises(TypeError, match="Model.value"):
        Model(value="1")


def test_nested_type_alias_field():
    class Model(datamodels.DataModel):
        direct: SampleAliasNested
        inline: typing.List[SampleAliasInt]
        parametrized: SampleAliasPair[int]

    model = Model(direct=[1], inline=[2], parametrized=(3, 4))
    assert model.direct == [1]

    with pytest.raises(TypeError, match="Model.inline"):
        Model(direct=[1], inline=["2"], parametrized=(3, 4))


def test_coerced_type_alias_field():
    class Model(datamodels.DataModel):
        value: datamodels.Coerced[SampleAliasInt]

    assert Model(value="42").value == 42


type SampleAliasNestedTuple[T] = typing.Tuple[T | SampleAliasNestedTuple[T], ...]


class SampleAliasSymbol(datamodels.DataModel):
    name: str


def test_type_alias_recursing_through_a_container_field():
    # An arbitrarily nested tuple of datamodels (e.g. the targets of a tuple
    # comprehension) can only be annotated with an alias which refers to itself.
    class Model(datamodels.DataModel):
        targets: SampleAliasNestedTuple[SampleAliasSymbol]

    model = Model(targets=(SampleAliasSymbol(name="a"), (SampleAliasSymbol(name="b"),), ()))
    assert model.targets[1][0].name == "b"

    with pytest.raises(TypeError, match="Model.targets"):
        Model(targets=(SampleAliasSymbol(name="a"), ("b",)))
    with pytest.raises(TypeError, match="Model.targets"):
        Model(targets=SampleAliasSymbol(name="a"))


def test_type_alias_field_with_undefined_value_is_deferred():
    # The alias value is evaluated lazily, so the class body must not fail even
    # though 'DefinedLater' does not exist yet. Validation happens on the first
    # instantiation, like for forward references.
    #
    # This is 'exec'-ed instead of written inline because this test module uses
    # 'from __future__ import annotations', which would turn the annotation into
    # the string 'LazyAlias' and exercise the plain forward-reference path
    # instead of the type-alias one. 'dont_inherit=True' is required for the
    # same reason: 'exec()' inherits the '__future__' flags of the calling module.
    source = """
from gt4py.eve import datamodels

type LazyAlias = DefinedLater

class Model(datamodels.DataModel):
    value: LazyAlias

class DefinedLater:
    pass
"""
    namespace: Dict[str, Any] = {}
    exec(compile(source, "<test_type_alias_deferral>", "exec", dont_inherit=True), namespace)
    Model, DefinedLater = namespace["Model"], namespace["DefinedLater"]

    assert isinstance(Model(value=DefinedLater()).value, DefinedLater)
    # Note: the deferred validator reports the bare field name instead of the
    # qualified 'Model.value', as it does for regular forward references.
    with pytest.raises(TypeError, match="'value' must be"):
        Model(value=1)


def test_coerced_type_alias_field_with_undefined_value_is_deferred():
    # Same as above for coerced fields: the converter is created on the first
    # coercion instead of at class creation. See the note there on 'exec()'.
    source = """
from gt4py.eve import datamodels

type LazyAlias = DefinedLater

class Model(datamodels.DataModel):
    value: datamodels.Coerced[LazyAlias]

class DefinedLater:
    def __init__(self, value):
        self.value = value
"""
    namespace: Dict[str, Any] = {}
    exec(
        compile(source, "<test_coerced_type_alias_deferral>", "exec", dont_inherit=True), namespace
    )
    Model, DefinedLater = namespace["Model"], namespace["DefinedLater"]

    assert isinstance(Model(value=42).value, DefinedLater)
    assert Model(value=42).value.value == 42


@pytest.mark.parametrize("coerced", [False, True])
def test_type_alias_field_with_failing_value_fails_at_class_creation(coerced):
    # Deferral is only right for a name which is not defined _yet_. A value which
    # raises for any other reason will never resolve, so it has to fail right away
    # and name the actual cause, rather than be deferred to the first instantiation.
    annotation = "datamodels.Coerced[BrokenAlias]" if coerced else "BrokenAlias"
    source = f"""
import types
from gt4py.eve import datamodels

_empty_module = types.ModuleType("_empty_module")

type BrokenAlias = _empty_module.missing_attribute

class Model(datamodels.DataModel):
    value: {annotation}
"""
    with pytest.raises(Exception, match="'BrokenAlias' cannot be resolved") as exc_info:
        exec(compile(source, "<test_broken_type_alias>", "exec", dont_inherit=True), {})

    assert "missing_attribute" in str(exc_info.value)
