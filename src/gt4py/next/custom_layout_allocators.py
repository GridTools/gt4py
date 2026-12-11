# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import abc
import dataclasses
import functools
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Final, Optional, TypeAlias, TypeVar, cast

from typing_extensions import Protocol, TypeIs

import gt4py._core.definitions as core_defs
import gt4py._core.ndarray_utils as core_ndarray_utils
import gt4py.next.common as common
import gt4py.storage.allocators as core_allocators


FieldLayoutMapper: TypeAlias = Callable[
    [Sequence[common.Dimension]], core_allocators.BufferLayoutMap
]


class FieldBufferAllocatorProtocol(Protocol[core_defs.DeviceTypeT]):
    """Protocol for buffer allocators used to allocate memory for fields with a given domain.

    Besides allocating, an allocator reports the memory layout of the buffers it
    allocates as a `FieldLayoutMapper`. Compiled toolchains can use it to
    specialize the generated code for the strides of the fields allocated by
    this allocator, see `unit_stride_dimension()`. The layout is reported as a
    mapper rather than through a method of the allocator, because toolchains
    store it in their (picklable and hashable) configuration, while allocators
    may hold unpicklable state (e.g. modules).
    """

    @property
    @abc.abstractmethod
    def __gt_device_type__(self) -> core_defs.DeviceTypeT: ...

    @property
    @abc.abstractmethod
    def __gt_layout_mapper__(self) -> FieldLayoutMapper: ...

    @abc.abstractmethod
    def __gt_allocate__(
        self,
        domain: common.Domain,
        dtype: core_defs.DType[core_defs.ScalarT],
        device_id: int = 0,
        aligned_index: Optional[Sequence[common.Index]] = None,  # absolute position
    ) -> core_allocators.TensorBuffer[core_defs.DeviceTypeT, core_defs.ScalarT]: ...


def is_field_allocator(obj: Any) -> TypeIs[FieldBufferAllocatorProtocol]:
    return (
        hasattr(obj, "__gt_device_type__")
        and hasattr(obj, "__gt_layout_mapper__")
        and hasattr(obj, "__gt_allocate__")
    )


def is_field_allocator_for(
    obj: Any, device: core_defs.DeviceTypeT
) -> TypeIs[FieldBufferAllocatorProtocol[core_defs.DeviceTypeT]]:
    return is_field_allocator(obj) and obj.__gt_device_type__ is device


def get_layout_mapper(obj: Any) -> Optional[FieldLayoutMapper]:
    """Return the layout mapper of an allocator or allocator factory (e.g. a backend).

    Returns `None` if `obj` is not a field allocator, e.g. for an array namespace
    used as allocator, whose layout is not known.
    """
    if is_field_allocator_factory(obj):
        obj = obj.__gt_allocator__
    return obj.__gt_layout_mapper__ if is_field_allocator(obj) else None


class FieldBufferAllocatorFactoryProtocol(Protocol[core_defs.DeviceTypeT]):
    """Protocol for device-specific buffer allocator factories for fields."""

    @property
    @abc.abstractmethod
    def __gt_allocator__(
        self,
    ) -> (
        FieldBufferAllocatorProtocol[core_defs.DeviceTypeT] | core_ndarray_utils.ArrayNamespace
    ): ...


def is_field_allocator_factory(obj: Any) -> TypeIs[FieldBufferAllocatorFactoryProtocol]:
    return hasattr(obj, "__gt_allocator__")


def is_field_allocator_factory_for(
    obj: Any, device: core_defs.DeviceTypeT
) -> TypeIs[FieldBufferAllocatorFactoryProtocol[core_defs.DeviceTypeT]]:
    return is_field_allocator_factory(obj) and is_field_allocator_for(obj.__gt_allocator__, device)


FieldBufferAllocationUtil = (
    FieldBufferAllocatorProtocol[core_defs.DeviceTypeT]
    | FieldBufferAllocatorFactoryProtocol[core_defs.DeviceTypeT]
)


def is_field_allocation_tool(obj: Any) -> TypeIs[FieldBufferAllocationUtil]:
    return is_field_allocator(obj) or is_field_allocator_factory(obj)


def is_field_allocation_tool_for(
    obj: Any, device: core_defs.DeviceTypeT
) -> TypeIs[FieldBufferAllocationUtil]:
    return is_field_allocator_for(obj, device) or is_field_allocator_factory_for(obj, device)


def _absolute_to_relative_index(
    indices: Sequence[common.Index], domain: common.Domain
) -> Sequence[int]:
    """Convert absolute indices to relative indices based on the domain's dimensions.

    Indices for which the dimension isn't represented in the domain are ignored,
    and the resulting relative index sequence is ordered according to the domain's dimensions.
    """

    dim_to_index = {named_idx.dim: int(named_idx.value) for named_idx in indices}
    result = []
    for dim_range in domain:
        dim = dim_range.dim
        abs_idx = dim_to_index.get(dim, dim_range.value.start)
        if abs_idx < dim_range.value.start or abs_idx >= dim_range.value.stop:
            raise ValueError(
                f"Absolute index for dimension '{dim}' is {abs_idx}, "
                f"which is outside the domain range [{dim_range.value.start}, {dim_range.value.stop})."
            )
        result.append(abs_idx - dim_range.value.start)
    return result


@dataclasses.dataclass(frozen=True)
class BaseFieldBufferAllocator(FieldBufferAllocatorProtocol[core_defs.DeviceTypeT]):
    """Parametrizable field buffer allocator base class."""

    device_type: core_defs.DeviceTypeT
    array_utils: core_allocators.ArrayUtils
    layout_mapper: FieldLayoutMapper
    byte_alignment: int

    @functools.cached_property
    def buffer_allocator(self) -> core_allocators.BufferAllocator:
        return core_allocators.NDArrayBufferAllocator(self.device_type, self.array_utils)

    @property
    def __gt_device_type__(self) -> core_defs.DeviceTypeT:
        return self.device_type

    @property
    def __gt_layout_mapper__(self) -> FieldLayoutMapper:
        return self.layout_mapper

    def __gt_allocate__(
        self,
        domain: common.Domain,
        dtype: core_defs.DType[core_defs.ScalarT],
        device_id: int = 0,
        aligned_index: Optional[Sequence[common.Index]] = None,  # absolute position
    ) -> core_allocators.TensorBuffer[core_defs.DeviceTypeT, core_defs.ScalarT]:
        shape = domain.shape
        layout_map = self.layout_mapper(domain.dims)

        relative_aligned_index = (
            _absolute_to_relative_index(aligned_index, domain) if aligned_index else None
        )

        return self.buffer_allocator.allocate(
            shape, dtype, device_id, layout_map, self.byte_alignment, relative_aligned_index
        )


if TYPE_CHECKING:
    __TensorFieldAllocatorAsFieldAllocatorInterfaceT: type[FieldBufferAllocatorProtocol] = (
        BaseFieldBufferAllocator
    )


def horizontal_first_layout_mapper(
    dims: Sequence[common.Dimension],
) -> core_allocators.BufferLayoutMap:
    """Map dimensions to a buffer layout where horizontal dims vary fastest (smallest strides).

    Dimensions are ordered by increasing stride as: horizontal, vertical, local. Within
    each kind, dimensions appearing earlier in `dims` get smaller strides, so the first
    horizontal dimension is the innermost (stride-1) one.
    """

    def pos_of_kind(kind: common.DimensionKind) -> list[int]:
        return [i for i, dim in enumerate(dims) if dim.kind == kind]

    horizontals = pos_of_kind(common.DimensionKind.HORIZONTAL)
    verticals = pos_of_kind(common.DimensionKind.VERTICAL)
    locals_ = pos_of_kind(common.DimensionKind.LOCAL)

    layout_map = [0] * len(dims)
    for i, pos in enumerate(horizontals + verticals + locals_):
        layout_map[pos] = len(dims) - 1 - i

    valid_layout_map = tuple(layout_map)
    assert core_allocators.is_valid_layout_map(valid_layout_map)

    return valid_layout_map


if TYPE_CHECKING:
    __horizontal_first_layout_mapper: FieldLayoutMapper = horizontal_first_layout_mapper


_AnyDimT = TypeVar("_AnyDimT", common.Dimension, common.DimensionDefinition)


def unit_stride_dimension(
    layout_mapper: Optional[FieldLayoutMapper], dims: Sequence[_AnyDimT], /
) -> Optional[_AnyDimT]:
    """Find the dimension with unit stride in the layout given by `layout_mapper`.

    Args:
        layout_mapper: The layout mapper of an allocator, see `get_layout_mapper()`,
            or `None` if the layout is unknown.
        dims: The dimensions of a field (classes or definitions), in the order given
            by its type. The layout mapper is always called with the classes.

    Returns:
        The innermost dimension of the layout of `dims`, or `None` if `dims` is
        empty or the layout is unknown.

    Raises:
        ValueError: If `layout_mapper` does not return a valid layout map for `dims`.
    """
    if layout_mapper is None or not dims:
        return None
    layout_map = layout_mapper(
        [
            common.synthesize_dimension(dim) if isinstance(dim, common.DimensionDefinition) else dim
            for dim in dims
        ]
    )
    if len(layout_map) != len(dims) or not core_allocators.is_valid_layout_map(layout_map):
        raise ValueError(
            f"Layout mapper '{layout_mapper}' returned an invalid layout map {tuple(layout_map)}"
            f" for dimensions {list(dims)}: expected a permutation of 0..{len(dims) - 1}."
        )
    innermost = len(dims) - 1
    # The layout map is a valid permutation, so exactly one dimension is innermost.
    return next(dim for dim, pos in zip(dims, layout_map) if pos == innermost)


#: Registry of default allocators for each device type.
device_allocators: dict[core_defs.DeviceType, FieldBufferAllocatorProtocol] = {}


class StandardCPUFieldBufferAllocator(BaseFieldBufferAllocator[core_defs.CPUDeviceTyping]):
    """A field buffer allocator for CPU devices that uses a horizontal-first layout mapper and 64-byte alignment."""

    def __init__(self) -> None:
        super().__init__(
            device_type=core_defs.DeviceType.CPU,
            array_utils=core_allocators.numpy_array_utils,
            layout_mapper=horizontal_first_layout_mapper,
            byte_alignment=64,
        )


device_allocators[core_defs.DeviceType.CPU] = StandardCPUFieldBufferAllocator()


assert is_field_allocator(device_allocators[core_defs.DeviceType.CPU])


@dataclasses.dataclass(frozen=True)
class InvalidFieldBufferAllocator(FieldBufferAllocatorProtocol[core_defs.DeviceTypeT]):
    """A field buffer allocator that always raises an exception."""

    device_type: core_defs.DeviceTypeT
    exception: Exception

    @property
    def __gt_device_type__(self) -> core_defs.DeviceTypeT:
        return self.device_type

    @property
    def __gt_layout_mapper__(self) -> FieldLayoutMapper:
        # Nothing is ever allocated, so any layout is correct: report the one of
        # the standard allocators, so that toolchains can still be built.
        return horizontal_first_layout_mapper

    def __gt_allocate__(
        self,
        domain: common.Domain,
        dtype: core_defs.DType[core_defs.ScalarT],
        device_id: int = 0,
        aligned_index: Optional[Sequence[common.Index]] = None,  # absolute position
    ) -> core_allocators.TensorBuffer[core_defs.DeviceTypeT, core_defs.ScalarT]:
        raise self.exception


if core_defs.CUPY_DEVICE_TYPE is not None:
    assert isinstance(core_allocators.cupy_array_utils, core_allocators.ArrayUtils)
    cupy_array_utils = core_allocators.cupy_array_utils

    if core_defs.CUPY_DEVICE_TYPE is core_defs.DeviceType.CUDA:

        class CUDAFieldBufferAllocator(BaseFieldBufferAllocator[core_defs.CUDADeviceTyping]):
            def __init__(self) -> None:
                super().__init__(
                    device_type=core_defs.DeviceType.CUDA,
                    array_utils=cupy_array_utils,
                    layout_mapper=horizontal_first_layout_mapper,
                    byte_alignment=128,
                )

        device_allocators[core_defs.DeviceType.CUDA] = CUDAFieldBufferAllocator()

    else:

        class ROCMFieldBufferAllocator(BaseFieldBufferAllocator[core_defs.ROCMDeviceTyping]):
            def __init__(self) -> None:
                super().__init__(
                    device_type=core_defs.DeviceType.ROCM,
                    array_utils=cupy_array_utils,
                    layout_mapper=horizontal_first_layout_mapper,
                    byte_alignment=128,
                )

        device_allocators[core_defs.DeviceType.ROCM] = ROCMFieldBufferAllocator()

else:

    class InvalidGPUFieldBufferAllocator(InvalidFieldBufferAllocator[core_defs.CUDADeviceTyping]):
        def __init__(self) -> None:
            super().__init__(
                device_type=core_defs.DeviceType.CUDA,
                exception=RuntimeError("Missing `cupy` dependency for GPU allocation"),
            )


StandardGPUFieldBufferAllocator: Final[type[FieldBufferAllocatorProtocol]] = cast(
    type[FieldBufferAllocatorProtocol],
    type(device_allocators[core_defs.CUPY_DEVICE_TYPE])
    if core_defs.CUPY_DEVICE_TYPE
    else InvalidGPUFieldBufferAllocator,
)
