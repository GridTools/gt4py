---
jupytext:
  formats: ipynb,md:myst
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.16.1
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

# Grids and fields

Before running any operator, the grid has to be described and the fields have to
be allocated. This is done in regular Python code with the objects presented in
this page: dimensions, domains, fields and, for unstructured meshes,
connectivities.

```{code-cell} ipython3
import numpy as np

import gt4py.next as gtx
```

## Dimensions

A dimension is an axis of a grid, declared with a `class` statement with an
empty body. Cartesian axes subclass `gtx.CartesianDimension`, which supports
index arithmetic such as `I + 1`; the optional `kind` argument tells horizontal
(the default) and vertical axes apart. Half-integer shifts need a staggered
pair (see [Staggered dimensions](../dsl/premap.md#staggered-dimensions)). Local
dimensions, which number the neighbors of a mesh location, subclass
`gtx.Dimension` directly (see [Unstructured meshes](#unstructured-meshes)).

A dimension is identified by its qualified name (module and class name), its
kind, whether it is a Cartesian axis and, in a staggered pair, the name of the
other member; a class named `I` in another module is a *different* dimension.
Declaring a dimension again, for example when re-running a notebook cell,
creates an equal but distinct class, so compare dimensions with `==`, not `is`.

```{code-cell} ipython3
class I(gtx.CartesianDimension): ...
class J(gtx.CartesianDimension): ...
class K(gtx.CartesianDimension, kind=gtx.DimensionKind.VERTICAL): ...
```

```{tip}
Create the dimensions of a model once, in a module, and import them wherever
they are needed.
```

There are three kinds of dimensions:

| Kind                   | Meaning                                                                            |
| ---------------------- | ---------------------------------------------------------------------------------- |
| `HORIZONTAL` (default) | Horizontal axes of a Cartesian grid, or locations of an unstructured mesh          |
| `VERTICAL`             | The vertical axis. [Scan operators](../dsl/scan-operators.md) run along it         |
| `LOCAL`                | The neighbors of a mesh location (see [Unstructured meshes](#unstructured-meshes)) |

The same kinds work for any grid. In a Cartesian grid every horizontal axis
is a dimension (typically `I`, `J`). In an unstructured mesh, every type of
location is a dimension (e.g. `Cell`, `Edge`, `Vertex`).

## Domains

A domain is a set of grid points: a range of indices for each of its dimensions.
`gtx.domain` builds one from a dictionary, where a range is given either as its
size or as a `(start, stop)` pair:

```{code-cell} ipython3
domain = gtx.domain({I: 4, J: (2, 5), K: 10})

print(domain)
print(domain.shape)
```

Ranges do not need to start at zero. This is useful, for instance, to give
negative indices to the halo points of a grid, or to work on a part of a larger
grid while keeping its numbering.

## Allocating fields

The following functions create a field over a domain:

| Function                              | Result                                |
| ------------------------------------- | ------------------------------------- |
| `gtx.zeros(domain, dtype)`            | Field filled with zeros               |
| `gtx.ones(domain, dtype)`             | Field filled with ones                |
| `gtx.full(domain, fill_value, dtype)` | Field filled with `fill_value`        |
| `gtx.empty(domain, dtype)`            | Field with uninitialized values       |
| `gtx.as_field(domain, data, dtype)`   | Field with a copy of the array `data` |

The domain can be passed as a `Domain` or directly as the dictionary accepted by
`gtx.domain`. The default data type is `float64`, except in `full` and
`as_field`, which take it from the given values.

```{code-cell} ipython3
plane = gtx.domain({I: 4, J: (2, 5)})

temperature = gtx.full(plane, 280.0)
mask = gtx.zeros(plane, dtype=bool)
level_index = gtx.as_field({K: 10}, np.arange(10, dtype=np.int32))

print(temperature.domain, temperature.asnumpy().dtype)
print(level_index.domain, level_index.asnumpy().dtype)
```

`gtx.as_field` always **copies** the data: the field does not share memory with
the original array. It also accepts a list of dimensions instead of a domain. In
that case the ranges start at zero and have the sizes of the array, unless the
`origin` argument says which array index corresponds to the grid index zero:

```{code-cell} ipython3
data = np.arange(18.0).reshape(6, 3)

print(gtx.as_field([I, J], data).domain)
print(gtx.as_field([I, J], data, origin={I: 1}).domain)
```

### Allocating for a backend

By default, fields are allocated in main memory as NumPy arrays. The `allocator`
argument selects a different way of allocating the buffer. Passing a backend
allocates the field the way that backend needs it: with its memory layout, its
alignment, and on its device (CPU or GPU):

```{code-cell} ipython3
temperature_cpu = gtx.zeros(plane, allocator=gtx.gtfn_cpu)
```

The memory layout defines the order of the dimensions in memory, e.g. which
dimension has consecutive elements (unit stride). Compiled backends generate
code specialized for the layout of their own allocator, so they **require** the
field and connectivity arguments to have it. A call with an argument in a
non-compliant layout fails, for instance with the DaCe backends:

```text
RuntimeError: Array stride mismatch in dimension 0 of 'phi': expected 1, got 48. ...
```

```{important}
Allocate the fields and the connectivities with the backend which is going to
run the operators (`allocator=backend`, also in `gtx.as_connectivity`).
`gtx.as_field` always copies the data, so it can be used to convert an existing
array to the layout of a backend.
```

### Allocating for embedded execution

In [embedded execution](running.md#embedded-execution) the operations are
evaluated by the array library holding the data of the fields. The library is
selected by passing its array namespace as `allocator`. For NumPy:

```{code-cell} ipython3
temperature_numpy = gtx.zeros(plane, allocator=np)
```

Other libraries are used in the same way, for example CuPy to run on a GPU, or
JAX. Both are optional dependencies, installed with extras of the package such
as `pip install "gt4py[cuda12]"` or `pip install "gt4py[jax]"`:

```python
import cupy as cp
import jax.numpy as jnp

temperature_cupy = gtx.zeros(plane, allocator=cp)  # a CuPy array, on the GPU
temperature_jax = gtx.zeros(plane, allocator=jnp)  # a JAX array on the default device
```

Alternatively, the `device` argument selects where the data lives, and the
field is allocated with the default library for that kind of device (CuPy for
GPUs):

```python
gpu = gtx.Device(gtx.DeviceType.CUDA, 0)  # the first CUDA device

temperature_gpu = gtx.zeros(plane, device=gpu)
```

All the fields used in a call, including `out`, must be held by the same array
library.

```{note}
An array namespace passed as `allocator` uses the memory layout of its library,
usually with the last dimension contiguous, which in general differs from the
layout of the compiled backends. Such fields are meant for embedded execution:
passing them to a compiled backend can fail, as explained in
[Allocating for a backend](#allocating-for-a-backend).
```

## Reading the data

A field gives access to its domain and to its data. `asnumpy()` always returns
a NumPy array, copying the data from the device if needed:

```{code-cell} ipython3
field = gtx.as_field(plane, np.arange(12.0).reshape(4, 3))

print(field.domain)
print(field.asnumpy())
```

Indexing a field gives another field, a view of a part of the original one.
Plain integers and slices are **relative** indices: they count positions from
the start of the field, as in NumPy. **Absolute** indices, written
`D(index)`, where `D` is a dimension, refer to the indices of the domain, and so
do absolute ranges, written `D[start:stop]`. The domain of `field` starts at 2
in the `J` direction, so these two expressions select the same column:

```{code-cell} ipython3
print(field[:, 0].domain, field[:, 0].asnumpy())
print(field[J(2)].domain, field[J(2)].asnumpy())
print(field[J[2:4]].domain)
```

## Unstructured meshes

In an unstructured mesh the neighbors of a location cannot be computed from its
index, so they are given in tables called **connectivities**. The mesh below has
six cells (numbered in red) and twelve edges (in blue):

```{figure} ../images/connectivity_numbered_grid.svg
---
width: 40%
align: center
---
A mesh with 6 cells and 12 edges
```

Every type of location is a dimension too. Mesh locations are not Cartesian
axes, so they subclass `gtx.Dimension`. Fields are allocated as usual:

```{code-cell} ipython3
class Cell(gtx.Dimension): ...
class Edge(gtx.Dimension): ...


cell_values = gtx.as_field([Cell], np.array([1.0, 1.0, 2.0, 3.0, 5.0, 8.0]))
edge_values = gtx.zeros({Edge: 12})
```

### Connectivities and offsets

```{important}
We are working on a new iteration of the connectivities and offsets explained
here, to make them simpler and more user-friendly. This part of the interface
may change soon.
```

The edge-to-cell table has one row per edge, with the indices of the cells at
both sides of it. All the rows have the same length, but the edges on the
boundary of the mesh have a cell at one side only. The entry of their row with
no cell to point to, a **missing neighbor**, is filled with `-1`:

```{code-cell} ipython3
edge_to_cell_table = np.array(
    [
        [0, -1],  # edge 0 (neighbors: cell 0)
        [2, -1],  # edge 1
        [2, -1],  # edge 2
        [3, -1],  # edge 3
        [4, -1],  # edge 4
        [5, -1],  # edge 5
        [0, 5],  # edge 6 (neighbors: cell 0, cell 5)
        [0, 1],  # edge 7
        [1, 2],  # edge 8
        [1, 3],  # edge 9
        [3, 4],  # edge 10
        [4, 5],  # edge 11
    ]
)
```

Three objects describe this relation in GT4Py:

```{code-cell} ipython3
# 1. A local dimension, which numbers the neighbors of each edge (0 and 1)
class E2CDim(gtx.Dimension, kind=gtx.DimensionKind.LOCAL): ...

# 2. An offset, used inside operators to go from the edges to their cells.
#    It is named by the tag of the local dimension.
E2C = gtx.FieldOffset(E2CDim.tag, source=Cell, target=(Edge, E2CDim))

# 3. A connectivity, which holds the actual table
e2c_connectivity = gtx.as_connectivity([Edge, E2CDim], codomain=Cell, data=edge_to_cell_table)

print(e2c_connectivity.domain)
```

- In the offset, `source` is the dimension of the field which is read (cells),
  and `target` lists the dimensions of the result: the edges, plus the local
  dimension numbering the neighbors. `E2C` therefore turns a field on cells into
  a field on edges with an extra local dimension.
- In `as_connectivity`, the first argument gives the dimensions of the table and
  `codomain` is the dimension its entries point to.
- The value marking the missing neighbors is the `skip_value` of the
  connectivity. `as_connectivity` uses `-1` when the table contains any `-1`,
  and a different value can be given with the `skip_value` argument.

The offset is only a symbol. This keeps the operators independent of the mesh:
the same code runs on a different mesh by providing a different table.

```{important}
Name the offset with the `tag` of its local dimension (`E2CDim.tag` above), and
use the same tag as key in the offset provider. The reductions over the
neighbors rely on it to find the connectivity.
```

### The offset provider

When an operator using offsets is called, the connectivities are passed in the
`offset_provider` argument, a dictionary from the names of the offsets (the tags
of their local dimensions) to the connectivities:

```{code-cell} ipython3
offset_provider = {E2CDim.tag: e2c_connectivity}
```

[Premap and neighbors](../dsl/premap.md#unstructured-meshes) shows how the
offsets are used in operators.
