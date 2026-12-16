---
tags: [frontend, iterator, embedded, jax, torch]
---

# Compile-Time Values

- **Status**: valid
- **Authors**: Hannes Vogt (@havogt)
- **Created**: 2026-12-11
- **Updated**: 2026-12-11

Some values in a field operator determine a type or a domain. We decided that such a value may be any expression whose value is known at compile time: expressions containing only literals, supported closed-over constants, or parameters in `static_params`. This allows grid-dependent operators without hardcoded values, e.g. `f(I + m)` for a periodic halo of size `m`. We accept one compilation per distinct value.

## Context

A value can be needed before run time for two reasons:

- **It determines a type.** `t[i]` on a tuple `(a, b)` of different types has the type of the `i`-th element. `I + 0.5` shifts to the staggered dimension (ADR 0026), `I + 1` does not.
- **It determines a domain.** Domain inference translates the accessed domain by the shift distance, and an offset index (`Ioff[i]`, `V2E[i]`) selects the shift distance or the connectivity column that is read.

JAX draws the same line under `jax.jit`. A traced value may decide _where_ to read, e.g. the start of `lax.dynamic_slice`, `jnp.roll` or `x[k]`, but not a _shape_, e.g. the size of `lax.dynamic_slice`, `jnp.zeros(n)` or a slice `x[k:]`, nor the structure of a pytree. A static argument lifts all of these restrictions, because `jax.jit` traces once per binding of the static arguments.

## Decision

A value that determines a type or a domain must be known at compile time. Literals, all supported closed-over constants and `static_params` qualify; they are interchangeable. `static_params` is the same escape hatch as JAX's static arguments.

This covers:

| use                                     | determines |
| --------------------------------------- | ---------- |
| Cartesian shift distance, `f(I + m)`    | domain     |
| offset index, `f(Ioff[m])`, `f(V2E[m])` | domain     |
| tuple index, `t[m]`                     | type       |
| half-integer shift distance, `f(I + h)` | type       |

Types and dimensions, e.g. the target of `astype`, the dimensions of `broadcast` or the `axis` of a scan, are static by construction. Every other scalar use, e.g. arithmetic, `astype(m, float64)` or a broadcast scalar mask in `where`, does not determine a type or a domain: it can be a run time value, and it can still be made static.

### Implementation

- **Value-independent types.** When the type does not depend on the value, the frontend accepts the expression and the value is resolved after static substitution and constant folding. This is implemented for Cartesian shift distances; offset indices are to follow the same path.

### Implementation

#### Value-independent types

- **Strategy:** when the type does not depend on the value, the frontend accepts the expression and the value is resolved after static substitution and constant folding.
- **Status:** currently implemented for Cartesian shift distances; offset indices are to follow the same path.

#### Value-dependent types

- **Strategy:** when the type depends on the value, type deduction has to run after static binding, once per specialization rather than once per definition.
- **Status:** currently not implemented as this is a bigger change to the frontend. Until then, these uses require a literal or a supported closed-over constant.

## Consequences

- Each distinct compile-time value is one compilation, as for every static parameter.
- Embedded NumPy and CuPy execution compute domains from the actual values and need no static value for a domain. The compiled backends and the tracing embedded backends (`jax_jit`, `torch_compile`) do.
- Whether a value is known at compile time is only decided when the program is compiled for its static parameters, so a violation cannot be detected when the field operator is defined. With type deduction per specialization, this will also hold for type errors of value-dependent uses.
- The tracing embedded backends currently also need static values for scalars that determine a program domain, a `concat_where` bound or a Python `if`.
