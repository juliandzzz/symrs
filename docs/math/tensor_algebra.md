# Tensor Algebra

Abstract-index notation lets you simplify tensor expressions before choosing coordinates or filling in components. SymRS uses the symmetries you declare to combine equivalent products and test identities such as the first Bianchi identity.

## Quick Start

Declare that swapping the two slots of $A$ changes its sign. The expressions cancel, but the result still records the free indices $a,b$.

```pycon
>>> from symrs.tensor import Index, SignedPermutation, TensorFactor, TensorHead
>>> from symrs.tensor import TensorProduct, TensorSum, Variance, canonicalize_tensor_expr
>>> down = Variance.Covariant
>>> A = TensorHead("A", [down, down], [SignedPermutation([1, 0], -1)])
>>> a, b = Index.covariant("a"), Index.covariant("b")
>>> ab = TensorProduct([TensorFactor(A, [a, b])])
>>> ba = TensorProduct([TensorFactor(A, [b, a])])
>>> result = canonicalize_tensor_expr(TensorSum([(1, ab), (1, ba)]))
>>> result.is_zero(), [index.name for index in result.free_indices]
(True, ['a', 'b'])
```

$$
A_{ab}+A_{ba}=0.
$$

![Signed slot symmetries and abstract-index canonicalization](../assets/figures/tensor_algebra.svg){ .domain-figure }

The diagram illustrates how canonicalization accounts for both slot symmetries and dummy relabelings. SymRS uses a signed Butler–Portugal double-coset search for individual products, then reduces multi-term identities separately.

## Core Workflows

### Combine products with renamed dummy indices

A lower slot and an upper slot with the same label form a contraction. Changing the dummy label does not change the contraction, so the two products below combine.

```pycon
>>> u = TensorHead("u", [down])
>>> v = TensorHead("v", [Variance.Contravariant])
>>> def contraction(name):
...     return TensorProduct([TensorFactor(u, [Index.covariant(name)]),
...                           TensorFactor(v, [Index.contravariant(name)])])
>>> contracted = TensorSum([(1, contraction("i")), (1, contraction("j"))]).canonicalize()
>>> [(coefficient, product)] = contracted.terms
>>> int(coefficient), product.free_indices
(2, [])
```

$$
u_iv^i+u_jv^j=2u_iv^i.
$$

### Reduce a Bianchi sum

`TensorHead.riemann()` declares the Riemann tensor’s signed slot symmetries. Its cyclic sum vanishes by a relation among three terms, not by a single pairwise slot swap.

```pycon
>>> riemann = TensorHead.riemann("R")
>>> def term(labels):
...     indices = [Index.covariant(i) for i in labels]
...     return TensorProduct([TensorFactor(riemann, indices)])
>>> cyclic = TensorSum((1, term(labels)) for labels in ("abcd", "acdb", "adbc"))
>>> reduced = cyclic.canonicalize()
>>> reduced.is_zero()
True
```

$$
R_{abcd}+R_{acdb}+R_{adbc}=0.
$$

Use `meld()` when the answer should use only terms from the input. It cancels the cyclic sum but leaves a lone $R_{adbc}$ as one term. Canonicalization expands that same term in a fixed basis.

```pycon
>>> from symrs.tensor import CovariantExpr
>>> CovariantExpr.from_tensor_sum(cyclic).meld().is_zero()
True
>>> single = CovariantExpr.from_tensor_sum(TensorSum([(1, term("adbc"))]))
>>> len(single.meld().terms), len(single.canonicalize().terms)
(1, 2)
```

### Antisymmetrize in a fixed dimension

Three independent antisymmetric slots cannot survive in a two-dimensional index space. In dimension three the same expression need not vanish.

```pycon
>>> heads = [TensorHead(name, [down]) for name in "uvw"]
>>> permutations = [(1, "abc"), (-1, "acb"), (-1, "bac"),
...                 (1, "bca"), (1, "cab"), (-1, "cba")]
>>> schouten = TensorSum(
...     (sign, TensorProduct([TensorFactor(head, [Index.covariant(index)])
...                           for head, index in zip(heads, labels)]))
...     for sign, labels in permutations)
>>> schouten.canonicalize(dimension=2).is_zero()
True
>>> schouten.canonicalize(dimension=3).is_zero()
False
```

$$
u_{[a}v_b w_{c]}=0\qquad(d=2).
$$

## API at a Glance

| `symrs.tensor` entry point | Use it to… |
| --- | --- |
| `Variance`, `Index` | Declare upper and lower indices. |
| `SignedPermutation(images, sign=1)`, `TensorHead(name, slots, generators=None)` | Give a tensor its slot symmetries. |
| `SignedPermutationGroup(degree, generators)`, `.order`, `.contains(permutation)` | Build a signed Schreier–Sims stabilizer chain; use `.base`, `.strong_generators`, `.transversal(level)`, or `.transporter(level, image)` to inspect it. |
| `TensorHead.riemann(name)` | Declare Riemann pair antisymmetry and pair exchange. |
| `TensorFactor(head, indices)`, `TensorProduct(factors)` | Attach names to slots and multiply factors. |
| `TensorSum(terms)`, `.terms`, `.free_indices`, `.is_zero()` | Build and inspect rational linear combinations. |
| `.canonicalize(*, dimension=None)`, `canonicalize_tensor_expr(expression, *, dimension=None)` | Reduce slot and dummy-index symmetries, Bianchi relations, and (with a positive dimension) Schouten relations. |
| `CovariantExpr.from_tensor_sum(sum)`, `.meld(*, dimension=None, ...)` | Reduce slot identities in a basis drawn from the input terms. |
| `YoungTableau(rows)`, `YoungTableau.standard(shape)` | Validate a standard zero-based tableau or enumerate the tableaux of a partition. |
| `YoungProjector(tableau, slots)`, `.terms`, `.project(sum)`, `.garnir_relations(sum)` | Apply the hook-normalized Young projector to named free indices or compute the signed Garnir residuals. |

## Guarantees, Internals & Verification

??? info "Index spaces and normal forms"

    - **Abstract indices.** `TensorSum` is a rational linear combination of commuting tensor
      products in one index space. Each name occurs once free or twice with opposite variances
      as a dummy. Summands must share their named free indices and variances, retained even on zero.
      A signed Schreier–Sims chain represents slot actions; the Butler–Portugal search normalizes
      each product modulo slot symmetries and dummy relabeling, and detects opposite-sign representatives
      of the same product. The group order includes the sign kernel: the two signs of a permutation
      are distinct group elements.
    - **Multi-term reduction.** `TensorHead.riemann("R")` declares pair antisymmetry and pair exchange;
      reduction also uses the first Bianchi identity $R_{abcd}+R_{acdb}+R_{adbc}=0$. A fixed positive
      dimension $d$ adds Schouten relations from antisymmetrizing $d+1$ slots of equal variance,
      possibly across factors or dummy slots. The finite relation closure starts from the input
      products and their metric normal forms; it does not insert extra metric pairs.
    - **Young projection.** `slots` selects distinct named free indices of one variance, in tableau
      entry order. Projection acts across factors without changing dummy indices and does not apply
      multi-term reduction or remove metric traces. `garnir_relations` returns residual sums, not
      a Boolean verdict. For column-antisymmetric input, vanishing of the residuals after one-term
      canonicalization tests the column Garnir relations.
    - **Limits.** Budget exhaustion returns an error, never a partial normal form. Coordinate
      components belong to the separate [differential geometry API](differential_geometry.md).

??? info "Rust and Python entry points"

    Use [`symrs.tensor`](../../python/symrs/tensor.py) in Python. The [abstract-index binding](../../crates/python/src/math/tensor/mod.rs) connects to [`symrs_tensor`](../../crates/math/tensor/src/lib.rs) in the [Rust crate](../../crates/math/tensor/Cargo.toml). The shared symbolic types are in [`symrs`](../../crates/symrs/src/lib.rs).

    | Rust type | Constructor | Key methods |
    | --- | --- | --- |
    | `Variance` | `Variance::Covariant`, `Variance::Contravariant` | Slot variance for `Index` and `TensorHead`. |
    | `Index` | `Index::new(name, variance)`, `Index::covariant(name)`, `Index::contravariant(name)` | `.name()`, `.variance()`. |
    | `Sign` | `Sign::Positive`, `Sign::Negative` | Sign of a slot permutation. |
    | `SignedPermutation` | `SignedPermutation::new(images, sign)` | Declares a signed slot permutation for a tensor head. |
    | `TensorHead` | `TensorHead::new(name, slots, generators)`, `TensorHead::unsymmetric(name, slots)`, `TensorHead::riemann(name)` | `.name()`. |
    | `TensorFactor` | `TensorFactor::new(head, indices)` | `.head()`, `.indices()`. |
    | [`SignedPermutationGroup`](../../crates/math/tensor/src/group.rs) | `SignedPermutationGroup::new(degree, generators)` | `.order()`, `.contains(permutation)`, `.base()`, `.strong_generators()`, `.transversal(level)`, `.transporter(level, image)`. |
    | [`YoungTableau`, `YoungProjector`](../../crates/math/tensor/src/young.rs) | `YoungTableau::new(rows)`, `YoungTableau::standard(shape)`, `YoungProjector::new(tableau, slots)` | `.project(sum)`, `.garnir_relations(sum)`, `.terms()` on the projector. Use `YoungTableau::standard_with_limits(shape, limits)` or `YoungProjector::with_limits(tableau, slots, limits)` to set explicit bounds. |
    | `TensorProduct` | `TensorProduct::new(factors)` | `.factors()`, `.free_indices()`, `.multiply(other)`. |
    | `TensorSum` | `TensorSum::new(terms)` with `(BigRational, TensorProduct)` pairs | `.terms()`, `.free_indices()`, `.is_zero()`, `.canonicalize()`, `.canonicalize_with_limits(limits)` (Bianchi reduction without a fixed dimension). |
    | [`TensorMetric`](../../crates/math/tensor/src/metric.rs) | `TensorMetric::new(name)` | `.covariant(first, second)`, `.contravariant(first, second)`, `.raise(product, name)`, `.lower(product, name)`; `TensorMetric::identity(upper, lower)` builds a mixed identity factor. |
    | `TensorCanonicalizer` | `TensorCanonicalizer::new(dimension: Option<NonZeroUsize>, limits: TensorLimits)`, `TensorCanonicalizer::default()` | `.canonicalize(&sum)` (metric contractions and signed one-term normalization), `.reduce(&sum)` (also first Bianchi and, with a fixed dimension, Schouten). |
    | `TensorLimits` | `TensorLimits::unbounded()`, `TensorLimits::default()`, `with_*` builders | Optional bounds on slots/factors per product and orbit/relation work per call. Defaults are unbounded; opt-in bounds count structural steps, not rational-arithmetic bit budgets. |
    | `TensorError` | Returned by fallible abstract-index operations. | `TensorError::LimitExceeded { resource, limit }` signals an incomplete computation, not a partial result. |
    | `TensorLimit` | `TensorLimit::MonomialSize`, `TensorLimit::OrbitSteps`, `TensorLimit::RelationSteps` | Resource reported by `TensorError::LimitExceeded`. |

    Rust also exports `canonicalize_tensor_expr(&sum)` at the `symrs_tensor` crate root. Python
    accepts optional `max_monomial_size`, `max_orbit_steps`, and `max_relation_steps` on `meld` but does not expose `TensorMetric`,
    `TensorCanonicalizer`, or `TensorLimits`.

??? info "Tests and demos"

    - [Canonicalization tests](../../crates/math/tensor/src/tests.rs) exercise signed stabilizers, dummy renaming, rational Bianchi and Schouten reduction, explicit metric contractions, and limit errors.
    - [Python tensor tests](../../python/tests/test_tensor.py) exercise the public index and tensor types. The [extended binding regressions](../../python/tests/test_dom_geom_stats.py) check group membership and order, Young projector idempotence, and Garnir residuals. The [physics and GR demo](../../demos/physics_gr_quantum.py) constructs a Bianchi sum. There is no dedicated canonicalization benchmark.

[Documentation Index](../index.md)
