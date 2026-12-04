# Clifford Algebras

The Clifford product combines dot products and oriented area elements in one algebra. It gives you a compact way to represent rotations and to encode points, planes, and spheres so that the same algebra can express motion and incidence.

## Quick Start

In the plane $Cl_{2,0}$, the bivector $e_{12}=e_1e_2$ fixes the rotation plane. The coefficient masks `0` and `3` select the scalar and bivector parts of a rotor.

```pycon
>>> from symrs import pi
>>> from symrs.clifford import MetricSignature, Multivector
>>> signature = MetricSignature.euclidean(2)
>>> e1 = Multivector.basis_vector(signature, 0)
>>> e2 = Multivector.basis_vector(signature, 1)
>>> rotor = (e1*e2).rotor(55*pi/180)
>>> scalar, bivector = rotor[0], rotor[3]
```

$$
\left(\cos\frac{11\pi}{72},-\sin\frac{11\pi}{72}\right)
$$

![A planar vector rotated by the Clifford sandwich product](../assets/figures/clifford_algebras.svg){ .domain-figure }

## Core Workflows

### Apply a rotor to a vector

A rotor acts by multiplying a vector on both sides: by the rotor on the left and its reverse on the right. With the same plane as above, a quarter turn maps $e_1$ to $e_2$ exactly.

```pycon
>>> quarter_turn = (e1*e2).rotor(pi/2)
>>> turned = quarter_turn.sandwich(e1).simplified()
>>> x, y = turned[1], turned[2]
```

$$
(0,1)
$$

### Translate a point and check incidence

Translate a point and an incident plane by the same displacement. Their coordinates change, but the moved point still lies on the moved plane.

```pycon
>>> from symrs.clifford import Pga3d
>>> point = Pga3d.point((1, 2, 3))
>>> plane = Pga3d.plane((1, 0, 0), -1)
>>> motion = Pga3d.translator((4, -1, 2))
>>> moved = motion.sandwich(point)
>>> coordinates = Pga3d.point_coordinates(moved)
```

$$
(5,1,5)
$$

```pycon
>>> Pga3d.meet(motion.sandwich(plane), moved).is_zero()
True
```

### Test whether a point lies on a sphere

In conformal geometric algebra, a point is a null vector. Its scalar product with an inner-product sphere is zero exactly when it lies on that sphere.

```pycon
>>> from symrs.clifford import Cga3d
>>> unit_sphere = Cga3d.sphere((0, 0, 0), 1)
>>> boundary_point = Cga3d.point((1, 0, 0))
>>> boundary = boundary_point.scalar_product(unit_sphere)
>>> center = Cga3d.origin().scalar_product(unit_sphere)
>>> boundary == 0, center.as_rational()
(True, (1, 2))
```

$$
P(1,0,0)\mathbin{\cdot}S=0,\qquad P(0,0,0)\mathbin{\cdot}S=\tfrac12.
$$

<a id="python-api"></a>

## API at a Glance

| `symrs.clifford` entry point | Use it to… |
| --- | --- |
| `MetricSignature(positive, negative=0, null=0)`, `.euclidean()`, `.sta()`, `.pga3d()`, `.cga3d()` | Set the squares and order of the basis vectors. |
| `Multivector`, `.basis_vector()`, `.basis_blade()`, `.scalar()`, `.terms`, `.coefficient()` | Construct or inspect sparse symbolic multivectors. |
| `Multivector.geometric_product()`, `.outer_product()`, `.inner_product()`, `.scalar_product()`, `.grade()` | Multiply, contract, or extract blades by grade. |
| `Multivector.rotor()`, `.sandwich()`, `.reverse()`, `.reflect()`, `.inverse()` | Build and apply a rotor or reflect through a vector normal. |
| `Pga3d`, `Cga3d` | Construct geometry, compute meets and joins, and build translations or motors. |

## Guarantees, Internals & Verification

??? info "Products, duals, geometric models, and bounds"

    - **Blades and products.** $Cl(p,q,r)$ orders orthogonal generators by
      square $+1$, $-1$, then $0$. Sparse terms pair a blade mask with a symbolic
      expression: bit `i` selects basis vector `i`, grade is the bit count, and
      mask `0` is scalar. Python `*` is the geometric product; use `scale` for
      a scalar factor. The Hestenes inner product omits scalar operands;
      `scalar_product` extracts the scalar part without reversing either input.
    - **Duality and inverse.** `dual` and `undual` are the right Poincaré
      complement and its inverse, usable even with a null basis direction.
      Metric duality instead multiplies on the right by the inverse
      pseudoscalar (or the pseudoscalar for `metric_undual`) and rejects
      degenerate metrics. `inverse` only certifies a reverse-over-scalar
      inverse: the two reverse products must simplify to the same nonzero
      scalar, with an explicit nonzero condition if its value is unknown.
    - **Versors.** `sandwich(X)` computes $M X\widetilde M$, not $M X M^{-1}$.
      Use it for unit rotors and translators. `reflect` uses a vector normal
      with a certified inverse and applies grade involution to the operand.
      `rotor(angle)` requires a bivector whose square simplifies to an exact
      rational scalar. Its sign selects trigonometric (negative), hyperbolic
      (positive), or terminating (zero) half-angle expressions.
    - **PGA and CGA.** In projective $Cl(3,0,1)$, planes are vectors, points
      are homogeneous trivectors, and lines are bivectors. `meet` wedges;
      `join` uses the regressive product. Coordinate extraction divides by
      homogeneous weight and rejects an ideal point (weight zero). In
      conformal $Cl(4,1,0)$, `sphere` and `plane` produce inner-product
      representations, whereas `plane_through` and `sphere_through` produce
      outer-product blades. CGA `meet` takes outer-product blades: convert
      inner-product inputs with `metric_undual()` first. CGA points are null
      vectors; their incidence with an inner-product sphere is tested with
      the scalar product. Both models’ `motor` methods require a rotation
      bivector in the first three (Euclidean) basis directions and compose
      rotation about the origin followed by translation.
    - **Bounds and domains.** The signature dimension is at most 12, sparse
      construction accepts at most 65,536 input terms (including repeats),
      and general products inspect at most 1,048,576 candidate blade pairs
      per product. Binary operations require matching signatures. Coefficient
      restrictions apply to the entire element, even when a product or grade
      projection drops a term. In Rust, `rational_terms` rejects nonrational
      coefficients and domains not certified by rational evaluation.

??? info "Python and Rust entry points"

    Import from [`symrs.clifford`](../../python/symrs/clifford.py). Multivector coefficients accept exact expressions, strings, integers, or `Fraction` values. Rust exposes these types through [`symrs::math::clifford`](../../crates/symrs/src/math/structures/algebras/clifford/mod.rs).

    | Type | Constructors | Key Methods |
    | --- | --- | --- |
    | [`MetricSignature`](../../crates/symrs/src/math/structures/algebras/clifford/multivector.rs) | `new(p, q, r)`; constants `G3`, `STA`, `PGA_3D`, `CGA_3D` | `.dimension()`, `.basis_square(index)`, `.pseudoscalar_mask()`. |
    | `Multivector` | `from_terms(signature, terms)`, `zero(signature)`, `scalar(signature, coefficient)`, `basis_vector(signature, index)`, `basis_blade(signature, mask)` | `.signature()`, `.domain_conditions()`, `.terms()`, `.coefficient(mask)`, `.is_zero()`, `.is_pure_grade(grade)`, `.grade(grade)`, `.add(&rhs)`, `.scale(scalar)`; `.geometric_product(&rhs)`, `.outer_product(&rhs)`, `.inner_product(&rhs)`, `.left_contraction(&rhs)`, `.right_contraction(&rhs)`, `.regressive_product(&rhs)`, `.scalar_product(&rhs)`; `.grade_involution()`, `.reverse()`, `.conjugate()`, `.dual()`, `.undual()`, `.metric_dual()`, `.metric_undual()`, `.norm_squared()`, `.inverse()`, `.sandwich(&element)`, `.reflect(&element)`, `.rotor(angle)`, `.simplified()`, `.specialize_rational(replacements)`, `.rational_terms()`. |
    | [`Pga3d`](../../crates/symrs/src/math/structures/algebras/clifford/geometry.rs) | `point(position)`, `homogeneous_point(position, weight)`, `plane(normal, offset)`, `line(first, second)`, `translator(displacement)`, `motor(&rotation_plane, angle, displacement)` | Associated `SIGNATURE`, `meet(&first, &second)`, `join(&first, &second)`, `point_coordinates(&point)`. |
    | `Cga3d` | `origin()`, `infinity()`, `point(position)`, `sphere(center, radius_squared)`, `plane(normal, offset)`, `line(first, second)`, `circle(first, second, third)`, `plane_through(points)`, `sphere_through(points)`, `translator(displacement)`, `motor(&rotation_plane, angle, displacement)` | Associated `SIGNATURE`, `meet(&first, &second)`, `join(&first, &second)`. |

??? info "Tests, benchmarks, and demos"

    - The [Rust Clifford tests](../../crates/symrs/src/math/structures/algebras/clifford/tests.rs) check blade associativity, exact incidence, motor action, domain preservation, and resource rejection. The [Python Lie and Clifford tests](../../python/tests/test_lie_clifford.py) check exact products, rotor expressions, incidence, and input rejection.
    - Run `.venv/bin/python demos/algebra_geometry_crypto.py` for the [PGA translation](../../demos/algebra_geometry_crypto.py#L79-L83).
    - The suites use mathematical identities and known exact cases. There is no separate external-oracle audit or dedicated Cargo benchmark for Clifford algebras; [`eval_streaming`](../../crates/symrs/benches/eval_streaming.rs) measures expression evaluation instead.

[Documentation Index](../README.md)
