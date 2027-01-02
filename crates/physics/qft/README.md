# Exact QFT calculations in Rust

`symrs-qft` counts local EFT operators, expands four-dimensional superspace actions, computes instanton series, and integrates lattice gauge observables. Its coefficients are integers, rational numbers, or rational functions; the examples below do not use numerical fits.

## Count SMEFT operators

```rust
use std::num::NonZeroU16;
use symrs_qft::hilbert::smeft::{smeft_basis, EftOrder};

let basis = smeft_basis(EftOrder::Six, NonZeroU16::MIN)?;
assert_eq!(basis.total(), 84.into());
assert_eq!(basis.baryon_conserving(), 76.into());
# Ok::<(), symrs_qft::hilbert::HilbertError>(())
```

These numbers include Hermitian conjugates. For one generation the 76 baryon-conserving coefficients correspond to 42 Hermitian Warsaw representatives and 17 complex representatives plus their conjugates (59 representatives before adding h.c.). `sectors()` retains field powers and derivative count. The algorithm projects the same shortened-character plethystic exponential used by `hilbert_series`; the SMEFT numbers are not a lookup table.

For direct character integrals, `hilbert::torus::LaurentPolynomial` accepts rational coefficients and arbitrary-precision signed exponents. `normalized_haar` takes a list of compact-group factors and uses the full two-sided Weyl density, including for torus polynomials that are not Weyl invariant.

```rust
use num_rational::BigRational;
use symrs_qft::hilbert::torus::{su2_character, u1_character, WeylFactor};

let su2 = &[WeylFactor::Su2];
let doublet = su2_character(1);
assert_eq!(doublet.multiply(&doublet).normalized_haar(su2)?, BigRational::from_integer(1.into()));
// Against the same measure, the torus monomial z² is not a class character.
assert_eq!(u1_character(2).normalized_haar(su2)?, BigRational::new((-1).into(), 2.into()));
# Ok::<(), symrs_qft::hilbert::torus::TorusError>(())
```

## Vacuum gravity

In four dimensions, use `FieldKind::WeylCurvature(Chirality::Left)` and `FieldKind::WeylCurvature(Chirality::Right)` as separate species in `hilbert_series`. Both have dimension two. The jets with `k` derivatives have Spin(4) weights `(4+k,k)` and `(k,4+k)`.

In five dimensions the Weyl tensor is a single 35-component SO(5) representation. `torus::so5_character([2+k, 2])` gives its on-shell jets in orthogonal weight coordinates, and `WeylFactor::So5` integrates on the two rotation planes. The connected group retains parity-odd scalars.

```rust
use symrs_qft::hilbert::vacuum_gravity_5d;

let series = vacuum_gravity_5d(22)?; // doubled dimension
// Dimension ten has five C⁵ and seven D²C⁴ invariants.
assert_eq!(series.total_at_dimension_twice(20), Some(12.into()));
assert_eq!(series.total_at_dimension_twice(22), Some(5.into()));
# Ok::<(), symrs_qft::hilbert::HilbertError>(())
```

## Other calculations

- **Superspace:** build polynomials of dotted/undotted Grassmann coordinates and even/odd component jets. Apply covariant derivatives or extract Berezin coefficients directly. `superspace::compiler::compile_action` accepts a polynomial Kähler potential and superpotential for chiral matter, optionally coupled to an Abelian vector. Auxiliary elimination keeps the nonzero-Hessian domain explicit. Gauge invariance and reality of the supplied action are the caller’s responsibility.
- **Seiberg–Witten:** `su2_periods` returns the electric and logarithmic dual series; `su2_prepotential` gives the instanton part in the normalization of `−ε₁ε₂ log Z`. Here the eigenvalues are `[a, −a]`, `a ∼ √u`, and `q = Λ⁴/4`. The first three instanton terms are `q/(2a²) + 5q²/(64a⁶) + 3q³/(64a¹⁰)`. Divide this series by `4πi` to obtain the geometric prepotential’s instanton part, with one-loop term `i a² log(a²/Λ²)/(2π)` up to a quadratic ambiguity. `nekrasov_fixed_points` retains symbolic Euler factors; `nekrasov_partition_function` evaluates them for trace-zero SU(N) eigenvalues. The connected `nekrasov_sw_limit` extracts instanton orders through three.
- **Lattice:** `unitary_weingarten` and `orthogonal_weingarten` produce rational functions of dimension through order six. Use the fixed-dimension APIs at low rank; substituting the rank into a generic rational formula need not give the Moore–Penrose value. Balanced `U`/`U*` moments apply to SU(N) as well as U(N). `WilsonLattice` computes planar Wilson and Creutz series with Wilson weight `exp[(β/N) Re Tr Uₚ]`.

For example, the fourth moment of a single unitary matrix entry is `2/[N(N+1)]`:

```rust
use num_rational::BigRational;
use symrs_qft::lattice::BalancedLink;

let entries = [(0, 0), (0, 0)];
let observable = BalancedLink::new(&entries, &entries)?;
let expected = BigRational::new(1.into(), 6.into());
assert_eq!(observable.symbolic_moment().evaluate(3), Some(expected.clone()));
assert_eq!(observable.moment(3)?, expected);
# Ok::<(), symrs_qft::lattice::LatticeError>(())
```

The Lorentz group in the Hilbert integral is connected: an Abelian field strength has **three** independent quartic scalars, of which **two** are CP even. The leading Wilson logarithm is `−log(β/(2N²))` for SU(N) with N ≥ 3; SU(2) instead gives `−log(β/4)`, and SU(3) already has an analytic correction at order β.

Run `cargo test -p symrs-qft --all-targets` to reproduce the exact checks. See the [workspace guide](../../../AGENTS.md) for contributor instructions.
