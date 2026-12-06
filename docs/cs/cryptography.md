# Cryptography

Use this guide to reduce integer lattice bases, find shortest vectors or closest points, work with finite fields and codes, or audit small constraint systems. The computations are variable-time: do not use them to process production secrets. SymRS checks local constraints; it does not implement a cryptographic protocol or proof system.

## Quick Start

Two long, nearly parallel arrows can describe the same lattice as two short arrows. Run LLL on a basis stored as rows: it returns a reduced basis and the integer row transformation that produced it.

```pycon
>>> from symrs import crypto as c
>>> rows = [[1, 0], [5, 2]]
>>> reduced, transform = c.LatticeBasis(rows).lll()
>>> assert reduced == [[1, 0], [0, 2]]
>>> assert transform == [[1, 0], [-5, 1]]
```

$$
B_{\mathrm{reduced}}
=\underbrace{\begin{pmatrix}1&0\\-5&1\end{pmatrix}}_{U}
 \begin{pmatrix}1&0\\5&2\end{pmatrix}
=\begin{pmatrix}1&0\\0&2\end{pmatrix}.
$$

![Original and reduced basis arrows on one lattice, next to elliptic-curve chord addition](../assets/figures/crypto_coding.svg){ .domain-figure }

*The left panel compares two bases for the same lattice, and the right illustrates the elliptic-curve addition rule used below.*

For an exact shortest vector, use `c.LatticeBasis(rows).exact_svp()` and call `verify` on the resulting certificate with the original basis. LLL by itself does not solve that problem.

## Core Workflows

### Add points on an elliptic curve

The figure draws the chord rule over the reals. In Python the arithmetic is over a prime field: use coefficient 6 for $-1$ modulo 7.

```pycon
>>> from symrs import crypto as c
>>> curve = c.PrimeCurve(7, 6, 1)
>>> p, q = curve.point(6, 1), curve.point(0, 1)
>>> curve.add(p, q).coordinates
(1, 6)
```

$$
(6,1)+(0,1)=(1,6)\quad\text{on }y^2=x^3-x+1\text{ over }\mathbb F_7.
$$

### Multiply in a polynomial quotient

Adjoin a root of $t^2+t+1$ to the field with two elements. SymRS checks the defining polynomial and reduces powers of the root to degree less than two.

```pycon
>>> from symrs import crypto as c
>>> field = c.FiniteExtField(2, [1, 1, 1])
>>> alpha = field.element([0, 1])
>>> assert alpha * alpha == alpha + field.constant(1)
>>> field.cardinality
4
```

$$
\alpha^2=\alpha+1\quad\text{in }\mathbb F_2[t]/(t^2+t+1).
$$

### Check a constraint witness

Over $\mathbb F_7$, set $z_2=z_1^2$ and $z_3=z_2$, with wire zero fixed to 1. Check the proposed wire values directly, then use the quadratic arithmetic program (QAP) to check exact polynomial divisibility.

```pycon
>>> from symrs import crypto as c
>>> square = ([(1, 1)], [(1, 1)], [(2, 1)])
>>> copy_output = ([(2, 1)], [(0, 1)], [(3, 1)])
>>> circuit = c.R1csSystem(7, 4, [square, copy_output])
>>> witness = [1, 3, 2, 2]
>>> circuit.check_witness(witness)
True
>>> qap = circuit.to_qap()
>>> assert qap.vanishing == [0, 6, 1]
>>> assert qap.witness_quotient(witness) == [2]
>>> qap.witness_quotient([1, 3, 2, 3]) is None
True
```

$$
A(X)B(X)-C(X)=2Z(X),\qquad Z(X)=X(X-1)\quad\text{over }\mathbb F_7.
$$

### Repair two corrupted symbols

A Reed–Solomon code evaluates a message polynomial at distinct points. This code has distance 5 and can correct two symbol errors; the decoder reports each changed index and its error magnitude.

```pycon
>>> from symrs import crypto as c
>>> code = c.ReedSolomonCode(7, 3, [0, 2, 4, 6, 1, 3, 5])
>>> word = code.encode([4, 2, 3])
>>> received = word.copy()
>>> received[0] = (received[0] + 3) % 7
>>> received[4] = (received[4] + 5) % 7
>>> corrected, errors = code.decode(received)
>>> corrected == word
True
>>> errors
[(0, 3), (4, 5)]
>>> code.minimum_distance, code.correction_radius
(5, 2)
```

## API at a Glance

| Python entry point | Use it to… |
| --- | --- |
| `symrs.crypto.LatticeBasis`, `symrs.crypto.lll_reduce`, `symrs.crypto.bkz_reduce`, `symrs.crypto.babai_nearest_plane` | Reduce integer-row bases or approximate the nearest lattice point. |
| `symrs.crypto.LatticeBasis.exact_svp`, `symrs.crypto.LatticeBasis.exact_cvp` | Certify a shortest nonzero vector or a closest lattice point to an exact rational target. |
| `symrs.crypto.FiniteExtField`, `symrs.crypto.CyclotomicRing` | Do exact extension-field arithmetic or multiply in a negacyclic ring. |
| `symrs.crypto.BooleanGroebnerBasis`, `symrs.crypto.FqGroebnerBasis` | Reduce Boolean polynomials or polynomials over a prime field modulo generators. |
| `symrs.crypto.PrimeCurve`, `symrs.crypto.VeluIsogeny` | Add and multiply points, compute pairings, or quotient by a certified subgroup. |
| `symrs.crypto.R1csSystem`, `symrs.crypto.Qap` | Check circuit witnesses, audit uniqueness on fixed inputs, or check polynomial divisibility. |
| `symrs.crypto.PlonkishCircuit`, `symrs.crypto.AirCircuit` | Check an assignment or classify private witnesses/traces for one public input. |
| `symrs.crypto.LinearCode`, `symrs.crypto.ReedSolomonCode` | Encode words and compute syndromes; Reed–Solomon also supports exact bounded-distance decoding. |

## Guarantees, Internals & Verification

See the [`symrs.crypto` module](../../python/symrs/crypto.py) and [domain stubs](../../python/symrs/_domain_stubs.pyi). The Rust owner is [`symrs-crypto`](../../crates/cs/crypto/src/lib.rs).

??? info "Mathematical contracts and limitations"

    ### Lattice reduction and nearest plane

    A basis is a nonempty matrix of independent integer **rows**, possibly
    with fewer rows than ambient coordinates. LLL can pre-reduce with floating-point
    arithmetic, then checks or completes reduction using exact rational Gram–Schmidt.
    With Lovász parameter $1/4 < \delta < 1$ (default $3/4$), success gives a
    unimodular integer transform $U$ with $B_{\mathrm{reduced}}=UB_{\mathrm{input}}$
    and a size-reduced basis satisfying the Lovász inequalities. LLL does not promise a shortest vector.
    BKZ enumerates shortest vectors in blocks projected orthogonally to preceding
    rows; a successful full-rank block makes the first row a shortest nonzero
    vector of the original lattice. Babai rounds in reverse Gram–Schmidt order
    (half ties away from zero) and returns an approximate closest lattice point
    and its coefficients in the queried basis, not an exact CVP certificate.

    `LatticeBasis.exact_svp(*, max_nodes=1_000_000, block_size=None, delta=None, max_steps=None, max_bkz_nodes=1_000_000)`
    returns an `SvpCertificate`. `LatticeBasis.exact_cvp(target, *, method="enumeration", max_nodes=1_000_000, block_size=None, delta=None, max_steps=None, max_bkz_nodes=1_000_000)`
    returns a `CvpCertificate`. Both pre-reduce with LLL, or with BKZ if `block_size` is supplied, then search exactly. For CVP,
    `method="kannan_embedding"` can fall back to direct enumeration using the same node budget; ties need not select the same
    point across methods. The rational target must have the ambient dimension, but need not lie in the row span.

    The certificate’s `point` is `(vector, coefficients_in_original_basis)`. `SvpCertificate.squared_norm` is an integer;
    `CvpCertificate.squared_distance` is a `Fraction` that includes the perpendicular residual.
    `SvpCertificate.verify(basis, *, max_nodes=1_000_000)` and `CvpCertificate.verify(basis, target, *, max_nodes=1_000_000)`
    check membership and the objective, then re-enumerate on the original basis to rule out strictly better points. Replay has
    its own budget and can exhaust it even after a successful search. Exhaustion raises `RuntimeError`, not an approximate answer.

    ### Finite fields and polynomial quotients

    `FiniteExtField` presents $\mathbb F_{p^m}=\mathbb F_p[t]/(f)$ with ascending
    coefficients. The constructor normalizes $f$ to monic and checks irreducibility
    by Rabin’s test. Same cardinality is not enough for arithmetic between
    different presentations. Elements expose inversion, Frobenius $a\mapsto a^p$,
    base-field trace and norm, and the minimal polynomial over $\mathbb F_p$.

    Boolean algebraic normal forms (ANFs) are squarefree in
    $\mathbb F_2[x_0,\ldots,x_{v-1}]/(x_i^2-x_i)$; bit $i$ denotes $x_i$,
    mask `0` denotes one, and duplicate masks cancel. Rust converts truth tables
    indexed by assignment masks with the subset Möbius transform. Both Gröbner
    implementations use graded reverse lexicographic order and need not return
    interreduced bases. Despite the `Fq` name, that API uses the ordinary
    polynomial ring over a **prime** field; field equations $x_i^p-x_i$ are not
    implicit there. A zero remainder certifies ideal membership.

    The cyclotomic ring is $(\mathbb Z/q\mathbb Z)[x]/(x^n+1)$ for power-of-two
    $n$. Terms wrapping past degree $n-1$ change sign. Rust’s schoolbook product
    also accepts composite $q$. The radix-2 negacyclic number-theoretic transform
    (NTT) requires prime $q\equiv1\pmod{2n}$. A plan evaluates at the $n$ odd
    powers of a primitive $2n$-th root and multiplies pointwise before inverting.
    Spectra from different rings or roots cannot be mixed.

    ### Curves, pairings, and isogenies

    Prime and extension curves use nonsingular short Weierstrass equations
    $y^2=x^3+ax+b$ in characteristic greater than three. Affine coordinates
    are checked on construction; the point at infinity is represented separately.
    The Miller-based Weil pairing requires both arguments killed by the supplied
    order $r$. The reduced Tate pairing requires only the first argument killed by
    $r$, and $r$ must divide the field cardinality minus one. Both reject $r<2$
    or $r$ divisible by the characteristic. A prime-field Vélu isogeny is the
    quotient by a certified rational subgroup. Pass every subgroup point, including
    the identity, to `velu_isogeny`; for a cyclic kernel, `from_generator` instead
    checks a generator’s exact order. The degree is the subgroup’s order, and
    kernel points map to the target identity.

    ### Defensive constraint audits and coding

    A rank-one constraint system (R1CS) imposes $(A_i\cdot z)(B_i\cdot z)=C_i\cdot z$ in each row, with wire zero fixed to one.
    The audit classifies one fixed-wire assignment at a time using a Gröbner
    basis with prime-field equations for free wires. Zero, one, or two returned
    witnesses certify inconsistency, uniqueness, or nonuniqueness for that assignment.
    Exhaustion returns an error, not a conclusion. A quadratic arithmetic program
    (QAP) interpolates rows at distinct field points. A well-formed witness satisfies
    the circuit exactly when its combined $A(X)B(X)-C(X)$ is divisible by the
    row-domain vanishing polynomial $Z(X)$.

    `PlonkishCircuit(characteristic, rows, advice_columns, fixed_columns=None, instance_columns=0)` checks local
    constraints. Use `add_gate(rows, polynomial)`, `add_copy(left, right)`, and `add_lookup(rows, query, table)` to
    require polynomial vanishing, equality between absolute cells, and ordered tuple membership, respectively. Gate and
    lookup rotations wrap; `rows=None` selects all rows. Static lookup entries are reusable: there is no multiset check.
    Supply all public instance cells and private advice cells in flat column-major order.

    `AirCircuit(characteristic, rows, trace_columns, public_inputs=0)` checks trace constraints. Use
    `add_transition(polynomial)` on adjacent row pairs without wrapping and `add_boundary(row, polynomial)` at the
    specified row. Transition trace rotations are 0 and 1; boundary and public queries have rotation 0. Use `"advice"`
    for column-major traces and `"instance"` for public scalars supplied once in declared order. Fixed columns are not supported.

    In Python, either circuit’s `is_satisfied(public, private)` checks the supplied assignment. Polynomials are lists of
    `(coefficient, [(query, exponent), ...])` terms with `query = (kind, column_index, signed_rotation)`; absolute
    PlonKish copy cells use `(kind, column_index, row_index)`. Indices are zero-based; values are interpreted modulo the field.
    `find_underconstrained_witnesses(public, *, max_work=1_000_000)` returns zero, one, or two canonical private assignments
    for that public input, meaning no witness, a unique witness, or nonuniqueness. The audit supports up to 64 private cells,
    checks returned assignments against the original constraints, and raises instead of classifying on exhaustion.

    Check intended wire, advice, or trace semantics separately. Neither satisfaction nor uniqueness on a supplied input
    proves conformance to a specification or any property of a cryptographic proof system.

    A linear code is the row space of a generator; encoding uses its canonical
    reduced row echelon form (RREF), and the syndrome tests membership. Reed–Solomon
    evaluates polynomials of degree less than $k$ at $n$ ordered distinct points; zero is allowed.
    The `contains` query tests a full-length field word without attempting correction:
    a zero syndrome is equivalent to membership, but malformed input is an error,
    not a negative membership result. Berlekamp–Massey derives a locator from
    syndrome moments, followed by root search, error magnitudes, and a codeword
    check. The distance is $n-k+1$ and the correction radius is $\lfloor(n-k)/2\rfloor$.
    A successful decode certifies the unique word in that radius, not what was
    transmitted when the actual error count exceeded it.

??? info "Python error handling, Rust APIs, and resource limits"

    Truth-table-to-ANF conversion, extension curves and their pairings, direct NTT plans, and extension-field Reed–Solomon are Rust-only. Python raises `ValueError` for domain validation and uncertifiable Reed–Solomon decodes, `RuntimeError` for exhausted lattice, Gröbner (including audit), or NTT search budgets, and `ZeroDivisionError` for inversion of extension-field zero.

    Explicitly ranged PlonKish row activation (`ActiveRows::Range`) is Rust-only; Python uses `None` or explicit row indices.

    Paths below are relative to [`symrs_crypto`](../../crates/cs/crypto/src/lib.rs).

    **Types & Methods**

    | Type | Constructors | Key Methods |
    | --- | --- | --- |
    | [`lattice::LatticeBasis`](../../crates/cs/crypto/src/lattice/mod.rs) | `LatticeBasis::new(rows)` | `.rows()`, `.rank()`, `.ambient_dimension()`, `.gram_schmidt()`, `.lll()`, `.lll_reduce(&options)`, `.is_lll_reduced(&delta)`, `.bkz(block_size)`, `.bkz_reduce(&options)`, `.nearest_plane(target)`, `.babai_nearest_plane(target)`, `.shortest_vector(max_nodes)`. |
    | `lattice::GramSchmidt` | Borrowed from `.gram_schmidt()` | `.orthogonal_rows()`, `.coefficients()`, `.squared_norms()`. |
    | `lattice::LatticeReduction` | Returned by LLL or BKZ | `.basis()`, `.transform()`, `.verify_lll(&original, &delta)`. |
    | `lattice::LatticePoint` | Returned by nearest plane or shortest vector | `.vector()`, `.coefficients()`. |
    | `lattice::LatticePreReduction`, `lattice::CvpMethod` | `Lll(options)` or `Bkz(options)`; `Enumeration` or `KannanEmbedding` | Configure `.exact_svp(&pre_reduction, max_nodes)` and `.exact_cvp(target, method, &pre_reduction, max_nodes)` on a `LatticeBasis`. |
    | `lattice::SvpCertificate`, `lattice::CvpCertificate` | Returned by `.exact_svp(...)` and `.exact_cvp(...)`, respectively | Both expose `.point()`; SVP exposes `.squared_norm()` and `.verify(&basis, max_nodes)`, CVP `.squared_distance()` and `.verify(&basis, target, max_nodes)`. |
    | `lattice::LllDelta` | `LllDelta::new(value)`, `LllDelta::default()` | `.value()`. |
    | `lattice::LllOptions` | `LllOptions::new(max_steps)`, `LllOptions::default()` | `.with_delta(delta)`. |
    | `lattice::BkzOptions` | `BkzOptions::new(block_size, max_nodes, lll)` | Explicit block, enumeration, and LLL budgets for `.bkz_reduce(&options)`. |
    | [`ext_field::FiniteExtField`](../../crates/cs/crypto/src/ext_field.rs) | `FiniteExtField::new(characteristic, coefficients)` | `.characteristic()`, `.degree()`, `.cardinality()`, `.contains(&element)`, `.element(coefficients)`, `.constant(value)`, `.one()`, `.zero()`. |
    | `ext_field::ExtFieldElem` | Returned by `.element(...)`, `.constant(...)`, `.one()`, or `.zero()` | `.coefficients()`, `.is_zero()`, `.as_prime_field()`, `.add(&other)`, `.sub(&other)`, `.neg()`, `.mul(&other)`, `.inverse()`, `.pow(&exponent)`, `.frobenius()`, `.trace()`, `.norm()`, `.minimal_polynomial()`. |
    | [`boolean_gb::BooleanPoly`](../../crates/cs/crypto/src/boolean_gb/mod.rs) | `BooleanPoly::from_monomials(variables, masks)`, `BooleanPoly::from_truth_table(variables, values)` | `.monomials()`, `.algebraic_degree()`, `.evaluate(mask)`. |
    | `boolean_gb::BooleanGroebnerBasis` | `BooleanGroebnerBasis::compute(variables, generators, limits)` | `.polynomials()`, `.is_unit()`, `.reduce(&polynomial, limits)`. |
    | `boolean_gb::FqPolynomial` | `FqPolynomial::new(field, variables, terms)` | `.field()`, `.variable_count()`, `.terms()`, `.evaluate(point)`. |
    | `boolean_gb::FqGroebnerBasis` | `FqGroebnerBasis::compute(field, variables, generators, limits)` | `.polynomials()`, `.is_unit()`, `.reduce(&polynomial, limits)`. |
    | `boolean_gb::GroebnerLimits` | `GroebnerLimits::new(max_work)` | Work budget for computing and reducing bases and for auditing constraints. |
    | [`cyclotomic::CyclotomicRing`](../../crates/cs/crypto/src/cyclotomic.rs) | `CyclotomicRing::new(dimension, modulus)` | `.polynomial(coefficients)`, `.ntt_plan(candidate_limit)`, `.ntt_plan_with_root(root)`. |
    | `cyclotomic::NegacyclicPolynomial` | Created by `.polynomial(...)`, or returned by multiplication or inverse NTT | `.coefficients()`, `.multiply_schoolbook(&other, product_limit)`. |
    | `cyclotomic::NttPlan` | Returned by `.ntt_plan(...)` or `.ntt_plan_with_root(...)` | `.primitive_root()`, `.forward(&polynomial)`, `.inverse(&spectrum)`, `.pointwise_product(&left, &right)`, `.multiply(&left, &right)`. |
    | `cyclotomic::NttSpectrum` | Returned by `.forward(...)` or `.pointwise_product(...)` | `.evaluations()`. |
    | [`ecc::PrimeCurve`](../../crates/cs/crypto/src/ecc/mod.rs) | `PrimeCurve::new(field, a, b)` | `.field()`, `.coefficients()`, `.identity()`, `.point(x, y)`, `.add(&p, &q)`, `.double(&p)`, `.negate(&p)`, `.scalar_mul(&p, &scalar)`, `.point_order(&p, bound)`, `.extend(field)`, `.weil_pairing(&p, &q, order)`, `.tate_pairing(&p, &q, order)`, `.velu_isogeny(kernel)`, `.division_polynomial(index)`. |
    | `ecc::PrimePoint` | Returned by `.point(...)`, `.identity()`, or a point operation | `.curve()`, `.coordinates()`, `.is_identity()`. |
    | `ecc::ExtensionCurve` | `ExtensionCurve::new(field, a, b)`; also returned by `.extend(field)` | `.field()`, `.coefficients()`, `.identity()`, `.point(x, y)`, `.embed_prime(&p)`, `.add(&p, &q)`, `.double(&p)`, `.negate(&p)`, `.scalar_mul(&p, &scalar)`, `.point_order(&p, bound)`, `.weil_pairing(&p, &q, order)`, `.tate_pairing(&p, &q, order)`. |
    | `ecc::ExtensionPoint` | Returned by `.point(...)`, `.identity()`, `.embed_prime(...)`, or a point operation | `.curve()`, `.coordinates()`, `.is_identity()`. |
    | `ecc::VeluIsogeny` | `VeluIsogeny::from_generator(&generator, order)`; also returned by `.velu_isogeny(kernel)` | `.source()`, `.target()`, `.kernel()`, `.degree()`, `.evaluate(&point)`. |
    | `ecc::DivisionPolynomial` | Returned by `.division_polynomial(index)` | `.x_polynomial()`, `.has_two_y_factor()`. |
    | [`zk::R1csSystem`](../../crates/cs/crypto/src/zk/mod.rs) | `R1csSystem::new(field, wire_count, constraints)` | `.field()`, `.wire_count()`, `.constraint_count()`, `.is_satisfied(witness)`, `.to_qap()`, `.find_underconstrained_witnesses(fixed, limits)`. |
    | `zk::R1csConstraint` | `R1csConstraint::new(left, right, output)` | Each form is a `zk::LinearForm`, a list of `(wire, coefficient)` pairs. |
    | `zk::WitnessMultiplicity` | Returned by `.find_underconstrained_witnesses(...)` | Match `NoWitness`, `Unique { witness }`, or `Underconstrained { first, second }`. |
    | `zk::Qap` | `Qap::from_r1cs(&system)`; also returned by `.to_qap()` | `.vanishing()`, `.wire_polynomials(wire)`, `.witness_polynomials(witness)`, `.witness_quotient(witness)`. |
    | `zk::QapPolynomials` | Returned by `.wire_polynomials(...)` or `.witness_polynomials(...)` | `.left()`, `.right()`, `.output()`. |
    | [`zk::PlonkishCircuit`](../../crates/cs/crypto/src/zk/table/mod.rs) | `PlonkishCircuit::new(field, rows, advice_columns, fixed_columns, instance_columns)` | `.add_gate(rows, polynomial)`, `.add_copy(left, right)`, `.add_lookup(rows, query, table)`, `.is_satisfied(public, private)`, `.find_underconstrained_witnesses(public, limits)`. Uses `zk::ActiveRows`, `zk::TableCell`, and `zk::TablePolynomial`. |
    | `zk::AirCircuit` | `AirCircuit::new(field, rows, trace_columns, public_inputs)` | `.add_transition(polynomial)`, `.add_boundary(row, polynomial)`, `.is_satisfied(public, private)`, `.find_underconstrained_witnesses(public, limits)`. Both table audits return `WitnessMultiplicity` on success. |
    | [`coding::LinearCode`](../../crates/cs/crypto/src/coding/linear.rs) | `LinearCode::from_generator(field, length, generator)` | `.field()`, `.length()`, `.dimension()`, `.generator_rref()`, `.pivot_columns()`, `.parity_check()`, `.dual()`, `.encode(message)`, `.syndrome(word)`, `.minimum_distance(budget)`. |
    | `coding::DistanceBudget` | `DistanceBudget::new(max_codewords)` | Exhaustive search budget for `.minimum_distance(...)`. |
    | [`coding::ReedSolomonCode<F>`](../../crates/cs/crypto/src/coding/reed_solomon.rs) | `ReedSolomonCode::new(field, dimension, points)` | `.field()`, `.length()`, `.dimension()`, `.evaluation_points()`, `.minimum_distance()`, `.correction_radius()`, `.encode(coefficients)`, `.encode_systematic(message)`, `.syndrome(word)`, `.contains(word)`, `.decode(received)`, `.verify_correction(received, &certificate)`. |
    | `coding::ReedSolomonField` | Implemented by `PrimeField` and `FiniteExtField` | The associated `Symbol` type is `u64` or `ExtFieldElem`, respectively. |
    | `coding::ReedSolomonDecoding<S>` | Returned by `.decode(received)` | `.codeword()`, `.corrections()`. |
    | `coding::SymbolCorrection<S>` | Borrowed from `.corrections()` | `.position()`, `.magnitude()`. |

    **Free Functions**

    | Function | Module & Purpose |
    | --- | --- |
    | `velu_isogeny(&source, kernel)` | `ecc` — verify a prime-field subgroup and construct the quotient isogeny. |
    | `vanishing_polynomial(field, domain)` | `zk` — compute the monic product of the linear factors for the domain. |

    - BKZ blocks range from 2 through the rank; `BkzOptions::new` takes nonzero node and LLL budgets. `verify_lll` does not verify BKZ optimality.
    - [`symrs_algebra::PrimeField`](../../crates/algebra/src/lib.rs) accepts primes up to `u64::MAX / 2`; extension degrees are 1–128 and exponents at most 8,192 bits.
    - Cyclotomic dimensions are capped at $2^{20}$; bound the root search or use `CyclotomicRing::ntt_plan_with_root`.
    - `GroebnerLimits::new` bounds algebraic work. Bases and audits allow at most 64 variables, free wires, or private cells, respectively. For R1CS, fix each audit input once, omitting wire zero. Table-audit work includes lowering and witness checks; it is not a time or memory limit.
    - `to_qap()` interpolates at $0,\ldots,m-1$ and needs at most `min(p, 256)` rows; Rust’s `witness_quotient` returns `Ok(None)` for a well-formed unsatisfying witness.
    - Base-change with `PrimeCurve::extend`, then `ExtensionCurve::embed_prime`. Scalar multiplication caps inputs at 8,192 bits; Vélu caps kernel order at 256.
    - `LinearCode` caps length and generator rows at 1,024; `minimum_distance` may exhaust its budget. `ReedSolomonCode` caps length at 4,096 on either field type.

### Verification, benchmarks, and demos

- Rust: `cargo test -p symrs-crypto`. See [LLL/BKZ certificates](../../crates/cs/crypto/src/lattice/tests.rs), [NTT vs. schoolbook](../../crates/cs/crypto/src/cyclotomic.rs),
  [pairing and Vélu fixtures](../../crates/cs/crypto/src/ecc/mod.rs), [audit enumeration and QAP divisibility](../../crates/cs/crypto/src/zk/tests.rs),
  and the [small-code nearest-codeword oracle](../../crates/cs/crypto/src/coding/reed_solomon.rs).
  See also [exact lattice optimality and replay](../../crates/cs/crypto/src/lattice/tests.rs#L421) and
  [PlonKish/AIR table audits](../../crates/cs/crypto/src/zk/table/mod.rs).
- Python: `python -m pytest python/tests/test_crypto.py` checks the [bound APIs](../../python/tests/test_crypto.py), including validation and budgets.
  [Exact lattice and table bindings](../../python/tests/test_dom_verify_crypto.py) have additional tests.
- Demo: [Algebra, geometry, and crypto](../../demos/algebra_geometry_crypto.py#L110) covers lattices, fields, NTT, Vélu, R1CS, and Reed–Solomon.
  No dedicated benchmark target is declared in the crate’s [manifest](../../crates/cs/crypto/Cargo.toml).

[Documentation Index](../index.md)