# Lie Algebras

Roots and weights describe how a Lie algebra and its representations are built. SymRS computes these data exactly, then uses them to split tensor products or restrict a representation to a specified subalgebra.

## Quick Start

For $A_2=\mathfrak{sl}_3$, the first fundamental representation is three-dimensional. Its three weight labels are the vertices of the triangle in the figure.

```pycon
>>> from symrs.lie import Irrep, SimpleLieAlgebra
>>> algebra = SimpleLieAlgebra("A2")
>>> defining = Irrep.fundamental(algebra, 0)
>>> defining.dimension
3
>>> sorted(defining.weight_multiplicities())
[(-1, 1), (0, -1), (1, 0)]
```


$$
A_2=\mathfrak{sl}_3,\qquad \dim V_{(1,0)}=3,\qquad \operatorname{wt}(V_{(1,0)})=\{(-1,1),(0,-1),(1,0)\}.
$$

![The A2 root hexagon and the weights of the defining representation](../assets/figures/lie_algebras.svg){ .domain-figure }

## Core Workflows

### Read the roots in two coordinate systems

A root can be written as a sum of simple roots or by its Dynkin labels in the fundamental-weight basis. The Cartan matrix converts the former column vector into the latter.

```pycon
>>> roots = sorted((tuple(root.simple_coordinates), tuple(root.dynkin_labels))
...                for root in algebra.positive_roots)
>>> roots
[((0, 1), (-1, 2)), ((1, 0), (2, -1)), ((1, 1), (1, 1))]
```

$$
\Phi^+=\{\alpha_1,\alpha_2,\alpha_1+\alpha_2\},\qquad A=\begin{pmatrix}2&-1\\-1&2\end{pmatrix}.
$$

### Split a tensor product into irreducibles

The adjoint representation of $A_2$ has dimension eight. Its tensor square contains two copies of the adjoint, and two different ten-dimensional representations distinguished by their highest weights.

```pycon
>>> adjoint = Irrep.adjoint(algebra)
>>> summands = adjoint.tensor_product(adjoint)
>>> [(tuple(rep.highest_weight), count) for rep, count in summands]
[((0, 0), 1), ((0, 3), 1), ((1, 1), 2), ((2, 2), 1), ((3, 0), 1)]
>>> sum(rep.dimension * count for rep, count in summands)
64
```

$$
V_{(1,1)}\otimes V_{(1,1)}\cong V_{(0,0)}\oplus V_{(0,3)}\oplus 2V_{(1,1)}\oplus V_{(2,2)}\oplus V_{(3,0)}.
$$

### Restrict a representation and retain charges

In the standard regular embedding of the semisimple factors of the Standard Model in $\mathfrak{su}(5)$, the defining representation splits into a doublet and a triplet. Keep the integer central charge in the output: restriction to just the semisimple factors loses it.

```pycon
>>> from symrs.lie import RegularEmbedding
>>> embedding = RegularEmbedding.su5_to_sm()
>>> five = Irrep.fundamental(embedding.source, 0)
>>> branches = five.branch(embedding)
>>> sorted((part.dimension, part.charges[0], part.multiplicity) for part in branches)
[(2, -3, 1), (3, 2, 1)]
```

$$
\mathbf{5}\longmapsto (\mathbf{1},\mathbf{2})_{-3}\oplus(\mathbf{3},\mathbf{1})_{2}.
$$

<a id="python-api"></a>

## API at a Glance

| `symrs.lie` entry point | Use it to… |
| --- | --- |
| `SimpleLieAlgebra`, `Root` | Read a Cartan matrix, roots, and Dynkin labels. |
| `Irrep`, `.fundamental()`, `.adjoint()` | Specify an irreducible representation. |
| `Irrep.dimension`, `.casimir`, `.dynkin_index`, `.weight_multiplicities()` | Read exact invariants and weights. |
| `Irrep.tensor_product(other)`, `tensor_product(left, right)` | Decompose a product into irreducibles and multiplicities. |
| `RegularEmbedding`, `Irrep.branch(embedding)`, `branching_rule(irrep, embedding)`, `Branch` | Restrict to a regular subalgebra and retain charges and multiplicities. |

## Guarantees, Internals & Verification

??? info "Mathematical contracts and limits"

    - **Root data.** The complex simple types are $A_n$ ($n \ge 1$), $B_n,C_n$
      ($n \ge 2$), $D_n$ ($n \ge 4$), $G_2$, $F_4$, and $E_6,E_7,E_8$, with a
      rank cap of 32. The Cartan entry $A_{ij}=\langle\alpha_i^\vee,\alpha_j\rangle$
      is row $i$, column $j$. `Root.simple_coordinates` uses the simple-root
      basis; applying $A$ gives `Root.dynkin_labels` in the fundamental-weight
      basis. Rust exposes diagram edges `(i, j, bond_count)` with `i < j`,
      simple reflections, and Weyl orbits, not a list of group elements.
      Dynkin node indices start at zero.
    - **Irreducible characters.** A highest weight has one nonnegative `u32`
      Dynkin label per node; other weights can have negative labels. Weyl’s
      dimension formula and Freudenthal’s recurrence are exact. The character
      rejects nonpositive or nonintegral multiplicities and checks their sum
      against the Weyl dimension. Long roots have squared length 2: the Casimir
      is $(\lambda,\lambda+2\rho)$ and the trace index is $C_2(\lambda)\dim V_\lambda/\dim\mathfrak{g}$.
    - **Tensor products and restrictions.** Tensor decomposition shifts weights
      by the other highest weight plus $\rho$, folds with Weyl reflection
      signs, and drops terms on chamber walls. Inputs must have the same Lie
      type. Regular branching projects the source character, subtracts target
      characters, and retains central charges. In a custom projection, use
      target simple-coroot rows in factor and node order, then independent
      charge rows that vanish on the target roots. The constructor checks the
      Cartan blocks and the simple subsystem; this is not arbitrary branching.
      Both decompositions check total dimension. A branch’s dimension counts
      **one copy**, before its multiplicity.
    - **Bounds.** Python uses the default Rust budget of 100,000 distinct
      weights and 10,000,000 counted steps for character operations. Rust
      accepts `LieLimits::new(max_weights, max_steps)` for these operations
      and for `weyl_orbit`; a decomposition shares its step budget across
      nested character computations. Limit exhaustion and coordinate overflow
      return errors rather than partial decompositions.

??? info "Python and Rust entry points"

    Use [`symrs.lie`](../../python/symrs/lie.py) in Python. Import Rust types through [`symrs::math::lie`](../../crates/symrs/src/math/structures/algebras/lie/mod.rs); `tensor_product(&left, &right, limits)` accepts an explicit work budget.

    | Type | Constructors | Key Methods |
    | --- | --- | --- |
    | [`SimpleLieType`](../../crates/symrs/src/math/structures/algebras/lie/root_system.rs) | `A(rank)`, `B(rank)`, `C(rank)`, `D(rank)`, `G2`, `F4`, `E6`, `E7`, `E8` | `.rank()`, `.validate()`. |
    | `SimpleLieAlgebra` | `new(kind)` | `.kind()`, `.rank()`, `.cartan_matrix()`, `.inverse_cartan_matrix()`, `.symmetrizer()`, `.dynkin_adjacencies()`, `.coxeter_number()`, `.dual_coxeter_number()`, `.dimension()`, `.positive_roots()`, `.negative_roots()`, `.highest_root()`, `.weyl_vector()`, `.simple_reflection(weight, node)`, `.inner_product(left, right)`, `.killing_inner_product(left, right)`, `.weyl_orbit(weight, limits)`. |
    | `Root` | Returned from `SimpleLieAlgebra` | `.simple_coordinates()`, `.dynkin_labels()`, `.height()`. |
    | [`Irrep`](../../crates/symrs/src/math/structures/algebras/lie/representation.rs) | `new(&algebra, highest_weight)`, `fundamental(&algebra, node)`, `adjoint(&algebra)` | `.algebra()`, `.highest_weight()`, `.dimension()`, `.quadratic_casimir()`, `.dynkin_index()`, `.weight_system(limits)` (returns `WeightSystem`), `.tensor_product(&other)`, `.branch(&embedding)` (both use default limits). |
    | `RegularEmbedding` | `from_projection(&source, factor_types, projection)`, `su5_to_sm()`, `so10_to_su5()`, `e6_to_so10()` | `.source()`, `.projection_matrix()`, `.project_weight(weight)`, `.branch(&irrep, limits)`. |
    | `Branch` | Returned by branching | `.factors()`, `.charges()`, `.multiplicity()`, `.dimension()`. |
    | `LieLimits` | `new(max_weights, max_steps)`, `default()` | Supply an explicit budget to orbit, character, and decomposition operations that accept it. |

??? info "Rust examples"

    Compute the Weyl orbit of the highest root of $E_8$ without enumerating the
    Weyl group, then branch and tensor the defining representation of $\mathfrak{su}(5)$:

    ```rust
    use symrs::math::lie::{
        Irrep, LieError, LieLimits, RegularEmbedding, SimpleLieAlgebra, SimpleLieType,
    };

    fn main() -> Result<(), LieError> {
        let algebra = SimpleLieAlgebra::new(SimpleLieType::E8)?;
        let root = algebra.highest_root().dynkin_labels();
        let orbit = algebra.weyl_orbit(root, LieLimits::default())?;
        assert_eq!(orbit.len(), 240);

        let embedding = RegularEmbedding::su5_to_sm();
        let five = Irrep::fundamental(embedding.source(), 0)?;
        assert_eq!(five.branch(&embedding)?.len(), 2);
        assert_eq!(five.tensor_product(&five)?.len(), 2);
        Ok(())
    }
    ```

??? info "Tests, benchmarks, and demos"

    - The [Rust Lie tests](../../crates/symrs/src/math/structures/algebras/lie/tests.rs) check adjoint root multiplicities, Weyl orbits, known decompositions and charges. The [Python Lie and Clifford tests](../../python/tests/test_lie_clifford.py) check exact character and branching fixtures as well as input rejection.
    - Run `.venv/bin/python demos/algebra_geometry_crypto.py` for the [Lie examples](../../demos/algebra_geometry_crypto.py#L67-L77), including the $A_2$ adjoint square, $E_8$ root counts and $D_5$ spinor branching.
    - The suites use mathematical identities and known exact cases. There is no separate external-oracle audit or dedicated Cargo benchmark for Lie algebras; [`eval_streaming`](../../crates/symrs/benches/eval_streaming.rs) measures expression evaluation instead.

[Documentation Index](../README.md)
