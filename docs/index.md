# Exact mathematics, from symbols to numbers

SymRS is a Python computer algebra system backed by a 31-crate Rust engine (plus standalone `abi3` Python bindings) for exact symbolic computation. Build and transform expressions, differentiate symbolic-dimension tensor contractions, check physical dimensions and restore natural units, eliminate quantifiers over integers and reals, export Lean 4 proof witnesses, compile staged HPC/FEM/DAE kernels, or scale across Rayon and MPI clusters.

[Start the tutorial](tutorial/index.md){ .md-button .md-button--primary } [Browse the API](reference/index.md){ .md-button }

## Installation

Install a prebuilt `abi3` wheel (Python ≥ 3.9, no Rust toolchain required) from [GitHub Releases](https://github.com/juliandzzz/symrs/releases) (`pip install symrs-*.whl`), or build from source with a Rust toolchain using one of the commands below (plain `pip install symrs` on PyPI points to a different project):

```bash
pip install git+https://github.com/juliandzzz/symrs.git
uv add git+https://github.com/juliandzzz/symrs.git
maturin develop --release
```

## Quickstart

Differentiate and integrate exactly, solve a polynomial, then ask whether it is possible for a positive real number to have square 2. Finally, reuse the same symbolic expression as a numerical function.

```python
from symrs import Eq, diff, exists, integrate, pi, sin, solve
from symrs.abc import x

expr = sin(x) + x**2
print(diff(expr, x))                          # 2*x + cos(x)
print(integrate(sin(x), (x, 0, pi)))          # 2
print(*(solution[x] for solution in solve(x**2 - 4, x)))  # -2 2

condition = Eq(x**2, 2) & (x > 0)
print(exists(x, condition).eliminate_quantifiers().decide().is_true)  # True
evaluate = expr.compile([x])
print(evaluate({"x": 0.0}))                   # 0.0
```

## Find your next step

<div class="grid cards" markdown>

-   **[Tutorial](tutorial/index.md)**

    Learn by example, from your first symbolic expression to equations and compiled evaluation.

-   **[Mathematics](math/symbolic_core.md)**

    Check [physical dimensions and natural units](math/units.md), differentiate [symbolic tensor contractions](math/tensor_ir.md), or explore exact normal forms, Gröbner bases, CAD/QE, [certified integration](math/calculus.md), geometry, and stochastic calculus.

-   **[Algebraic Number Theory](math/ant.md)**

    Factor ideals, lift $p$-adic roots, construct class and splitting fields, solve Thue/$S$-unit equations, and compute elliptic curves, Kedlaya zeta functions, and modular symbols.

-   **[Algebraic Topology](math/topology.md)**

    Compute integral torsion, cup products, persistence barcodes, fundamental groups, derived functors, knot polynomials, Khovanov homology, Steenrod algebra, and Adams Ext.

-   **[Compute & HPC](compute/compiled_evaluation.md)**

    Compiled SIMD/C99/Rust evaluation, Scaly Dual-IR staged OCP kernels & weak-form FEM assembly, certified ball arithmetic & radii-polynomial proofs, sparse AD, stateful `SYMS` binary framing, distributed Rayon/TCP/MPI workloads, and Lean 4/solver interop.

-   **[Physics](physics/hep.md)**

    HEP scattering, BPHZ renormalization, loop IBP/elliptic PF & positive geometry, general relativity, quantum info, string/CFT, condensed matter, gravity/BHPT, QFT, statmech & chemical thermodynamics, continuum, and AMO/quantum chemistry/optics.

-   **[CS, Logic & Verification](cs/logic.md)**

    Presburger/ACF QE, Craig interpolation, virtual substitution, proof certificates (Lean 4/Coq/Isabelle), SMT-NRA, automata, matroids, [tensor spectral bounds](cs/tcs.md#certify-asymptotic-tensor-spectral-bounds), cryptography, and [exact matrix calculus and ML theory](cs/ml.md).

-   **[Engineering & Bioscience](engineering/control.md)**

    Multibody mechanics, Pantelides index-3→1 DAE reduction & branchless `SO(3)`/`SE(3)` Lie-group tangent codegen, linear/nonlinear control, DSP, analog circuits, chemical reaction networks (ACR/bifurcation/QSSA/stoichiometry), and mathematical biology & quantitative pharmacology (PK/PD/TMDD).

-   **[API Reference](reference/index.md)**

    Look up Python modules, signatures, and individual class methods.

-   **[Benchmarks & Soundness](BENCHMARKS.md)**

    Python and Rust timings, reproducible solver checks, and historical Z3 and FLINT audits.

-   **[Algorithmic Roadmap](architecture/ROADMAP.md)**

    Principled post-v0.1.0 engineering plan (general theorems over brittle rule tables): TTN/DPccp contraction, row-local $L^2$ LLL, Sparse FGLM, sparse-interpolated matrices, and certified frontier hybrids.

</div>
