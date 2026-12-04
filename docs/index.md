# Exact mathematics, from symbols to numbers

SymRS is a Python computer algebra system with a 32-crate Rust engine for exact symbolic computation. Build and transform expressions, eliminate quantifiers over integers and reals, solve domain physics and engineering models, or scale across Rayon and MPI clusters.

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

    Exact normal forms, Gröbner bases, CAD/QE, approximation, symplectic and gauge geometry, FEEC, Markov chains, and stochastic calculus.

-   **[Algebraic Number Theory](math/ant.md)**

    Factor ideals, lift $p$-adic roots, construct splitting fields, and compute elliptic curve and modular form invariants.

-   **[Algebraic Topology](math/topology.md)**

    Compute integral torsion, cup products, persistence barcodes, fundamental groups, and derived functors.

-   **[Compute & HPC](compute/compiled_evaluation.md)**

    Compiled SIMD/C99/Rust evaluation, sparse AD & optimal control, distributed Rayon/TCP/MPI workloads, and solver interop.

-   **[Physics](physics/hep.md)**

    HEP scattering, loop IBP and positive geometry, general relativity, quantum info, string/CFT, condensed matter, gravity/BHPT, QFT, statmech, continuum, and AMO/optics.

-   **[CS, Logic & Verification](cs/logic.md)**

    Presburger/ACF QE, Craig interpolation, first-order proofs, temporal model checking, automata, SMT-NRA, matroids, interactive proofs, cryptography, and ML theory.

-   **[Engineering & Bioscience](engineering/control.md)**

    Multibody mechanics & DAEs, linear/nonlinear control, DSP, analog circuits, chemical reaction networks, and mathematical biology.

-   **[API Reference](reference/index.md)**

    Look up Python modules, signatures, and individual class methods.

-   **[Benchmarks & Soundness](BENCHMARKS.md)**

    Reproducible SymPy/NumPy/Cargo timings and external oracle audits against Z3 and FLINT.

</div>
