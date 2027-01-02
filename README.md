# SymRS (`symrs`)

MITNC-1.0-licensed computer algebra for Rust and Python — pairing packed modular polynomial kernels, certified integration, exact real/algebraic solvers, symbolic-dimension tensor AD, static dimensional analysis, staged HPC codegen, and Lean 4 proof witnesses on one shared DAG.

**Status:** `v0.1.0` (pre-1.0 beta; APIs may change before 1.0) · **License:** [MITNC-1.0](LICENSE) · **Python:** `>= 3.9` (zero runtime dependencies) · **Rust:** Edition 2024 (`rustc >= 1.88`)

> **Package-name warning:** `symrs` on PyPI and `symrs` on crates.io are unrelated third-party packages. Do not run `pip install symrs` or `cargo add symrs` — install Python wheels from [GitHub Releases](https://github.com/juliandzzz/symrs/releases) or depend on this repository via git.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/benchmarks-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/readme/benchmarks-light.svg">
  <img alt="SymRS vs. SymPy median wall-clock speedup across single-expression, Rayon batch, and per-point Python FFI loop workloads" src="docs/assets/readme/benchmarks-light.svg" width="100%">
</picture>

*Median speedups vs. SymPy (20×–943× on single-expression and Rayon batch workloads; 0.69× on per-point Python `eval_f64` loops due to FFI overhead; 5 release runs, Python 3.12, SymPy 1.14) via [`scripts/bench_sympy_vs_symrs.py`](scripts/bench_sympy_vs_symrs.py). Full timings and Rust `cargo bench` suites live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).*

## The Gap SymRS Fills

If you do symbolic math in Python or Rust today, you usually hit one of two walls: pure-Python engines like **SymPy** are slow under the GIL and lack built-in exact solvers like Lazard CAD, while multi-GB GPL stacks or proprietary suites are hard to embed cleanly into lightweight Rust binaries or zero-dependency Python apps. SymRS targets that middle ground.

### 1. Where SymPy is slow—offload bottlenecks without rewriting your code

Single-threaded Python stalls on multivariate polynomial algebra, integration batches, and multi-point numerical sweeps. SymRS backs a SymPy-like Python API with packed 64-bit modular polynomial kernels, [certified integration and explicit Risch decisions](docs/math/calculus.md), GIL-free Rayon batches, and optional AOT C99 evaluation—and converts SymPy expressions in both directions (`from_sympy` / `to_sympy`) so you can accelerate only the slow step.

```python
from symrs import batch_integrate, exp, risch, sin, symbols

x, y = symbols("x y")
# A proof of non-elementarity still allows a special-function primitive.
gaussian = exp(-x**2)
assert risch(gaussian, x).status == "non_elementary"
assert risch(gaussian, x, special=True).status == "special"

# Batch decisions include special functions and preserve input order.
batch = batch_integrate([x**k * exp(x) for k in range(1, 5)], x)
primitive = batch[1].antiderivative
if primitive is not None:
    print(primitive.expand())

# Compile once, evaluate across points in Rust without per-point Python overhead
prog = (x**2 + sin(y)).compile([x, y])
print(prog.eval_batch([[0.0, 2.0], [0.0, 0.0]]))  # columns: xs=[0.0, 2.0], ys=[0.0, 0.0]
```

```text
-2*x*exp(x) + 2*exp(x) + x^2*exp(x)
[0.0, 4.0]
```

Already have SymPy code? Wrap just the bottleneck: `sr.to_sympy(sr.integrate(sr.from_sympy(expr), x))`.

### 2. Exact solvers, safety guards, algebraic presentation & Lean 4 proofs

`sympy.simplify((x**2 - 1) / (x - 1))` returns `x + 1` without recording the excluded point `x = 1`. SymRS keeps that restriction as a `where nonzero(...)` guard, computes exact parametric minimal polynomials and general $n$-th-root rationalizations (`radsimp`), evaluates constructible Gauss-period angles (`cos(pi/12)`, `cos(pi/15)`, `cos(pi/17)`) without lookup tables, and decides closed real formulas with certified `RootOf` witnesses or Lean 4-replayed `ProofWitness` certificates ([`symrs.verify`](docs/cs/verification.md)).

```python
from symrs import Eq, Q, exists, minimal_polynomial, radsimp, simplify, sqrt, symbols

a, b, x, y = symbols("a b x y")
print(simplify((x**2 - 1) / (x - 1)))
print(minimal_polynomial(sqrt(a) + sqrt(b), x))
print(radsimp(a / (x + b ** Q(1, 3))))
print(exists(x, Eq(x**2, 2) & (x > 0)).decide())
```

```text
1 + x where nonzero(-1 + x)
-2*a*b - 2*a*x^2 - 2*b*x^2 + a^2 + b^2 + x^4
a*(-x*b^(1/3) + x^2 + (b^(1/3))^2)*(b + x^3)^-1 where nonzero(b + x^3) and nonzero(x + b^(1/3)) and symrs::math::real_rational_power_domain(b, 1/3)
RealDecision(True, witness={"x": RootOf(-2 + x^2, (5/8, 47/32))})
```

<img alt="Circle and parabola with CAD projection points and a certified witness inside the disk above the parabola" src="docs/assets/figures/real_geometry.svg" width="540">

*The [figure generator](docs/scripts/generate_domain_figures.py) uses `symrs` to compute the projection points and a certified witness inside the disk and above the parabola.*

To check the solvers, run the [47-problem offline SMT-LIB test](crates/cs/verify/tests/smtlib_qfnra_corpus.rs), the [Z3 verifier](scripts/verify_z3_qfnra.py), or the [SymPy differential checks](scripts/diff_sympy_vs_symrs.py). The [verification ledger](docs/BENCHMARKS.md#part-iii-external-industrial-oracle-audits-soundness-verification) lists Rust regressions separately from historical Z3 and FLINT sweeps whose drivers are not in the repository.

### 3. Symbolic-dimension tensor AD, static units & notebook-safe ergonomics

Differentiate arbitrary-shape Einstein contractions (`symrs.tensor_ir`) before fixing `(m, n, k)`, infer physical dimensions or restore natural-unit constants (`symrs.units`) at zero overhead on scalar `Expr`, and inspect giant DAGs in Jupyter without freezing the browser (`init_printing` bounds `_repr_latex_`/`_repr_html_`/`__repr__` so a 50-layer shared DAG renders in `< 0.2 ms`), paired with `Q(1, 2)`, `with symrs.timeout(...)`, `with symrs.assuming(...)`, and GIL-free `Ctrl+C` cancellation.

```python
from symrs import S, pi, symbols, units as u
from symrs.tensor_ir import DimExpr, TensorBindings, TensorExpr

# Buckingham Pi & natural-unit restoration (zero overhead on ordinary Expr)
base = u.Dimension.base
L, M, T, Th = base(u.BaseDimension.Length), base(u.BaseDimension.Mass), base(u.BaseDimension.Time), base(u.BaseDimension.Temperature)
rho, v, ell, mu = symbols("rho v L mu")
(reynolds,) = u.buckingham_pi([(rho, M / L**3), (v, L / T), (ell, L), (mu, M / (L * T))])
t_h = u.restore_natural_units(1 / (8 * pi * S("M")), Th, u.DimensionEnv({"M": M}), ["hbar", "c", "G", "k_B"])

# Dimension-free matrix/tensor AD: grad_P logdet(P) = P^(-T)
n = DimExpr("n")
P = TensorExpr.variable("P", [n, n])
grad = P.logdet().gradient(P)
env = TensorBindings({"n": 2}); env.bind_matrix(P, [[5, 11], [11, 25]])
assert env.matrix(grad) == env.matrix(P.inverse().transpose())
```

### 4. Embeddable MITNC-1.0 core—31 integrated domain crates on one DAG

SageMath pulls in a multi-GB GPLv3 stack and Mathematica is proprietary. SymRS is licensed under **MITNC-1.0** (see the [license](LICENSE) for its exclusions and redistribution terms), links into Rust binaries or zero-dependency Python apps, and builds lazy-loaded domain packages directly on top of the same expression DAG, CAD/F4 solvers, Scaly Dual-IR staged HPC/FEM compiler, Pantelides index-3→1 DAE & branchless `SO(3)`/`SE(3)` codegen, differential algebra (`rifsimp`/Rosenfeld–Gröbner/Moser), multi-tensor `meld`/SeQuant v2, and stateful `SYMS` Rayon/MPI runtime (see [docs/README.md](docs/README.md) for the full domain catalog).

![Multi-loop Feynman topologies and Laporta IBP reduction scaling comparing direct rational arithmetic against Rayon modular Zp64](docs/assets/figures/hep.svg)

*The [figure generator](docs/scripts/generate_domain_figures.py) compares direct and modular `Zp64` Laporta reduction via [`symrs.hep`](docs/physics/hep.md), including system generation. The Rust benchmarks for [fixed kinematics](benches/ibp_reduction.rs) and the [multiscale box](benches/graph_ibp.rs) time reduction alone.*

```rust
use symrs::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let x = sym("x");
    let f = (&x + 1) * (&x - 1);              // borrow &x to reuse the expression
    assert_eq!(f.expand()?.diff("x")?, 2 * &x);
    assert_eq!(sin(pi()).simplify()?, int(0));

    let guarded_zero = x.div(&x)? - 1;        // simplifies to 0 while retaining x != 0
    assert!(guarded_zero.is_zero() && !guarded_zero.domain_conditions().is_empty());
    Ok(())
}
```

## Install

### Python (`symrs`)

Prebuilt `abi3` wheels (Python `>= 3.9`, no Rust toolchain required) are published on [GitHub Releases](https://github.com/juliandzzz/symrs/releases) for Linux (`x86_64`, `aarch64`), macOS (`arm64`, `x86_64`), and Windows (`x64`):

```sh
# Do NOT run 'pip install symrs' — PyPI's 'symrs' is an unrelated package.
# Example (Linux x86_64, v0.1.0):
pip install https://github.com/juliandzzz/symrs/releases/download/v0.1.0/symrs-0.1.0-cp39-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.whl

# Example (macOS Apple Silicon, v0.1.0):
pip install https://github.com/juliandzzz/symrs/releases/download/v0.1.0/symrs-0.1.0-cp39-abi3-macosx_11_0_arm64.whl
```

For other platforms (e.g. Windows ARM64) or source builds, install from git (requires Rust `>= 1.88`):

```sh
pip install git+https://github.com/juliandzzz/symrs.git

# Or editable release build inside a local clone (requires maturin):
maturin develop --release
```

### Rust (`symrs`)

```toml
[dependencies]
# Do NOT use crates.io 'symrs' — that is an unrelated SymEngine wrapper.
symrs = { git = "https://github.com/juliandzzz/symrs" }
```

An optional OpenMPI / MPICH backend (`--features mpi`, zero `libmpi` dependency in default builds) is documented in [crates/compute/distributed/README.md](crates/compute/distributed/README.md).

## SymRS vs. Alternatives

| System | License & Install | Where It Wins | Tradeoffs vs. SymRS |
| :--- | :--- | :--- | :--- |
| **SymRS** | MITNC-1.0; GitHub Releases `.whl` or git build (Rust `>= 1.88`) | Compiled Rust + GIL-free Rayon/MPI, exact CAD/F4/Lean 4 proofs, certified integration & domain guards, symbolic-dimension tensor AD, static units, Scaly Dual-IR/FEM/DAE, budgeted Jupyter display, MITNC-1.0, zero Python deps | Pre-1.0 (`v0.1.0`), not on PyPI/crates.io yet, small community, slower on per-point Python scalar loops (`0.69×`) |
| **SymPy** | BSD-3; `pip install sympy` (pure Python) | Huge ecosystem, stable API, easy to inspect or extend in Python | Slow single-threaded Python execution; lacks built-in Lazard CAD/QE, F4 Gröbner, and automatic domain guards |
| **SageMath** | GPLv3; multi-GB distribution (FLINT, Singular, Maxima, GAP) | Broadest open-source pure-math library coverage and research community | GPL copyleft, multi-GB install, awkward to embed in lightweight Python apps or Rust binaries |
| **Mathematica** | Proprietary | Desktop notebook UI, built-in curated data, broad special-function coverage | Closed-source, commercial license, not embeddable in open-source Rust/Python apps |

## When NOT to Use SymRS

- You require `pip install` from PyPI or `cargo add` from crates.io: both registry names belong to unrelated projects, so installation requires a GitHub Release wheel or a git build.
- You need a stabilized `1.0+` API or a large third-party plugin ecosystem: SymRS is `v0.1.0` (pre-1.0 beta) and domain APIs can still change; SymPy or SageMath is a safer default for long-term stability.
- Your bottleneck is a Python-side per-point scalar loop or pure numerical array math: calling `eval_f64` per point pays PyO3 FFI overhead (`0.69×` vs SymPy `lambdify`); use `eval_batch` / `NativeEvaluator` for compiled symbolic sweeps, or NumPy/SciPy/JAX for purely numerical work.
- You want a standalone desktop notebook app or built-in real-world knowledgebase: SymRS is a library (it supports JupyterLab rich LaTeX/HTML/SVG display via `symrs.init_printing()`, not a dedicated desktop frontend).

## Documentation & Resources

| Need | Entry Point |
| :--- | :--- |
| Online docs & Python API reference | [juliandzzz.github.io/symrs](https://juliandzzz.github.io/symrs/) |
| Python tutorial & Jupyter rich display | [docs/tutorial/index.md](docs/tutorial/index.md) · [docs/tutorial/jupyter.md](docs/tutorial/jupyter.md) |
| Physical dimensions & symbolic tensor AD | [Units and natural constants](docs/math/units.md) · [Tensor contractions and differentiation](docs/math/tensor_ir.md) |
| All 45 domain guides, crate READMEs & runnable demos | [docs/README.md](docs/README.md) |
| Benchmarks, reproducible solver checks & historical audits | [docs/BENCHMARKS.md](docs/BENCHMARKS.md) |
| AI coding-agent skill (SymPy-to-`symrs` reference) | [skills/symrs/SKILL.md](skills/symrs/SKILL.md) |
| Architecture, contributor & agent rules | [ARCHITECTURE.md](ARCHITECTURE.md) · [AGENTS.md](AGENTS.md) |
| Post-v0.1.0 algorithmic roadmap | [docs/architecture/ROADMAP.md](docs/architecture/ROADMAP.md) |
| Releases & issue tracker | [GitHub Releases](https://github.com/juliandzzz/symrs/releases) · [GitHub Issues](https://github.com/juliandzzz/symrs/issues) |

## License

MIT + NO CLAUDE License (`MITNC-1.0`). See [LICENSE](LICENSE).
