# SymRS (`symrs`)

MITNC-1.0-licensed Rust + Python CAS: faster than SymPy, with CAD/RUBI/domain packages and none of Symbolica's commercial restrictions.

**Status:** `v0.1.0` (pre-1.0 beta; APIs may change before 1.0) · **License:** [MITNC-1.0](LICENSE) · **Python:** `>= 3.9` (zero runtime dependencies) · **Rust:** Edition 2024 (`rustc >= 1.85`)

> **Package-name warning:** `symrs` on PyPI and `symrs` on crates.io are unrelated third-party packages. Do not run `pip install symrs` or `cargo add symrs` — install Python wheels from [GitHub Releases](https://github.com/juliandzzz/symrs/releases) or depend on this repository via git.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/benchmarks-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/readme/benchmarks-light.svg">
  <img alt="SymRS vs. SymPy median wall-clock speedup across single-expression, Rayon batch, and per-point Python FFI loop workloads" src="docs/assets/readme/benchmarks-light.svg" width="100%">
</picture>

*Median speedups vs. SymPy (9×–573× on single-expression and Rayon batch workloads; 0.65× on per-point Python `eval_f64` loops due to FFI overhead; 5 release runs, Python 3.12, SymPy 1.14) via [`scripts/bench_sympy_vs_symrs.py`](scripts/bench_sympy_vs_symrs.py). Full timings and Rust `cargo bench` suites live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).*

## The Gap SymRS Fills

If you do symbolic math in Python or Rust today, you usually hit one of two walls: **SymPy** is pure Python (slow under the GIL and missing exact solvers like Lazard CAD or RUBI), while compiled engines like **Symbolica** require a commercial license for business use and center on a narrow core rather than a broad domain suite. SymRS targets that middle ground.

### 1. Where SymPy is slow—offload bottlenecks without rewriting your code

Single-threaded Python stalls on multivariate polynomial algebra, integration batches, and multi-point numerical sweeps. SymRS backs a SymPy-like Python API with packed 64-bit modular polynomial kernels, [7,426 offline-compiled RUBI integration rules](crates/integrate/README.md), GIL-free Rayon batches, and optional AOT C99 evaluation—and converts SymPy expressions in both directions (`from_sympy` / `to_sympy`) so you can accelerate only the slow step.

```python
from symrs import batch_integrate, exp, sin, symbols

x, y = symbols("x y")
# GIL-free multi-core batch integration (core + 7,426 compiled RUBI rules)
batch = batch_integrate([x**k * exp(x) for k in range(1, 5)], x)
print(batch[1].expr.expand())

# Compile once, evaluate across points in Rust without per-point Python overhead
prog = (x**2 + sin(y)).compile([x, y])
print(prog.eval_batch([[0.0, 2.0], [0.0, 0.0]]))  # columns: xs=[0.0, 2.0], ys=[0.0, 0.0]
```

```text
-2*x*exp(x) + 2*exp(x) + x^2*exp(x)
[0.0, 4.0]
```

Already have SymPy code? Wrap just the bottleneck: `sr.to_sympy(sr.integrate(sr.from_sympy(expr), x))`.

### 2. Exact solvers and safety guards SymPy doesn't ship

Calling `sympy.simplify((x**2 - 1) / (x - 1))` silently returns `x + 1` and drops `x != 1`, and SymPy lacks built-in Lazard CAD real quantifier elimination, certified F4 + FGLM Gröbner bases, RUBI rule-based integration, and outward-rounded `RealBall` interval arithmetic. SymRS keeps `where nonzero(...)` domain guards on simplified expressions and decides nonlinear real constraints with either an exact `RootOf` witness or an `UNSAT` proof.

```python
from symrs import Eq, exists, simplify, symbols

x, y = symbols("x y")
print(simplify((x**2 - 1) / (x - 1)))
print(exists(x, Eq(x**2, 2) & (x > 0)).decide())
print(exists(x, exists(y, (x**2 + y**2 <= 1) & (x + y > 2))).decide())
```

```text
1 + x where nonzero(-1 + x)
RealDecision(True, witness={"x": RootOf(-2 + x^2, (5/8, 47/32))})
RealDecision(False)
```

<img alt="2D Cylindrical Algebraic Decomposition of x^2 + y^2 = 1 and y = x^2 - 1/2 with a certified SAT witness computed by symrs" src="docs/assets/figures/real_geometry.svg" width="540">

*2D CAD projection and exact SAT witness computed live by `symrs` ([`docs/scripts/generate_domain_figures.py`](docs/scripts/generate_domain_figures.py)). Differential checks against independent solvers: **680/680** decided Z3 `QF_NRA` queries agreed with Z3 (3 additional queries hit the step bound and returned `unknown`), **94/94** agreed on Z3 quantifier elimination, and **151/151** agreed with FLINT on GCD, factorization, and LLL ([docs/BENCHMARKS.md](docs/BENCHMARKS.md)).*

### 3. MIT-style terms (MITNC-1.0)—with built-in domain packages Symbolica doesn't have

Symbolica requires a commercial license for business use and centers on a core polynomial/HEP engine; SageMath pulls in a multi-GB GPLv3 stack; Mathematica is proprietary. SymRS is licensed under **MITNC-1.0** (permissive MIT-style terms excluding Anthropic, PBC), links into Rust binaries or zero-dependency Python apps, and builds lazy-loaded domain packages directly on top of the same expression DAG, CAD/F4 solvers, and Rayon/MPI runtime—so specialized physics, formal verification, engineering, and bioscience workflows share one exact representation instead of gluing incompatible libraries (see [docs/README.md](docs/README.md) for the full domain catalog).

![Multi-loop Feynman topologies and Laporta IBP reduction scaling comparing direct rational arithmetic against Rayon modular Zp64](docs/assets/figures/hep.svg)

*Example domain package (`symrs.hep`): multi-loop Feynman topologies and Laporta IBP modular `Zp64` scaling (21.8× on 2-loop sunrise) computed live by `symrs` ([`docs/scripts/generate_domain_figures.py`](docs/scripts/generate_domain_figures.py); see [docs/physics/hep.md](docs/physics/hep.md)).*

```rust
use symrs::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let x = sym("x");
    let f = (&x + 1) * (&x - 1);              // borrow &x to reuse the expression
    assert_eq!(f.expand()?.diff("x")?, 2 * &x);
    assert_eq!(sin(pi()).simplify_full(), int(0));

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

For other platforms (e.g. Windows ARM64) or source builds, install from git (requires Rust `>= 1.85`):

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
| **SymRS** | MITNC-1.0; GitHub Releases `.whl` or git build (Rust `>= 1.85`) | Compiled Rust + GIL-free Rayon/MPI, exact CAD/F4/RUBI & domain guards, MITNC-1.0-licensed, integrated domain packages, zero Python deps | Pre-1.0 (`v0.1.0`), not on PyPI/crates.io yet, small community, slower on per-point Python scalar loops (`0.65×`) |
| **SymPy** | BSD-3; `pip install sympy` (pure Python) | Huge ecosystem, stable API, easy to inspect or extend in Python | Slow single-threaded Python execution; lacks built-in Lazard CAD/QE, F4 Gröbner, RUBI rules, and automatic domain guards |
| **Symbolica** | Source-available / commercial license | Fast compiled Rust/Python kernel tuned for core algebra and HEP amplitudes | Commercial license required for business use; focuses on a core engine rather than cross-domain scientific/engineering packages |
| **SageMath** | GPLv3; multi-GB distribution (FLINT, Singular, Maxima, GAP) | Broadest open-source pure-math library coverage and research community | GPL copyleft, multi-GB install, awkward to embed in lightweight Python apps or Rust binaries |
| **Mathematica** | Proprietary | Desktop notebook UI, built-in curated data, broad special-function coverage | Closed-source, commercial license, not embeddable in open-source Rust/Python apps |

## When NOT to Use SymRS

- You require `pip install` from PyPI or `cargo add` from crates.io: both registry names belong to unrelated projects, so installation requires a GitHub Release wheel or a git build.
- You need a stabilized `1.0+` API or a large third-party plugin ecosystem: SymRS is `v0.1.0` (pre-1.0 beta) and domain APIs can still change; SymPy or SageMath is a safer default for long-term stability.
- Your bottleneck is a Python-side per-point scalar loop or pure numerical array math: calling `eval_f64` per point pays PyO3 FFI overhead (`0.65×` vs SymPy `lambdify`); use `eval_batch` / `NativeEvaluator` for compiled symbolic sweeps, or NumPy/SciPy/JAX for purely numerical work.
- You want a standalone desktop notebook app or built-in real-world knowledgebase: SymRS is a library (it supports JupyterLab rich LaTeX/HTML/SVG display via `symrs.init_printing()`, not a dedicated desktop frontend).

## Documentation & Resources

| Need | Entry Point |
| :--- | :--- |
| Online docs & Python API reference | [juliandzzz.github.io/symrs](https://juliandzzz.github.io/symrs/) |
| Python tutorial & Jupyter rich display | [docs/tutorial/index.md](docs/tutorial/index.md) · [docs/tutorial/jupyter.md](docs/tutorial/jupyter.md) |
| All 43 domain guides, crate READMEs & runnable demos | [docs/README.md](docs/README.md) |
| Reproducible benchmarks & Z3/FLINT verification ledger | [docs/BENCHMARKS.md](docs/BENCHMARKS.md) |
| AI coding-agent skill (SymPy-to-`symrs` reference) | [skills/symrs/SKILL.md](skills/symrs/SKILL.md) |
| Architecture, contributor & agent rules | [ARCHITECTURE.md](ARCHITECTURE.md) · [AGENTS.md](AGENTS.md) |
| Releases & issue tracker | [GitHub Releases](https://github.com/juliandzzz/symrs/releases) · [GitHub Issues](https://github.com/juliandzzz/symrs/issues) |

## License

MIT + NO CLAUDE License (`MITNC-1.0`). See [LICENSE](LICENSE).
