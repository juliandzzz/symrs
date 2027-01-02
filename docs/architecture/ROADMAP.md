# SymRS Post-v0.1.0 Algorithmic Roadmap

This roadmap records the next structural and algorithmic milestones for `SymRS` following the `v0.1.0` baseline and the Round 2 adversarial & physics stress sweep (**286/300** passing within a 4 s per-case budget, **0** SymRS errors, **75/75** physics core).

---

## 1. Non-Negotiable Algorithmic Posture (The RUBI Lesson)

`SymRS` previously deleted its entire rule-based integrator (`crates/integrate/` and its RUBI lookup tables) and replaced it with a typed differential-algebraic engine (`DiffCert` + `ObstructionWitness`). That decision establishes a permanent engineering rule for every future track:

1. **General Theorems Over Brittle Rule Zoos**: Never chase benchmarks with sprawling pattern tables, ad-hoc motif special cases, or fragile heuristics that behave like overfitting to known fixtures and become unmaintainable. Every algorithmic upgrade must stem from a general mathematical theorem, an exact structural reduction, or a certified numerical-to-exact pipeline.
2. **Certified Soundness or Fail-Closed Honesty**: Modular (`Zp64`/CRT), Las-Vegas, or floating-point accelerations must always terminate with an exact algebraic check, a rigorous outward-rounded `RealBall`/`ComplexBall` certificate, or a clear fail-closed result—never a silent approximation.
3. **Transform-Invariant Verification**: Every new fast path must be locked by adversarial transformed siblings (affine shifts, variable/row permutations, unimodular scrambling, orthogonal rotations, rescaling) so performance gains prove genuine structural generality rather than fixture overfitting.
4. **Explicit Separation of Exact vs. Bounded-Heuristic Contracts**: Where a problem crosses a proven $\mathrm{NP}$-hard or exponential complexity barrier, ship exact polynomial algorithms on proven tractable subclasses, exact reduced DP on small/medium instances, and *opt-in* explicit heuristics on large intractable instances—never silently degrade an exact API into a heuristic.

---

## 2. Tier 1 — Established Classical SOTA Kernels (No New Theory Needed)

These remaining Round 2 4 s boundaries are **not** fundamental complexity walls; they have mature, well-understood exact algorithms that fit directly onto SymRS's existing horizontal backbones.

| Track | Target Crates & Anchors | Round 2 Boundary | Principled SOTA Upgrade |
| :--- | :--- | :--- | :--- |
| **T1-A: Tensor Network Contraction Dichotomy** | `crates/symrs/src/math/structures/tensor_ir/planner.rs` | `cycle_tree_PEPS_48` (>4 s); current `pareto()` enumerates all $O(3^n)$ subsets including disconnected outer products | Adopt the exact bushy TTN complexity dichotomy and structural reductions (closed-tree $O(n \log n)$ unit-split / $-1/2$ rank-gap solver, unconditional Steiner trimming of closed limbs, polynomial solvers for bounded bond alphabets / caterpillars / diameter-$\le 3$ trees), replace full-subset DP with connected-subgraph `DPccp` + symmetry-quotient reduction for exact cyclic planning, and pair large cyclic graphs (past the planar $K_{2,2m}$ $\mathrm{NP}$-hard barrier, e.g. $6\times 8$ PEPS treewidth 6) with an explicit opt-in tree-decomposition / hypergraph-partitioning planner. |
| **T1-B: Complete Dynamic-Precision `L²` LLL** | `crates/algebra/src/linear/lattice/` (`mod.rs`, `fp_lll.rs`, `nfloat.rs`, `ball_lll.rs`) | Unscrambled `simultaneous_{35,70}_256` (>4 s, whereas scrambled `simultaneous_35_256_scrambled` runs in 615 ms native) | Implement row-local Nguyen–Stehlé `L²` dynamic precision escalation (with extended-exponent double `dpe` / `NFloat256` per-row precision and norm-ordered / Seysen preprocessing) so a localized 512-bit cancellation on one row never forces the entire matrix into 768-bit `BallGso`, while retaining exact outward-rounded dyadic LLL certification. |
| **T1-C: Sparse FGLM & Blocked SIMD Modular F4** | `crates/algebra/src/ideal/groebner/{f4,fglm}/`, `crates/algebra/src/linear/sparse_zp64.rs` | `katsura6_lex`, `katsura7_{grevlex,lex}` (>4 s) | Implement **Sparse FGLM** (Faugère–Mou: Wiedemann / Berlekamp–Massey over sparse quotient multiplication tables, dropping dense $O(D^3)$ conversion toward $O(D^2)$) and blocked SIMD (`NEON`/`AVX2`) dense-panel `Zp64` Macaulay reduction inside certified multi-prime Trace-F4. |
| **T1-D: Multivariate Sparse Interpolation for Rational Matrices** | `crates/algebra/src/modular/`, `crates/symrs/src/math/structures/symbolic_expr_matrix/` | `cauchy_8` (8×8 rational-function Cauchy matrix in 16 independent symbols, >4 s) | Route high-symbol rational-function determinants and characteristic polynomials through `ModularBlackBox` + Zippel / Ben-Or–Tiwari multivariate sparse interpolation over `Zp64`/CRT with exact verification, avoiding intermediate denominator and expression-tree swell. |
| **T1-E: Tightened Bilu–Hanrot Thue Solver** | `crates/math/ant/src/diophantine/` | `Thue_quintic` (>4 s) | Tighten high-precision fundamental-unit computation and Baker linear-forms-in-logarithms LLL reduction bounds in the Bilu–Hanrot pipeline so quintic and higher-degree Thue equations converge within tight enumeration radii. |

---

## 3. Tier 2 — Complexity-Wall & Frontier Boundaries (Structural Reductions + Certified Hybrids)

These boundaries sit at genuine $\mathrm{NP}$-hard, exponential, or active research frontiers. Rather than stacking fragile special-case rules, SymRS will advance them strictly through general structural reductions and certified numerical-algebraic hybrids:

| Track | Target Crates & Anchors | Complexity Reality | Principled Path Forward |
| :--- | :--- | :--- | :--- |
| **T2-A: Certified Monodromy for Non-Toric Algebraic Statistics** | `crates/math/stats/`, `crates/symrs/src/math/solving/homotopy/` | `nonlinear_ML7`: non-toric likelihood ideals have rapidly growing ML degrees where pure Gröbner elimination explodes | Compose numerical **Monodromy** loop tracking + **Trace Test** completeness check + existing `ComplexBall` Krawczyk certification (`homotopy/tracking/certificate/`), providing certified solution counts and disjoint root enclosures without full symbolic elimination. |
| **T2-B: Triangular / CGS Alternating-Block ACF QE** | `crates/cs/logic/`, `crates/algebra/src/ideal/groebner/f4/parametric.rs` | `ACF_4_3_blocked_True`: alternating $\exists\forall\exists\forall$ blocks have exponential worst-case complexity | Route nested alternating ACF blocks through RegularChains / Comprehensive Gröbner Systems (CGS) constructible-set decomposition rather than naive iterative projection, preserving exact completeness while acknowledging the exponential worst-case floor. |
| **T2-C: Structural CRNT Multistationarity + Sparse Real Solving** | `crates/bioscience/crnt/`, `crates/symrs/src/math/solving/real_geometry/` | `auto-3`: general parametric nonlinear mass-action systems reduce to high-dimensional real QE (doubly exponential worst case) | Compose general, theorem-backed structural criteria (stoichiometric conservation elimination, Feinberg deficiency theory, toric steady-state reductions, Newton-polytope positivity faces, and Brouwer/sign-pattern degree theorems) with CAlC/CGS—explicitly refusing motif-specific lookup tables. |

---

## 4. Sequencing & Verification Gates

- **Immediate Priority (High Leverage, Zero Theory Risk)**: `T1-A` (TTN contraction dichotomy + `DPccp` + explicit cyclic treewidth planner) and `T1-B` (row-local `L²` LLL), followed by `T1-C` (Sparse FGLM + SIMD F4), `T1-D` (sparse-interpolated symbolic matrix `charpoly`/`det`), and `T1-E` (Bilu–Hanrot Thue).
- **Release Gate Posture**: Benchmark doc refreshes (`docs/BENCHMARKS.md`, `README.md`) and `v0.1.0` history squash/tagging remain gated on downstream dogfooding sign-off.
- **Mandatory Acceptance Bar per Track**: Full workspace Rust CI (all 31 crates, clippy, fmt, `deslop-please`, `tombi`), Python + `.pyi` stub parity (`ruff`, `ty`, `pytest`), `zensical build --strict`, and adversarial transformed-sibling regressions proving structural invariance.
