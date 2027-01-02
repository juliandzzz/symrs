# Control Theory

Use SymRS to analyze continuous-time state-space models, test strict stability, or design state feedback. `symrs.control` also builds local feedback linearizations and analyzes supplied Hopf points. Exact arithmetic preserves symbolic parameters where supported; some solvers require specialized rational inputs.

## Quick Start

Model a unit mass with stiffness $4$ and damping $2$. Use displacement and velocity as states, measure displacement, and scale the input by $4$ for unit steady-state gain. This gives natural frequency $\omega_n=2$ and damping ratio $\zeta=1/2$.

```pycon
>>> from symrs import E
>>> from symrs.control import StateSpace
>>> plant = StateSpace([[0, 1], [-4, -2]], [[0], [4]], [[1, 0]], [[0]])
>>> transfer = plant.transfer_matrix("s")[0][0]
>>> assert transfer == E("4/(s**2+2*s+4)")
>>> plant.routh().is_hurwitz()
True
```

$$
H(s)=\frac{4}{s^2+2s+4},\qquad s^2+2s+4\ne 0.
$$

![Bode magnitude and unit-step response of a second-order plant at natural frequency 2 for damping ratios 0.15, 0.5, and 1.0](../assets/figures/control.svg){ .domain-figure }

*The Bode magnitude comes from evaluating the transfer at $s=i\omega$. Lower damping gives a larger resonant peak and more overshoot in the step response.*

## Core Workflows

### Test strict stability from a polynomial

Pass coefficients in descending power order to `RouthTable`. For a state-space model, `plant.routh()` uses its characteristic polynomial, which sees every state mode even if a pole cancels in the transfer function.

```pycon
>>> from fractions import Fraction
>>> from symrs import E
>>> from symrs.control import RouthTable
>>> margins = RouthTable([1, 3, "k", 2]).stability_inequalities()
>>> assert margins == [E(3), E("3*k-2"), E(2)]
>>> boundary = RouthTable([1, 3, Fraction(2, 3), 2])
>>> boundary.rhp_root_count(), boundary.is_hurwitz()
(0, False)
```

$$
p(s)=s^3+3s^2+ks+2,\qquad
p\text{ is strictly Hurwitz}\ \Longleftrightarrow\ k>\frac{2}{3}.
$$

At equality, the polynomial factors as $(s+3)(s^2+2/3)$: there are no roots in the open right half-plane, but two on the imaginary axis.

### Place poles with state feedback

A double integrator has two states and one input. Check that the input can control both states, then give Ackermann pole placement the monic polynomial for the desired poles $-1$ and $-2$. The returned gain assumes negative feedback, $u=-Kx$.

```pycon
>>> from symrs import E
>>> from symrs.control import StateSpace
>>> integrator = StateSpace([[0, 1], [0, 0]], [[0], [1]], [[1, 0]], [[0]])
>>> integrator.controllability_rank(), integrator.observability_rank()
(2, 2)
>>> gain = integrator.ackermann_gain([1, 3, 2])
>>> assert gain == [[E(2), E(3)]]
```

$$
K=\begin{pmatrix}2&3\end{pmatrix},\qquad
\det\bigl(sI-(A-BK)\bigr)=(s+1)(s+2).
$$

### Find a Lyapunov matrix or design an LQR gain

Solve a Lyapunov equation for a given state matrix, or use the linear quadratic regulator (LQR) to design feedback from weights on the state and input. For the scalar integrator $\dot x=u$, the weights $Q=4$ and $R=1$ penalize displacement from zero and control effort, respectively.

```pycon
>>> from symrs import E
>>> from symrs.control import solve_lqr, solve_lyapunov
>>> lyapunov_p = solve_lyapunov([[-2]], [[8]])
>>> riccati_p, gain = solve_lqr([[0]], [[1]], [[4]], [[1]])
>>> assert lyapunov_p == [[E(2)]]
>>> assert (riccati_p, gain) == ([[E(2)]], [[E(2)]])
```

$$
\text{Lyapunov:}\quad -4P+8=0,\quad P=2.
\qquad
\text{LQR:}\quad -P^2+4=0,\quad P=K=2,\quad \dot x=-2x.
$$

### Linearize a scalar output with feedback

For $\dot x=f(x)+g(x)u$ and a scalar output $y=h(x)$, `feedback_linearize` finds the first order $r$ at which a derivative of $y$ depends on $u$. Its returned law sets that derivative to a fresh command $v$. Check `closed_loop_residual(feedback.control_law)` for the guarded zero identity; cancellation holds only where `decoupling_coefficient` is nonzero. This is input–output linearization, not a stability result for the internal dynamics.

### Analyze robust feedback or a supplied Hopf point

Use `solve_hinf` to design normalized $H_\infty$ state feedback for a prescribed attenuation $\gamma$, or `solve_bounded_real` to test a fixed realization without control. To inspect the boundary, build a `hinf_hamiltonian` and query `has_imaginary_axis_eigenvalue()`. For a rational-parameter family, check the `RealFormula` returned by `family.attenuation_region()` before using `family.candidate()` at a specialization.

`HopfDerivatives` computes the Jacobian and multilinear derivatives at a supplied equilibrium. Give `first_lyapunov_coefficient` a positive frequency and the corresponding right eigenvector as `(real, imaginary)` pairs. The returned coefficient uses that mode’s amplitude normalization.

## API at a Glance

| `symrs.control` entry point | Use it to… |
| --- | --- |
| `StateSpace(a, b, c, d)` | Compute the transfer matrix and `charpoly`, build a Routh table, check Kalman ranks, and place poles with `ackermann_gain`. |
| `RouthTable(coefficients)` | Inspect rows or symbolic stability inequalities, count right-half-plane roots, and test strict Hurwitz stability. |
| `solve_lyapunov(a, q)` | Return the exact Lyapunov solution matrix $P$; also available as `plant.solve_lyapunov(q)`. |
| `solve_lqr(a, b, q, r)` | Return the exact Riccati matrix and feedback gain `(P, K)`; also available as `plant.solve_lqr(q, r)`. |
| `lie_derivative(output, vector, states)`, `feedback_linearize(states, drift, input, output, command)` | Differentiate an output along a vector field or construct local SISO feedback and its residual. |
| `solve_hinf(a, b_control, b_disturbance, q, gamma)`, `solve_bounded_real(a, b_disturbance, q, gamma)` | Return `HinfSolution` (`riccati_matrix`, `feedback_gain`) or just the fixed realization’s Riccati matrix. |
| `hinf_hamiltonian(a, b_control, b_disturbance, q, gamma)`, `hinf_family(a, b_control, b_disturbance, q, gamma)` | Inspect the Hamiltonian or construct a symbolic candidate and its `attenuation_region(*, max_sylvester_dimension=None)`. For no control, supply one empty row per state in `b_control`. |
| `HopfDerivatives(states, vector_field, equilibrium)` | Evaluate `jacobian()`, `bilinear(u, v)`, `trilinear(u, v, w)`, and `first_lyapunov_coefficient(omega, mode)`; the latter returns `HopfResult` with `coefficient` and `criticality`. |

## Guarantees, Internals & Verification

??? info "Mathematical contracts and limitations"

    - **State space:** $\dot x=Ax+Bu$, $y=Cx+Du$. The transfer matrix $C(sI-A)^{-1}B+D$ retains the resolvent domain even when a pole cancels in a rational entry. For internal stability use $\det(sI-A)$: a hidden unstable state mode can be absent from the simplified transfer function.
    - **Kalman ranks and feedback:** stack $[B,AB,\dots,A^{n-1}B]$ for controllability and $C,CA,\dots,CA^{n-1}$ vertically for observability. Symbolic ranks are generic over the rational-function field and can drop on specialization. Ackermann pole placement requires a single input, full controllability, and monic target coefficients in descending order; it checks the exact characteristic polynomial of $A-BK$ and retains nonsingularity conditions.
    - **Routh vs. strict Hurwitz:** a zero row is replaced by the derivative of the preceding auxiliary polynomial. For a zero leading entry in a nonzero row, the code computes the exact GCD of the two opposite-parity row polynomials. It adds a formal positive infinitesimal times the monic GCD shifted to the row order, preserving common roots. Later infinitesimals tend to zero first. For specialized coefficients, `rhp_root_count()` counts roots in the open right half-plane with multiplicity; `is_hurwitz()` requires every root to lie in the open left half-plane. A zero right-half-plane count does not rule out imaginary-axis roots. Rebuild the table after specialization if pivot or zero-row structure changes.
    - **Hurwitz QE:** strict stability uses the first $n-1$ principal Hurwitz minors and the constant coefficient of the monic polynomial. Rust can build a real formula with denominator and degree-preserving guards, check exact rational assignments, or use CAD-based quantifier elimination to project out tuning parameters existentially.
    - **Lyapunov and CARE:** `solve_lyapunov` solves $A^\mathsf{T}P+PA+Q=0$ when its linear operator is nonsingular; a solution alone does not certify stability. `solve_lqr` constructs exact radicals for one or two states with rational entries. Its continuous algebraic Riccati equation (CARE) certificate checks $P=P^\mathsf{T}$, $Q\succeq 0$, $R\succ 0$, the zero residual $A^\mathsf{T}P+PA-PBR^{-1}B^\mathsf{T}P+Q=0$, and strict Hurwitz stability of $A-BK$, $K=R^{-1}B^\mathsf{T}P$. Rust can certify a supplied rational-function $P$ at higher order, or derive a conditional one-/two-state family. The stabilizing feedback is optimal among stabilizing trajectories on its certified region; the usual detectability hypothesis extends this to the unrestricted infinite-horizon problem.
    - **Feedback linearization:** searches through the state dimension and verifies $y^{(r)}-v=0$ under the returned domain conditions. It rejects a reused command symbol, missing relative degree, or a putative nonzero decoupling coefficient outside the rational-function fragment (e.g. $\sin x$).
    - **$H_\infty$:** one or two states, no direct disturbance feedthrough, and performance weight $x^\mathsf{T}Qx+u^\mathsf{T}u$. The specialized solvers require exact rational data, $\gamma>0$, and $Q\succeq 0$; they check a symmetric PSD Riccati solution and a Hurwitz game matrix. Success certifies strict attenuation below $\gamma$, not equality; an imaginary-axis Hamiltonian mode is rejected by the solver. The symbolic family handles rational functions and is conditional on its attenuation region.
    - **Hopf:** requires rational specialized derivatives and a nonzero rational complex mode for $+i\omega$; it rejects a singular zero-frequency or second-harmonic system, or a singular bordered projection at the critical frequency. The labels `supercritical`, `subcritical`, and `degenerate` describe the coefficient’s sign. This code does not locate a bifurcation or check parameter transversality or all other eigenvalues.

??? info "Rust APIs and resource limits"

    The [Python API](../../python/symrs/control.py) accepts expression strings, `Expr`, integers, and rational `Fraction` values where scalars are required; individual algorithms restrict admissible scalars as described above. Dense matrices are row sequences, and native algorithm errors are reported as `ValueError`. The Rust owner is [`symrs-control`](../../crates/engineering/control/Cargo.toml), exposed by the [native Python bindings](../../crates/python/src/domains/engineering/control.rs).

    Import types under `symrs_control` from the indicated modules. Signatures are abbreviated; see the linked modules for types and error details.

    | Type | Constructors | Key Methods |
    | --- | --- | --- |
    | [`state_space`](../../crates/engineering/control/src/state_space.rs) · `StateSpace` | `StateSpace::new(a, b, c, d)` | `.dimensions()`, `.transfer_matrix(variable)`, `.characteristic_polynomial(variable)`, `.routh()`, `.solve_lyapunov(q)`, `.solve_lqr(q, r)`, `.controllability_matrix()`, `.observability_matrix()`, `.controllability_rank()`, `.observability_rank()`, `.is_controllable()`, `.is_observable()`, `.closed_loop_matrix(gain)`, `.ackermann_gain(desired)`. |
    | [`routh`](../../crates/engineering/control/src/routh.rs) · `RouthTable` | `RouthTable::new(coefficients)` or from `StateSpace::routh` | `.rows()`, `.infinitesimal_pivots()`, `.stability_inequalities()`, `.is_hurwitz()`, `.rhp_root_count()`, `.stability_region()`, `.is_stable_at(assignments, limits)`, `.project_stability(tuning_parameters, limits)`. |
    | [`riccati`](../../crates/engineering/control/src/riccati.rs) · `LqrSolution` | From `StateSpace::solve_lqr`, `solve_lqr`, or `LqrFamily::candidate` | `.riccati_matrix()`, `.feedback_gain()`. A family candidate still needs its stability region checked. |
    | `riccati::LqrFamily` | From `lqr_family` | `.candidate()`, `.stability_region(limits)`. |

    | Function | Module & Purpose |
    | --- | --- |
    | `solve_lyapunov(a, q)` | `riccati` · Solve the continuous Lyapunov equation directly from matrices. |
    | `solve_lqr(a, b, q, r)` | `riccati` · Compute the stabilizing CARE solution and feedback gain. |
    | `lqr_family(a, b, q, r)` | `riccati` · Construct a conditional one- or two-state LQR family. |
    | `verify_lqr_candidate(a, b, q, r, p)` | `riccati` · Build a `RealFormula` certifying the supplied CARE candidate. |
    | `lie_derivative(output, vector, states)`, `feedback_linearize(states, drift, input, output, command)` | [`nonlinear`](../../crates/engineering/control/src/nonlinear.rs) · Construct the local SISO law and verify its residual. |
    | `solve_hinf`, `solve_bounded_real`, `hinf_hamiltonian`, `hinf_family` | [`hinf`](../../crates/engineering/control/src/hinf.rs) · Same model as Python; `HinfFamily::attenuation_region(limits)` takes `CadLimits`. |
    | `HopfDerivatives::new(states, vector_field, equilibrium)` | [`hopf`](../../crates/engineering/control/src/hopf.rs) · Returns exact derivatives and computes `HopfResult`, with typed `HopfCriticality`. |

    - **Types and paths:** use `symrs::{Expr, Symbol, SymbolicExprMatrix, math::SymbolicMatrixLimits}` for scalar, symbol, and guarded matrix inputs. For exact control formulas, use `symrs::real_geometry::{CadLimits, formula::RealFormula}`. `CadLimits` bounds real-geometry work and `SymbolicMatrixLimits` bounds matrix operations; Python uses default limits where applicable.
    - **Fixed bound:** `symrs_control::MAX_CONTROL_ORDER` is 12 for state dimension or Routh degree. Coefficient complexity can hit a resource limit sooner.
    - **Rust errors:** `symrs_control::ControlError` distinguishes malformed problems, unsupported scalars, and exhausted symbolic or CAD work. An error is not a certificate of instability.

??? info "Verification and demo"

    Run from the repository root with the Python package installed.

    ```sh
    cargo test -p symrs-control --lib
    cargo test -p symrs-control --test control_semantic_validator
    .venv/bin/python -B -m pytest -p no:cacheprovider python/tests/test_control.py -q
    .venv/bin/python -B demos/engineering_bio_verify.py
    ```

    - The [semantic validator](../../crates/engineering/control/tests/control_semantic_validator.rs) compares Routh with independent roots and exact Hurwitz minors, checks axis roots and hidden unstable state modes, and checks Lyapunov and CARE residuals against independent stability and weight tests. The [historical audit notes](../BENCHMARKS.md#part-iii-external-industrial-oracle-audits-soundness-verification) record 25,802 factored Routh cases (degrees 1–8) with no disagreements.
    - The [Python tests](../../python/tests/test_control.py) check transfer, feedback, and stability results. The [engineering demo](../../demos/engineering_bio_verify.py) prints Ackermann and LQR gains. The crate has no dedicated Cargo benchmark target; the audit counts measure correctness, not throughput.
    - [Robust control](../../crates/engineering/control/tests/hinf.rs), [nonlinear/Hopf](../../crates/engineering/control/tests/nonlinear_hopf.rs), and [Python control/NLP](../../python/tests/test_dom_control_nlp.py) regressions cover strict attenuation, guarded cancellation, and Hopf coefficient signs.

[Documentation Index](../index.md)
