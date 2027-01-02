# Quantum Physics

Work out what a small quantum circuit measures, how noise changes a state, or how fermionic operators act on a chosen reference vacuum. SymRS also maps fermions to qubits, constructs Lindblad generators and stabilizer codes, and estimates bounds for Bell functionals alongside exact certificates and asymptotic quantum key distribution (QKD) formulas.

## Quick Start

Rotate a single qubit about the $y$ axis and measure the Pauli $Z$ observable. The expectation gives the average outcome; the parameter-shift gradient tells you how that average changes with the rotation angle.

```pycon
>>> from symrs import S
>>> from symrs.quantum import Circuit
>>> theta = S("theta")
>>> circuit = Circuit(1)
>>> circuit.ry(0, theta)
>>> Z = [[1, 0], [0, -1]]
>>> expectation = circuit.expectation(Z)
>>> gradient = circuit.parameter_shift_gradient(Z, theta)
```

$$
\langle Z\rangle_{\theta} = \cos\theta,\qquad
\frac{\mathrm d}{\mathrm d\theta}\langle Z\rangle_{\theta}=-\sin\theta.
$$

![Qubit expectation and parameter-shift derivative, beside a CHSH correlator reaching the Tsirelson bound](../assets/figures/quantum.svg){ .domain-figure }

*The left panel plots the two expressions above, while the right shows how a two-qubit Bell test can exceed the classical CHSH bound.*

## Core Workflows

### Prepare a Bell pair and simplify its circuit

A Hadamard followed by a controlled NOT entangles the two qubits. Convert the circuit into a ZX diagram to rewrite it and check that its full matrix is unchanged, even after including a global phase.

```pycon
>>> from symrs.quantum import Circuit
>>> bell = Circuit(2)
>>> bell.h(0)
>>> bell.cnot(0, 1)
>>> state = bell.statevector()
```

$$
\lvert\Phi^+\rangle=\frac{\lvert 00\rangle + \lvert 11\rangle}{\sqrt{2}}.
$$

```pycon
>>> bell.add_global_phase("pi/4")
>>> diagram = bell.to_zx()
>>> rewrites = diagram.simplify()
>>> diagram.to_matrix() == bell.unitary()
True
```

For Clifford circuits, `StabilizerTableau` can answer Pauli measurement queries without constructing the dense statevector.

### Compare two reference vacua

The same fermionic occupation operator can have different expectations depending on the state you use as a reference. An occupied orbital is empty in the true vacuum but filled in the Fermi reference.

```pycon
>>> from symrs.quantum import Orbital, SqExpr
>>> orbital = Orbital.concrete(0, space="occupied")
>>> occupation = SqExpr.create(orbital) * SqExpr.annihilate(orbital)
>>> empty = occupation.wick_vev("true").scalar_value()
>>> filled = occupation.wick_vev("fermi").scalar_value()
```

$$
\langle a_0^{\dagger}a_0\rangle_{\mathrm{true}}=0,\qquad
\langle a_0^{\dagger}a_0\rangle_{\mathrm{Fermi}}=1.
$$

### See how noise changes a reduced state

Trace out the second qubit of a Bell state to get a maximally mixed single qubit. A trace-preserving amplitude-damping channel then moves population from the excited state into the ground state.

```pycon
>>> from fractions import Fraction
>>> from symrs import E
>>> from symrs.quantum import DensityMatrix, KrausMap
>>> b = E("2**(1/2)/2")
>>> bell_state = DensityMatrix.from_pure([b, 0, 0, b])
>>> marginal = bell_state.partial_trace([2, 2], [1])
>>> damping = KrausMap.amplitude_damping(Fraction(1, 2))
>>> damping.is_trace_preserving()
True
>>> damped = marginal.apply_channel(damping)
>>> ground, excited = damped.entry(0, 0)[0], damped.entry(1, 1)[0]
```

$$
\Pr(0)=\frac34,\qquad \Pr(1)=\frac14.
$$

### Check the CHSH bound and evaluate an ideal key fraction

The exact CHSH sum-of-squares (SOS) certificate proves that quantum correlations satisfy $|S|\le 2\sqrt{2}$. To see what that bound means for key distribution, evaluate the E91 formula at the maximal score with no bit errors.

```pycon
>>> from symrs.quantum import e91_key_rate, verify_tsirelson_sos
>>> verify_tsirelson_sos()
True
>>> key_fraction = e91_key_rate(0, "8**(1/2)")
```

$$
r_{\mathrm{E91}}\!\left(Q=0,\; S=2\sqrt{2}\right)=1.
$$

For a numerical estimate instead of an exact certificate, pass `NpaMatrix.for_chsh("1")` and `tilted_chsh_terms(0.0)` to `solve_npa_bound`. Negate the returned `.dual_objective` to estimate the upper bound; inspect the residuals and gap before using the result.

## API at a Glance

| `symrs.quantum` entry point | Use it to… |
| --- | --- |
| `Circuit`, `ZxDiagram`, `diagram.optimize_t_count(max_steps=100)` | Build circuits, evaluate expectations and gradients, or reduce Clifford+T diagram cost with an exact boundary-tensor check. |
| `PauliString`, `StabilizerTableau`, `StabilizerCode.from_stabilizers(qubits, generators)`, `StabilizerCode.from_css(qubits, x_checks, z_checks)` | Check Clifford correlations or analyze stabilizer and CSS codes. |
| `Orbital`, `SqExpr`, `bch`, `hausdorff`, `magnus` | Build and normal-order ladder operators or compute formal expansions. |
| `jordan_wigner(expr, qubits)`, `bravyi_kitaev(expr, qubits)` | Encode concrete fermion words as exact sparse Pauli sums. |
| `schrieffer_wolff(energies, v, blocks)`, `ccsd(h, t)` | Compute formal block effective Hamiltonians or project a coupled-cluster similarity transform. |
| `wigner_3j`, `wigner_6j`, `wigner_9j`, `clebsch_gordan` | Compute exact spin recoupling coefficients from doubled spin values. |
| `DensityMatrix`, `KrausMap` | Trace out subsystems and apply certified quantum channels. |
| `SymbolicLindbladian(hamiltonian, jumps, assumptions=None)`, `ExactLindbladian(hamiltonian, jumps)` | Apply a Lindblad generator, form its superoperator, or solve its exact stationary linear equations with the rational backend. |
| `bb84_key_rate`, `six_state_key_rate`, `e91_key_rate`, `decoy_state_bounds`, `cv_qkd_holevo` | Evaluate asymptotic protocol formulas in their supported models. |
| `NpaMatrix`, `solve_npa_bound`, `solve_npa_bound_with_constraints`, `SdpProblem(dimension, objective, constraints)` | Build a Bell moment matrix and solve a numerical relaxation, or minimize a dense real symmetric SDP. |
| `verify_tsirelson_sos()` | Verify the separate exact CHSH certificate. |
| `Circuit.from_openqasm3`, `.to_openqasm3`, `ZxDiagram.from_pyzx_json`, `.to_pyzx_json` | Exchange supported unitary circuits and ZX diagrams. |
| `Circuit.to_stim`, `StabilizerCode.to_stim(basis="Z")` | Export Clifford circuits or stabilizer memory experiments. |
| `SdpProblem.from_sdpa_sparse`, `.to_sdpa_sparse`, `npa_to_sdpa_sparse`, `parse_sdpa_solution` | Exchange SDP problems and read native SDPA reports. |

See [Interoperability & External Solvers](../compute/interoperability.md#quantum-circuits-and-semidefinite-programs) for format examples and boundaries.

## Guarantees, Internals & Verification

[Documentation Index](../index.md) · [Rust crate](../../crates/physics/quantum/Cargo.toml) · [Python module](../../python/symrs/quantum.py) · [Python binding](../../crates/python/src/domains/physics/quantum/mod.rs)

The indexed Wick representation and the separate [fixed-mode operator algebra](../../crates/symrs/src/math/structures/quantum_operators.rs) serve different use cases. The communication tools evaluate mathematical models rather than run protocols.

??? info "Many-body algebra and angular momentum"

    - `SqExpr` is a rational linear combination of noncommutative ladder words and central indexed tensor and delta factors. Indices may be concrete, free, or locally summed; their orbital spaces are general, occupied, or virtual. Contracted sums can be alpha-normalized without renaming external free indices or dropping their delta constraints.
    - Normal ordering and Wick expansion give the same result. True-vacuum ordering supports bosons and fermions. For fermions, Fermi-reference contractions pair creation then annihilation in occupied space, and annihilation then creation in virtual space; already normal-ordered blocks cannot contract internally. `wick_vev` keeps only complete pairings, which can still leave indexed scalar factors.
    - BCH returns the formal word-degree truncation of `log(exp(A) exp(B))`; its right-nested commutators need not form an independent Lie basis. Hausdorff expands `exp(-T) H exp(T)` through the requested commutator depth, with normal ordering in the chosen vacuum. Magnus returns formal integrands over ordered time simplices, not evaluated time integrals. These exact coefficients do not certify convergence or control a truncation remainder.
    - Wigner 3j/6j/9j and Clebsch–Gordan values use the Condon–Shortley convention. Pass integers encoding twice each spin and magnetic projection. Selection-rule failures are exact zero; negative spin and exhausted arithmetic limits are errors, not zero.
    - **Fermion encodings.** Jordan–Wigner uses occupation bits; Bravyi–Kitaev uses Fenwick parity bits, also for widths that are not powers of two. Both require raw fermion words with concrete in-register orbital IDs. They reject abstract indices, reference-normal blocks, and tensor or delta factors. A `PauliExpansion` coefficient multiplies the whole phased Pauli string.
    - **Schrieffer–Wolff.** Supply the unperturbed eigenbasis energies, a square perturbation matrix, and labels distinguishing blocks. The result uses $e^S(H_0+\lambda V)e^{-S}$ and gives $S_1,S_2$ and the block-diagonal coefficients through $\lambda^3$. Degeneracy within a block is allowed, but an exactly zero cross-block gap is rejected and an undecided gap is guarded. This is a formal similarity, not a convergence or unitarity certificate.
    - **CCSD.** The Fermi-reference transform uses commutators through order four for a number-conserving fermionic Hamiltonian of at most two-body rank and a pure singles/doubles cluster operator (occupied annihilations, virtual creations). Projections use external occupied holes and virtual particles and reject dummy indices. It evaluates a supplied cluster operator, not the amplitude equations.

??? info "Circuit and ZX conventions"

    - Pauli strings are tensor products with a separate phase in `{1, i, -1, -i}`; the first letter is qubit 0. A tableau starts at the all-zero state. Its Hermitian Pauli measurement is a query: `+1`, `-1`, or equiprobable, with no sampling or collapse. Tableau evolution is Clifford-only.
    - Circuits apply gates in insertion order, with qubit 0 as the least significant basis bit. Angles denote real radians; recognized exact nonreal inputs are rejected, and supplied domain conditions are retained. The statevector starts at the all-zero basis state; unitary columns index inputs. Parameter-shift differentiates each gate occurrence and uses the angle chain rule (four shifts for controlled `Rz`). The observable must be independent of the differentiation variable.
    - ZX diagrams carry a global scalar as well as normalized-Hadamard tensors. Local rewrites preserve the full matrix, not just its projective action. Simplification finds a local fixed point, not a canonical normal form, and leaves the diagram unchanged if its budget is exhausted. Rust circuit extraction is restricted to circuit-form diagrams.
    - **Clifford+T T-count.** The cost counts spiders with odd $\pi/4$ phase, not gates of a circuit. The optimizer commits only after checking the exact boundary amplitudes including the global scalar. It does not compare domain guards, guarantee a global minimum, or ensure circuit extraction. Unsupported spider phases (or a relative scalar phase outside multiples of $\pi/4$ in tensor comparison), incomplete boundaries, and exhausted budgets are errors; optimization failure leaves the diagram unchanged.
    - **Stabilizer and CSS codes.** The constructors reject wrong-width or non-Hermitian generators, anticommutation, and groups containing `−I`. CSS checks must be binary and mutually orthogonal over $\mathbb F_2$. `.logical_pairs` gives commutation pairs, not minimum-weight representatives. `.distance()` searches exactly and can take exponential time; `None` means no encoded qubits.

??? info "Density states, communication formulas, and certificates"

    - A density state is positive semidefinite by construction, e.g. from a normalized ket or a normalized Gram factor in Rust. Real and imaginary components are separate exact expressions. Partial trace uses left-to-right tensor-factor order, with the leftmost subsystem most significant. Bell and Werner states support reduced-state and purity calculations; purity alone is not a general mixed-state entanglement test. The channel API does not provide generic von Neumann entropy or entanglement measures.
    - A Kraus map is completely positive by representation, but trace preservation requires an exact bounded check of `Σ K†K = I`. The certificate is preserving, non-preserving, or undecidable. Only preserving maps can act through the normalized density-state API. A symbolic probability carries a closed-unit-interval guard, not a proof of its range or of domain nonemptiness.
    - **Lindblad generators.** Both variants validate the Hamiltonian's Hermiticity and flatten each matrix index `(row, column)` as `row * dimension + column`. Symbolic results are conditional on construction assumptions and retain the real, nonnegative guard for a nonrational rate. The exact backend works over complex rationals; `.steady_state()` solves $\mathcal L(X)=0$, $\operatorname{tr}X=1$ but does not separately check positive semidefiniteness. Neither variant is a time-evolution solver.
    - **BB84:** `1 − 2 h₂(Q)` per sifted bit, for ideal one-way error correction and equal bit and phase QBER. **Six-State:** `1 − H(Bell spectrum)` in the symmetric depolarizing model, with `0 ≤ Q ≤ 2/3`. **E91:** the collective-attack CHSH formula with one-way reconciliation and `2 ≤ |S| ≤ 2√2`.
    - **Decoy-state BB84:** phase-randomized vacuum-plus-weak coherent pulses with `0 < ν < μ`, intensity-independent photon-number yields, and a single-photon error bound that also bounds the signal phase error. The implemented branch requires positive single-photon yield lower bound and error upper bound at most `1/2`; the rate is per emitted signal pulse.
    - **CV-QKD:** the reverse-reconciled Holevo term for a physical two-mode covariance in standard form (vacuum variance one), with Eve purifying the joint state and Bob performing ideal `q` or `p` homodyne. This is not a full key rate or a detector-noise model.
    - Protocol formulas reject known domain violations and keep symbolic constraints as expression guards. Supply exact entropy endpoint inputs before forming the formula: a symbolic logarithm is valid only on its guarded branch. Rates are asymptotic and unclipped; nonpositive values do not certify a key. These APIs do not perform finite-key analysis or run a communication protocol.
    - **NPA and SDP.** `NpaMatrix.symbolic_matrix()` represents $\Gamma_{uv}=\langle u^\dagger v\rangle$ for bipartite dichotomic observables using involutions and inter-party commutation. The symbolic matrix by itself does not impose positive semidefiniteness. The SDP helpers impose it numerically and optimize a real linear functional; words must be present in the chosen relaxation and observations must be independent modulo the moment identifications. Since the solver minimizes the negative functional, `-solution.dual_objective` estimates the upper bound and `-solution.primal_objective` is a relaxation witness value, not a realizable quantum strategy or an exact bound.
    - **Numerical versus exact certificates.** The pure-Rust dense real symmetric SDP solver targets strictly feasible primal and dual problems with independent equalities. Check the numerical residuals and duality gap; failure to converge or a singular Newton system does not certify infeasibility or unboundedness. The separate `verify_tsirelson_sos()` checks the exact CHSH identity over $\mathbb Q(\sqrt 2)$ giving $|S|\le 2\sqrt 2$.

??? info "Resource limits"

    - `SqLimits` defaults to term width 96 and 1,000,000 steps (hard width ceiling 256). `AngularLimits` defaults to factorial argument 1024 and 1,000,000 steps (factorial ceiling 4096). BCH supports orders through 16 subject to its step budget; Magnus supports orders 0–4.
    - Pauli strings, tableaus, stabilizer codes, and fermion encodings have a 64-qubit width cap. Circuits can store up to 64 wires and 4096 gates, but dense calculations allow at most six qubits and can exhaust the exact arithmetic budget sooner. ZX matrix and exact Clifford+T tensor contraction have work bounds and at most 12 input-plus-output bits.
    - Lindblad generators and density matrices require positive dimensions, and Kraus maps require at least one operator. Use `apply()` for the action of a sparse Lindblad generator: exporting its dense superoperator takes $d^4$ entries for Hilbert-space dimension $d$. Protocol inputs are limited to 64 KiB of estimated expression storage per input expression. NPA allows at most 32 settings per party, 256 matrix rows, and four letters in a moment word. The numerical SDP additionally caps dimension at 512, equalities at 2048, and dimension squared times equality count at $2^{24}$.

??? info "Detailed Python API"

    Import these names from [`symrs.quantum`](../../python/symrs/quantum.py). See the [domain stubs](../../python/symrs/_domain_stubs.pyi) for types. Exact scalar arguments accept `Expr`, `str`, `int`, or `Fraction`; `SqExpr` coefficients must be rational. The SDP interfaces use floating-point coefficients and tolerances. The binding reports Rust calculation errors as `ValueError`.

    **Classes**

    | Class | Constructors | Properties & Methods |
    | --- | --- | --- |
    | `Orbital` | `Orbital.concrete(index, space="general")`, `Orbital.free(label, space="general")`, `Orbital.dummy(label, space="general")` | Pass the index to a ladder-operator factory. Spaces are `"general"`, `"occupied"`, and `"virtual"`. |
    | `SqExpr` | `SqExpr(coefficient=None, *, statistics="fermion")`, `SqExpr.create(orbital, *, statistics="fermion")`, `SqExpr.annihilate(orbital, *, statistics="fermion")` | `.is_zero`, `.term_count`; `+`, `-`, `*`, `.scale(coefficient)`; `.normal_order(vacuum="true")`, `.wick_expand(vacuum="true")`, `.wick_vev(vacuum="true")`, `.canonicalize_contractions()`, `.scalar_value()` (`None` if not a scalar). Omit the coefficient to construct zero. The other statistics and vacuum options are `"boson"` and `"fermi"`, respectively; the Fermi vacuum requires fermions. |
    | `PauliExpansion` | Returned by `jordan_wigner` and `bravyi_kitaev`. | `.qubit_count`, `.terms()` as `(PauliString, coefficient)` pairs. |
    | `SchriefferWolff` | Returned by `schrieffer_wolff`. | `.generators()` and `.effective()` return tuples of coefficient matrices; `.domain_conditions` gives guard pairs, with `None` for the name of a nonzero guard. |
    | `CcsdSimilarity` | Returned by `ccsd`. | `.reference()`, `.single(hole, particle)`, `.double(holes, particles)` return `SqExpr`; pass two-element tuples to the double projection. |
    | `PauliString` | `PauliString(letters, phase="1")` with letters `I`, `X`, `Y`, `Z` and phase `"1"`, `"i"`, `"-1"`, or `"-i"`. | `.letters`, `.phase`; `*`, `.commutes_with(other)`, `.conjugate(gate, qubit, target=None)`. |
    | `StabilizerTableau` | `StabilizerTableau(qubits)` initializes the all-zero ket. | `.stabilizers`; `.apply(gate, qubit, target=None)` mutates the tableau; `.measurement(observable)` returns `1`, `-1`, or `None` for an equiprobable result. |
    | `StabilizerCode` | `StabilizerCode.from_stabilizers(qubits, generators)`, `StabilizerCode.from_css(qubits, x_checks, z_checks)` | `.qubit_count`, `.logical_qubit_count`, `.stabilizers`, `.logical_pairs` ordered `(X, Z)`, `.distance()`. |
    | `Circuit` | `Circuit(qubits)` | `.qubit_count`, `.gate_count`; gate appenders `.h(qubit)`, `.x(qubit)`, `.y(qubit)`, `.z(qubit)`, `.cnot(control, target)`, `.cz(control, target)`, `.rx(qubit, angle)`, `.ry(qubit, angle)`, `.rz(qubit, angle)`, `.phase(qubit, angle)`, `.crz(control, target, angle)`; `.add_global_phase(angle)`, `.simplify()` (returns a new circuit), `.to_zx()`, `.statevector()`, `.unitary()`, `.expectation(observable)`, `.parameter_shift_gradient(observable, variable)`. Pass observables as matrix rows. |
    | `ZxDiagram` | `ZxDiagram.from_circuit(circuit)` or `circuit.to_zx()` | `.simplify(max_steps=None)` and `.simplify_zx(max_steps=100)` rewrite in place, returning a step count. `.to_matrix()` includes the global scalar. `.t_count()`, `.clifford_t_tensor_eq(rhs)`, and `.optimize_t_count(max_steps=100)` are the Clifford+T operations; the last returns `ZxTCountOptimization` with `.t_before`, `.t_after`, `.rewrite_steps`. |
    | `DensityMatrix` | `DensityMatrix.from_pure(real, imaginary=None)` from a normalized ket; `DensityMatrix.werner(p)` | `.dimension`; `.entry(row, column)` returns `(real, imaginary)`; `.partial_trace(dimensions, traced)` takes zero-based subsystem indices; `.purity()`; `.apply_channel(channel)` constructs a new state from a dimension-compatible, certified trace-preserving map. |
    | `KrausMap` | `KrausMap(operators)` takes pairs of real and imaginary row matrices. Qubit factories: `KrausMap.depolarizing(p)`, `KrausMap.dephasing(p)`, `KrausMap.amplitude_damping(p)`, `KrausMap.bit_flip(p)`, `KrausMap.phase_flip(p)`. | `.is_trace_preserving()` returns `True`, `False`, or `None` (undecidable); `.apply(state)` requires `True`. |
    | `SymbolicLindbladian` | `SymbolicLindbladian(hamiltonian, jumps, assumptions=None)`, `SymbolicLindbladian.with_rates(hamiltonian, jumps, assumptions=None)` | `.apply(operator)`, `.superoperator()`. The constructor uses unit rates; `with_rates` takes `(rate, jump)` pairs. |
    | `ExactLindbladian` | `ExactLindbladian(hamiltonian, jumps)`, `ExactLindbladian.with_rates(hamiltonian, jumps)` | `.apply(operator)`, `.superoperator()` return rows of `(real, imaginary)` pairs. Inputs are unconditional rationals or pairs of them. `.steady_state()` returns `('unique', rows)`, `('non_unique', free_parameters)` (a complex dimension), or `('inconsistent', None)`. |
    | `DecoyBounds` | Returned by `decoy_state_bounds(...)`; also `DecoyBounds(yield_lower, signal_gain_lower, error_upper, key_rate)`. | `.yield_lower`, `.signal_gain_lower`, `.error_upper`, `.key_rate` are exact expressions. |
    | `NpaMatrix` | `NpaMatrix(level="1+AB", alice_settings=2, bob_settings=2)`, `NpaMatrix.for_chsh(level="1+AB")` (two settings per party) | `.dimension`; `.symbolic_matrix(prefix="m")` returns exact expression rows. Use distinct prefixes for independent relaxations. Levels are `"1"`, `"1+AB"`, and `"2"`. |
    | `SdpProblem` | `SdpProblem(dimension, objective, constraints)` | `.solve(tolerance=1e-8, max_iterations=200)`. Supply flat, row-major symmetric coefficients and `(matrix, target)` equality pairs; the Frobenius inner product counts both off-diagonal entries. |
    | `SdpSolution` | Returned by `.solve()` and the NPA solvers. | `.dimension`, `.primal` and `.slack` (flat rows), `.dual` (multipliers), `.primal_objective`, `.dual_objective`, `.duality_gap`, `.primal_residual`, `.dual_residual`, `.iterations`. |

    **Module Functions**

    | Function | Purpose |
    | --- | --- |
    | `bch(a, b, order, *, steps=1_000_000)` | Expand the formal BCH logarithm as `(bracket_arguments, coefficient)` pairs. Pass symbol names or symbol expressions. |
    | `magnus(order)` | Return formal Magnus integrand terms as `(time_slot_indices, coefficient)` pairs with zero-based slots. |
    | `hausdorff(h, t, order, vacuum="true")` | Expand and normal-order the similarity transform of `h` by `t`; takes and returns `SqExpr`. |
    | `jordan_wigner(expr, qubits)`, `bravyi_kitaev(expr, qubits)` | Return the phased sparse Pauli expansion for a raw, concrete `SqExpr`. |
    | `schrieffer_wolff(energies, v, blocks)` | Return the formal perturbation coefficients in the original basis ordering. |
    | `ccsd(h, t)` | Return the Fermi-reference similarity transform for projection. |
    | `wigner_3j(twice_j, twice_m)` | Evaluate an exact Wigner 3j symbol from two triples of doubled values. |
    | `clebsch_gordan(twice_j, twice_m)` | Evaluate an exact Clebsch–Gordan coefficient from two triples of doubled values. |
    | `wigner_6j(rows)` | Evaluate an exact Wigner 6j symbol from two rows of three doubled spins. |
    | `wigner_9j(rows)` | Evaluate an exact Wigner 9j symbol from three rows of three doubled spins. |
    | `bb84_key_rate(qber)` | Evaluate the unclipped asymptotic BB84 key fraction. |
    | `six_state_key_rate(qber)` | Evaluate the unclipped asymptotic Six-State key fraction. |
    | `e91_key_rate(qber, chsh_score)` | Evaluate the unclipped asymptotic E91 key fraction. |
    | `decoy_state_bounds(signal, weak, vacuum_yield, sifting_factor, error_correction)` | Take `signal` and `weak` as `(intensity, gain, qber)` triples and return `DecoyBounds`. |
    | `cv_qkd_holevo(a, b, c_q, c_p, quadrature="q")` | Evaluate Bob’s homodyne Holevo term for `"q"` or `"p"`. |
    | `solve_npa_bound(moments, terms, tolerance=1e-8, max_iterations=200)` | Solve for a numerical Bell bound. Terms are `(word, weight)` pairs; a word is a sequence of `('A' or 'B', setting)` pairs with zero-based settings. The empty word is the constant. |
    | `solve_npa_bound_with_constraints(moments, terms, observations, tolerance=1e-8, max_iterations=200)` | Add `(terms, target)` equality observations. Their multipliers appear at the end of `.dual` in input order. |
    | `tilted_chsh_terms(tilt)`, `i3322_terms()` | Construct two supported Bell functionals in the solver's input format. |
    | `verify_tsirelson_sos()` | Check the exact CHSH sum-of-squares certificate; returns `bool`. |

??? info "Detailed Rust API"

    Module paths below are relative to `symrs_quantum`. Fallible operations return typed errors; budget exhaustion does not return a partial result.

    The Rust [fermion encodings](../../crates/physics/quantum/src/manybody/fermion_encoding.rs), [CCSD](../../crates/physics/quantum/src/manybody/coupled_cluster.rs), and [Schrieffer–Wolff](../../crates/physics/quantum/src/manybody/schrieffer_wolff.rs) take an explicit resource limit; their Python wrappers use defaults. See also the native [Lindblad](../../crates/physics/quantum/src/qinfo/lindblad/mod.rs), [T-count](../../crates/physics/quantum/src/qinfo/zx/t_count.rs), [QEC](../../crates/physics/quantum/src/qinfo/qec.rs), and [SDP/NPA](../../crates/physics/quantum/src/qkd/sdp/mod.rs) entry points. Rust supports constructing and editing ZX graphs and extracting supported circuit-form diagrams; the Python facade constructs diagrams from circuits but has no graph-building or extraction API.

    **Types & Methods**

    | Type | Constructors | Key Methods |
    | --- | --- | --- |
    | [`manybody::second_quant::Index`](../../crates/physics/quantum/src/manybody/second_quant/mod.rs#L23) | `Index::concrete(space, orbital)`, `Index::free(space, label)`, `Index::dummy(space, label)` | `.space()`, `.is_dummy()`. Rust counterpart to Python `Orbital`. |
    | `manybody::second_quant::OrbitalSpace` | `General`, `Occupied`, `Virtual` | Select the allowed orbital space of an index. |
    | `manybody::second_quant::Statistics` | `Fermionic`, `Bosonic` | Select fermionic anticommutation or bosonic commutation. |
    | `manybody::second_quant::Vacuum` | `True`, `Fermi` | Select the reference for normal ordering and expectation values. |
    | `manybody::second_quant::Ladder` | `Ladder::create(index)`, `Ladder::annihilate(index)` | `.kind()`, `.index()`. |
    | `manybody::second_quant::LadderKind` | `Create`, `Annihilate` | Returned by `Ladder::kind()`. |
    | `manybody::second_quant::Tensor` | `Tensor::new(name, indices)` | `.alternating(groups)` declares alternating slot groups; `.name()`, `.indices()`. |
    | `manybody::second_quant::Delta` | `Delta::equality(left, right)`, `Delta::restricted(left, right, space)` | `.indices()`, `.space()`. |
    | `manybody::second_quant::OperatorBlock` | `OperatorBlock::raw(word)`, `OperatorBlock::normal(vacuum, word)` | `.word()`, `.reference()`. |
    | `manybody::second_quant::SqTerm` | `SqTerm::new(tensors, deltas, blocks)` | `.tensors()`, `.deltas()`, `.blocks()`, `.operator_degree()`. |
    | `manybody::second_quant::SqExpr` | `SqExpr::zero(statistics)`, `SqExpr::scalar(statistics, coefficient)`, `SqExpr::from_terms(statistics, terms)` | `.terms()`, `.statistics()`, `.is_zero()`, `.add(rhs)`, `.sub(rhs)`, `.scale(scalar)`, `.multiply(rhs, limits)`, `.normal_order(vacuum, limits)`. |
    | `manybody::second_quant::SqLimits` | `SqLimits::new(term_width, steps)`, `SqLimits::default()` | Supply width and step limits to bounded many-body operations. |
    | [`manybody::angular_momentum::Spin`](../../crates/physics/quantum/src/manybody/angular_momentum.rs#L13) | `Spin::new(twice_j)` | `.twice_j()`. |
    | `manybody::angular_momentum::AngularLimits` | `AngularLimits::new(max_factorial, steps)`, `AngularLimits::default()` | Supply factorial and step limits to spin recoupling functions. |
    | [`manybody::bch::BchExpansion`](../../crates/physics/quantum/src/manybody/bch.rs#L17) | Returned by `bch(...)`. | `.associative()` returns the word polynomial; `.commutators()` returns its right-nested expansion. |
    | `manybody::bch::NestedCommutator<T>` | Returned as terms by `magnus(...)` or `BchExpansion::commutators()`. | `.arguments()`, `.coefficient()`. |
    | [`qinfo::stabilizer::PauliString`](../../crates/physics/quantum/src/pauli.rs#L28) | `PauliString::new(letters, phase)`, `PauliString::identity(qubits)` | `.letters()`, `.phase()`, `.qubit_count()`, `.multiply(rhs)`, `.commutes_with(rhs)`, `.conjugate(gate)`. |
    | `qinfo::stabilizer::Pauli` | `I`, `X`, `Y`, `Z` | Provide the tensor factors of a `PauliString`. |
    | `qinfo::stabilizer::PauliPhase` | `PlusOne`, `PlusI`, `MinusOne`, `MinusI` | Provide the global phase of a `PauliString`. |
    | `qinfo::stabilizer::StabilizerTableau` | `StabilizerTableau::zero(qubits)` | `.qubit_count()`, `.stabilizers()`, `.destabilizers()`, `.apply(gate)`, `.measurement(observable)`, `.equivalent(other)`. |
    | `qinfo::stabilizer::CliffordGate` | `H(qubit)`, `S(qubit)`, `Sdg(qubit)`, `X(qubit)`, `Y(qubit)`, `Z(qubit)`, `Cnot(control, target)`, `Cz(control, target)`, `Swap(lhs, rhs)` | Apply to a tableau or use to conjugate a Pauli string. |
    | `qinfo::stabilizer::Measurement` | `PlusOne`, `MinusOne`, `Random` | Returned by `.measurement(observable)` without collapse. |
    | [`qinfo::circuit::Circuit`](../../crates/physics/quantum/src/qinfo/circuit.rs#L35) | `Circuit::new(qubits)` | `.push(gate)`, `.qubit_count()`, `.gates()`, `.add_global_phase(angle)`, `.global_phase_expression()`, `.simplified()`, `.to_zx()`, `.statevector()`, `.unitary()`, `.expectation(observable)`, `.parameter_shift_gradient(observable, variable)`. |
    | `qinfo::circuit::Gate` | `H(qubit)`, `X(qubit)`, `Y(qubit)`, `Z(qubit)`, `Rx(qubit, angle)`, `Ry(qubit, angle)`, `Rz(qubit, angle)`, `Phase(qubit, angle)`, `Cnot(control, target)`, `Cz(control, target)`, `CRz(control, target, angle)` | Append a gate with `circuit.push(gate)`. |
    | [`qinfo::zx::ZxDiagram`](../../crates/physics/quantum/src/qinfo/zx/mod.rs) | `ZxDiagram::new(inputs, outputs)`, `ZxDiagram::from_circuit(&circuit)` or `circuit.to_zx()` | `.input(index)`, `.output(index)`, `.add_spider(color, angle)`, `.add_pi_spider(color, turns)`, `.connect(lhs, rhs, kind)`, `.color_change(vertex)`; `.apply_rule(rule)`, `.fuse_spiders()`, `.remove_identities()`, `.simplify()`, `.simplify_zx(max_steps)`; `.to_matrix()`, `.to_circuit()`. |
    | `qinfo::zx::VertexId` | Returned by `.input(index)`, `.output(index)`, and spider insertion. | Identifies a boundary or spider in its diagram. |
    | `qinfo::zx::SpiderColor` | `Z`, `X` | Select the spider basis. |
    | `qinfo::zx::EdgeKind` | `Plain`, `Hadamard` | Select the edge tensor. |
    | `qinfo::zx::ZxRule` | `SpiderFusion`, `IdentityRemoval`, `Copy`, `Hopf`, `Bialgebra`, `LocalComplementation`, `Pivot` | Select a rewrite for `.apply_rule(rule)`. |
    | [`qkd::channels::Probability`](../../crates/physics/quantum/src/qkd/channels/mod.rs#L78) | `Probability::new(value)` | Pass a checked or guarded parameter to state and channel factories. |
    | `qkd::channels::PureState` | `PureState::new(amplitudes)` from normalized `(real, imaginary)` pairs. | `.dimension()`. |
    | `qkd::channels::DensityMatrix` | `DensityMatrix::from_pure(&ket)`, `DensityMatrix::from_factor(real, imag)`, `DensityMatrix::werner(&p)` | `.dimension()`, `.entry(row, column)`, `.partial_trace(dimensions, traced)`, `.purity()`, `.fidelity_pure(&ket)`, `.apply_channel(&channel)`. |
    | `qkd::channels::KrausMap` | `KrausMap::new(operators)` from pairs of real and imaginary matrices; `KrausMap::depolarizing(&p)`, `KrausMap::dephasing(&p)`, `KrausMap::amplitude_damping(&p)`, `KrausMap::bit_flip(&p)`, `KrausMap::phase_flip(&p)` | `.trace_preservation()`, `.domain_conditions()`, `.apply(&state)`. |
    | `qkd::channels::TracePreservation` | `Preserving`, `NotPreserving`, `Undecidable` | Returned by `.trace_preservation()`; only `Preserving` permits density-state application. |
    | [`qkd::protocols::DecoyPulse`](../../crates/physics/quantum/src/qkd/protocols/decoy.rs#L12) | `DecoyPulse::new(intensity, gain, qber)` | Pass signal and weak pulses to `VacuumWeakDecoy::new`. |
    | [`qkd::protocols::VacuumWeakDecoy`](../../crates/physics/quantum/src/qkd/protocols/decoy.rs#L21) | `VacuumWeakDecoy::new(signal, weak, vacuum_yield, sifting_factor, error_correction)` | `.single_photon_yield_lower()`, `.signal_single_photon_gain_lower()`, `.single_photon_error_upper()`, `.key_rate()`. |
    | [`qkd::protocols::TwoModeCovariance`](../../crates/physics/quantum/src/qkd/protocols/gaussian.rs#L21) | `TwoModeCovariance::new(a, b, c_q, c_p)` | `.symplectic_eigenvalues()`, `.conditional_symplectic_eigenvalue(quadrature)`, `.bob_homodyne_holevo(quadrature)`. |
    | `qkd::protocols::HomodyneQuadrature` | `Position`, `Momentum` | Select Bob’s homodyne quadrature. |
    | [`qkd::protocols::OneWayQkd`](../../crates/physics/quantum/src/qkd/protocols/threshold.rs#L16) | `Bb84`, `SixState` | `.qber_threshold(bits)` returns a certified rational interval. |
    | [`qkd::npa::NpaMatrix`](../../crates/physics/quantum/src/qkd/npa.rs) | `NpaMatrix::new(level, alice_settings, bob_settings)`, `NpaMatrix::for_chsh(level)` | `.basis()`, `.basis_index(word)`, `.dimension()`, `.moment_words()`, `.entry_moment_index(row, column)`, `.entry(row, column)`, `.symbolic_matrix(prefix)`. |
    | `qkd::npa::NpaLevel` | `One`, `OnePlusAb`, `Two` | Select the moment basis of an `NpaMatrix`. |
    | `qkd::npa::NpaWord` | `NpaWord::new(letters)`, `NpaWord::identity()` | `.observables()`, `.adjoint()`, `.multiply(rhs)`. |
    | `qkd::npa::Observable` | `Alice(setting)`, `Bob(setting)` | Provide the letters of an NPA word. |

    **Free Functions**

    | Function | Module & Purpose |
    | --- | --- |
    | `wick_expand(expr, vacuum, limits)` | [`manybody::wick`](../../crates/physics/quantum/src/manybody/wick.rs): expand all admissible contractions to normal order. |
    | `wick_vev(expr, vacuum, limits)` | `manybody::wick`: retain only complete contractions. |
    | `canonicalize_contractions(expr, limits)` | `manybody::wick`: canonicalize dummy indices and deltas while preserving free indices. |
    | `bch(a, b, order, steps)` | [`manybody::bch`](../../crates/physics/quantum/src/manybody/bch.rs): compute the formal BCH logarithm. |
    | `magnus(order)` | `manybody::bch`: return ordered-simplex integrand terms. |
    | `hausdorff(h, t, order, vacuum, limits)` | `manybody::bch`: expand and normal-order the similarity transform. |
    | `hausdorff_vev(h, t, order, vacuum, limits)` | `manybody::bch`: compute the similarity transform’s vacuum expectation. |
    | `wigner_3j(spins, twice_m, limits)` | `manybody::angular_momentum`: evaluate the exact 3j symbol. |
    | `clebsch_gordan(spins, twice_m, limits)` | `manybody::angular_momentum`: evaluate the exact coupling coefficient. |
    | `wigner_6j(rows, limits)` | `manybody::angular_momentum`: evaluate the exact 6j symbol. |
    | `wigner_9j(rows, limits)` | `manybody::angular_momentum`: evaluate the exact 9j symbol. |
    | `binary_entropy(probability)` | [`qkd::protocols`](../../crates/physics/quantum/src/qkd/protocols/mod.rs): evaluate binary Shannon entropy. |
    | `bb84_key_fraction(qber)` | `qkd::protocols`: evaluate the ideal asymptotic BB84 key fraction. |
    | `six_state_bell_spectrum(qber)` | `qkd::protocols`: construct the symmetric depolarizing Bell-state spectrum. |
    | `six_state_key_fraction(qber)` | `qkd::protocols`: evaluate the asymptotic Six-State key fraction. |
    | `e91_key_fraction(qber, chsh_score)` | `qkd::protocols`: evaluate the asymptotic E91 key fraction. |
    | `chsh_terms()` | `qkd::npa`: return canonical moment words and signs for the CHSH functional. |
    | `tsirelson_bound()` | `qkd::npa`: return the exact `2√2` bound. |
    | `verify_tsirelson_sos()` | `qkd::npa`: check the exact CHSH sum-of-squares identity. |

??? info "Rust examples and additional guarantees"

    The Wick API accepts explicit limits and distinguishes a budget failure from an exact zero. This example also uses `num-rational` for coefficients.

    ```rust
    use num_rational::BigRational;
    use symrs_quantum::manybody::{
        angular_momentum::{AngularLimits, Spin, wigner_3j},
        second_quant::{
            Index, Ladder, OperatorBlock, OrbitalSpace, SqError, SqExpr, SqLimits, SqTerm, Statistics,
            Vacuum,
        },
        wick::wick_vev,
    };

    fn main() -> Result<(), Box<dyn std::error::Error>> {
        let i = Index::concrete(OrbitalSpace::Occupied, 0);
        let word = OperatorBlock::raw([Ladder::create(i.clone()), Ladder::annihilate(i)]);
        let one = BigRational::from_integer(1.into());
        let occupation = SqExpr::from_terms(
            Statistics::Fermionic,
            [(SqTerm::new([], [], [word]), one.clone())],
        );
        let moment = wick_vev(&occupation, Vacuum::Fermi, SqLimits::new(32, 1_000))?;
        assert_eq!(moment, SqExpr::scalar(Statistics::Fermionic, one));
        assert_eq!(
            wick_vev(&occupation, Vacuum::Fermi, SqLimits::new(1, 1_000)),
            Err(SqError::TermWidthLimit)
        );
        let spins = [Spin::new(1)?, Spin::new(1)?, Spin::new(0)?];
        let _coefficient = wigner_3j(spins, [1, -1, 0], AngularLimits::new(32, 1_000))?;
        Ok(())
    }
    ```

    Use a stabilizer tableau to verify a Bell correlation without building a dense statevector. Then check that ZX simplification preserves a circuit’s full matrix, apply a certified channel to an excited qubit, and construct the CHSH moment matrix at level $1+AB$.

    ```rust
    use symrs::Expr;
    use symrs_quantum::{
        qinfo::{
            circuit::{Circuit, Gate},
            stabilizer::{
                CliffordGate, Measurement, Pauli, PauliPhase, PauliString, StabilizerTableau,
            },
        },
        qkd::{
            channels::{DensityMatrix, KrausMap, Probability, PureState, TracePreservation},
            npa::{NpaLevel, NpaMatrix},
        },
    };

    fn main() -> Result<(), Box<dyn std::error::Error>> {
        let mut bell = StabilizerTableau::zero(2)?;
        bell.apply(CliffordGate::H(0))?;
        bell.apply(CliffordGate::Cnot(0, 1))?;
        let zz = PauliString::new(&[Pauli::Z, Pauli::Z], PauliPhase::PlusOne)?;
        assert_eq!(bell.measurement(&zz)?, Measurement::PlusOne);

        let mut circuit = Circuit::new(2)?;
        circuit.push(Gate::Cnot(0, 1))?;
        circuit.push(Gate::Cnot(0, 1))?;
        let mut diagram = circuit.to_zx()?;
        assert!(diagram.simplify()? > 0);
        assert_eq!(diagram.to_matrix()?, circuit.unitary()?);

        let zero = Expr::integer(0);
        let excited = PureState::new(&[
            (zero.clone(), zero.clone()),
            (Expr::integer(1), zero.clone()),
        ])?;
        let state = DensityMatrix::from_pure(&excited)?;
        let half = Expr::rational(1, 2)?;
        let channel = KrausMap::amplitude_damping(&Probability::new(half.clone())?)?;
        assert_eq!(channel.trace_preservation(), TracePreservation::Preserving);
        let output = state.apply_channel(&channel)?;
        assert_eq!(output.entry(0, 0)?, (half, zero));

        let moments = NpaMatrix::for_chsh(NpaLevel::OnePlusAb)?;
        assert_eq!(moments.dimension(), 9);
        Ok(())
    }
    ```

    - **Circuits:** `Circuit::new`, `push`, and `unitary` return `CircuitError` on failure. `Circuit::to_zx` and ZX graph operations return `ZxError`; use `diagram.simplify_zx(max_steps)` to override the 100-step default of `diagram.simplify()`.
    - **Channels:** Inspect `KrausMap::trace_preservation` for the certification status. `state.apply_channel(&channel)` returns the same `ChannelError`s as `channel.apply(&state)`, rejecting non-preserving and undecidable maps as well as incompatible input dimensions.
    - **QBER thresholds:** `symrs_quantum::qkd::protocols::OneWayQkd::qber_threshold(bits)` returns a certified rational interval of width at most `2⁻bits` for ideal one-way BB84 or Six-State, with `1..=14` bits.

### Tests and demos

- Rust: `cargo test -p symrs-quantum`. [Wick tests](../../crates/physics/quantum/src/manybody/wick.rs) compare with a two-mode Fock-space calculation; [BCH/Magnus tests](../../crates/physics/quantum/src/manybody/bch.rs) use a matrix logarithm and a Dyson-series logarithm; [spin tests](../../crates/physics/quantum/src/manybody/angular_momentum.rs) cover exact coupling orthogonality and the Biedenharn–Elliott identity.
- Circuit checks: [Pauli/tableau basis-action tests](../../crates/physics/quantum/src/qinfo/stabilizer.rs), [parameter-shift and width-limit tests](../../crates/physics/quantum/src/qinfo/circuit.rs), and [ZX scalar-preserving rewrites and round trips](../../crates/physics/quantum/src/qinfo/zx/tests.rs).
- Communication checks: [channel certification and guarded-state tests](../../crates/physics/quantum/src/qkd/channels/tests.rs), [protocol endpoints and threshold certificates](../../crates/physics/quantum/src/qkd/protocols/mod.rs), and [NPA moment identification and exact SOS](../../crates/physics/quantum/src/qkd/npa.rs).
- Python: `.venv/bin/python -m pytest python/tests/test_quantum.py -q` runs the [binding regressions](../../python/tests/test_quantum.py). Run `.venv/bin/python demos/physics_gr_quantum.py` for the [physics and quantum demonstration](../../demos/physics_gr_quantum.py).
- The [extended quantum binding regressions](../../python/tests/test_dom_quantum.py) check phased fermion encodings, perturbation gaps, CCSD projections, Lindblad guards and stationary statuses, atomic ZX optimization, CSS logical pairs and distance, and numerical SDP/NPA witnesses.
- The [crate manifest](../../crates/physics/quantum/Cargo.toml) does not declare a quantum benchmark target. The oracle checks above are correctness tests, not timings.