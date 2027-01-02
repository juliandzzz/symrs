# Quantum Field Theory

Use `symrs.qft` to count independent EFT operators, compile superspace actions into components, expand Seiberg–Witten periods, or integrate lattice gauge observables over Haar measure. These routines return exact integers, rational or algebraic expressions, and formal expansions. Exact coefficients do not remove the need to choose a truncation or specify the gauge-group rank.

## Quick Start

Count dimension-six operators of the Standard Model effective field theory (SMEFT) with one fermion generation. The Hilbert series counts operators modulo free equations of motion and integration by parts; it does not print explicit index contractions. The total counts Hermitian conjugates separately, whereas the baryon-conserving Warsaw basis keeps one representative per conjugate pair.

```python
from symrs.qft import hilbert

basis = hilbert.smeft_basis(6)
assert (basis.total, basis.baryon_conserving) == (84, 76)
assert basis.warsaw_representatives() == (42, 17)
```

$$
N_6=84,\qquad N_{6,\,\Delta B=0}=76=42+2\cdot17.
$$

![One-generation SMEFT operator counts at dimensions five, six, and seven, with baryon-conserving counts alongside totals](../assets/figures/qft.svg){ .domain-figure }

*The bars show how the exact counts change with operator dimension and distinguish all operators from the baryon-conserving subset. Hermitian conjugates are counted separately throughout.*

## Core Workflows

### Count Weyl and gravitino curvatures by parity

Use both chiralities of the Weyl tensor and of one Majorana gravitino curvature. The curvature is a Grassmann field of dimension $5/2$, distinct from the spin-$1/2$ field `FieldKind.weyl`. After imposing the free equations of motion, its jets have twice-spin labels and dimensions

$$
D^n\psi_L:(3+n,n),\qquad D^n\psi_R:(n,3+n),\qquad \Delta=\tfrac52+n.
$$

Pass twice the maximum dimension and read the counts as `(even, odd)`. These are operator counts modulo integration by parts **before** imposing supersymmetry Ward identities.

```python
from symrs.qft import hilbert

sides = (hilbert.Chirality.Left, hilbert.Chirality.Right)
fields = [hilbert.Field(hilbert.FieldKind.weyl_curvature(s)) for s in sides]
fields += [hilbert.Field(hilbert.FieldKind.gravitino_curvature(s)) for s in sides]
series = hilbert.hilbert_series_parity(fields, 28)
assert series.total_at_dimension_twice(28) == (52, 50)
assert hilbert.hilbert_parity_coefficient(fields, [1, 1, 1, 1], 1) == (0, 1)
```

The field order is $C_L,C_R,\psi_L,\psi_R$. The last assertion isolates the purely odd class $D C_L C_R \psi_L \psi_R$ at dimension ten. Reflection exchanges the helicities with $P^2=(-1)^F$: for a cycle of $k$ fermion pairs, the Grassmann sign $-1$ and the phase $(-1)^k$ give $(-1)^{k+1}$.

### Eliminate the auxiliary field of a chiral multiplet

Compile a chiral multiplet with canonical Kähler term and superpotential $W(z)=z^2+i z^3$. The superpotential input lists `(coefficient, powers)` terms, with each power tagged by its multiplet index; `(0, 1)` as a coefficient means $i$. Eliminate the auxiliary field to read off the exact scalar potential.

```python
from symrs import E
from symrs.qft import superspace

matter = superspace.ChiralMultiplet("z", E("0"))
kahler = superspace.KahlerFactor
action = superspace.compile_action(
    [matter],
    [(1, [(kahler.antichiral(0), 1), (kahler.covariant_chiral(0), 1)])],
    [(1, [(0, 2)]), ((0, 1), [(0, 3)])],
)
on_shell = action.eliminate_auxiliaries()
cp = superspace.ComponentPolynomial
z = cp.jet(matter.scalar())
zbar = cp.jet(matter.scalar(conjugate=True))
dw = z.scale(2) + z.pow(2).scale((0, 3))
dwbar = zbar.scale(2) + zbar.pow(2).scale((0, -3))
assert on_shell.scalar_potential.numerator == dw * dwbar
assert on_shell.scalar_potential.denominator == cp.one()
```

$$
V(z,\bar z)=|W\prime(z)|^2=(2z+3iz^2)(2\bar z-3i\bar z^2).
$$

### Inspect the pure $SU(2)$ Seiberg–Witten curve

Set $u=3$ and $\Lambda^2=2$. The discriminant of the cubic is nonzero, so the three branch points remain distinct. The period solver returns coefficients of the weak-coupling series, rather than evaluating an elliptic integral at a numerical point.

```python
from fractions import Fraction
from symrs.qft import seiberg_witten

curve = seiberg_witten.Su2Curve("3", Fraction(2))
assert curve.branch_points == [3, 2, -2]
assert curve.discriminant == 400
periods = seiberg_witten.su2_periods(3)
assert periods.electric[:3] == [1, Fraction(-1, 16), Fraction(-15, 1024)]
```

$$
y^2=(x-u)(x^2-\Lambda^4),\qquad \operatorname{disc}_x=4\Lambda^4(u^2-\Lambda^4)^2.
$$

### Average a fourth moment over the unitary group

List the matrix-entry indices separately for the two factors $U_{00}$ and the two factors $\overline{U}_{00}$. Use the symbolic-rank moment to read the rational function of $N$, or the fixed-rank routine to evaluate at a chosen group size.

```python
from fractions import Fraction
from symrs.qft import lattice

entries = [(0, 0)] * 2
moment = lattice.unitary_haar_moment_symbolic(entries, entries)
assert moment.numerator == [2]
assert moment.denominator == [0, 1, 1]  # constant term first
assert moment.evaluate(3) == lattice.unitary_haar_moment(3, entries, entries) == Fraction(1, 6)
```

$$
\int_{U(N)} |U_{00}|^4\,\mathrm d U=\frac{2}{N(N+1)}.
$$

### Symbolic Lattice QCD: subduction, Wick contractions, Lüscher quantization, and HMC force

Subduce continuum spin-$J^P$ states into octahedral double-group ($O_h^D$) and moving-frame little-group irreps, contract multi-hadron Grassmann operators into canonical quark-flow diagrams, form Lüscher finite-volume quantization blocks and NLO chiral perturbation theory shifts, and generate C99/Rust HMC gauge-force kernels.

```python
from symrs.qft import lattice

oh = lattice.CubicGroup((0, 0, 0), double_cover=True)
assert oh.order == 96
assert oh.subduce(twice_spin=4, parity=1) == {"Eg": 1, "T2g": 1}

zeta = lattice.luscher_zeta(0.5)
assert abs(zeta.value - 0.3120580475) < 1e-6

action = lattice.LoopGaugeAction.from_improvement((2, 2, 2, 2), lattice.GaugeAction.tree_symanzik())
force = action.force((0, 0, 0, 0), 0)
assert "void wilson_force(" in force.to_c(3, name="wilson_force")
```

$$
J^P = 2^+ \downarrow O_h^D = E_g \oplus T_{2g}, \qquad F_\mu(x) = -\frac{\beta}{N_c}\mathcal{P}_{\mathfrak{su}(N)}\!\left(U_\mu(x)\Sigma_\mu^\dagger(x)\right).
$$

## Module Map & Reference

| Module | Python Namespace | Rust Source | Highlights |
| :--- | :--- | :--- | :--- |
| **EFT Hilbert Series & SMEFT** | `hilbert` | `crates/physics/qft/src/hilbert/` | Exact Molien–Weyl / Haar character projection and plethystic exponential over connected 4D Lorentz $\times$ gauge groups (including parity for Weyl and gravitino curvatures and shift-symmetric scalars via `FieldKind.scalar(shift_symmetric=True)`) modulo free EOM and IBP, plus built-in SMEFT operator counting (`smeft`, e.g., 84 dim-6 / 76 baryon-conserving for $N_f = 1$) and torus integration (`torus`) |
| **4D $\mathcal{N}=1$ Superspace** | `superspace` | `crates/physics/qft/src/superspace/` | Exact Grassmann exterior polynomials in $(\theta^1, \theta^2, \bar\theta^1, \bar\theta^2)$ over $\mathbb{Q}(i)$, chiral/antichiral/Wess–Zumino vector superfields, $W_\alpha$/$\bar W_{\dot\alpha}$, $\sigma^\mu$/$\bar\sigma^\mu$ spinor identities, and F/D-term component-Lagrangian compilation (`compiler`) |
| **Seiberg–Witten & Nekrasov Instantons** | `seiberg_witten` | `crates/physics/qft/src/seiberg_witten/` | Pure 4D $\mathcal{N}=2$ $SU(2)$ Seiberg–Witten curve $y^2 = (x-u)(x^2 - \Lambda^4)$, exact weak-coupling periods $(a, a_D)$, mirror map, prepotential, and $SU(N)$ Nekrasov instanton fixed-point Young-diagram partition functions and SW limit |
| **Lattice QCD & Haar / Strong Coupling** | `lattice` | `crates/physics/qft/src/lattice/` | Exact $U(N)/SU(N)/O(N)$ Weingarten moments and Wilson/Creutz strong-coupling series; lattice perturbation theory (`GaugeAction`, `FermionAction`, Wilson/Symanzik/Iwasaki/DBW2, Clover/staggered/DWF/overlap, Watson integral & 1-loop matching); Grassmann quark/hadron Wick contractions (`wick_contract`); exact $O_h^D$ & little-group subduction (`CubicGroup`, `LatticeInterpolator`); Lüscher $Z_{lm}$, quantization blocks, threshold shifts & $SU(2)/SU(3)$ NLO ChPT; $SU(N)$ link Lie differentiation, HMC force & C99/Rust kernel codegen; ILDG/SciDAC LIME, Chroma XML & portable JSON/XML correlator exchange |

[Documentation index](../index.md) · [Rust crate](../../crates/physics/qft/Cargo.toml) · [Python facade](../../python/symrs/qft.py) · [Native binding](../../crates/python/src/domains/physics/qft/mod.rs) · [Python tests](../../python/tests/test_qft.py) · [Lattice QCD tests](../../python/tests/test_qft_lattice_qcd.py)
