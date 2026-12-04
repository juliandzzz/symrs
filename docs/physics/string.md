# String Theory & Conformal Field Theory

Use `symrs.string` to compute worldsheet operator products, expand string amplitudes, or obtain periods and conformal blocks. Its symbolic and rational outputs are exact in the supported algebras. A series is exact through the order you request; it says nothing about omitted coefficients.

## Quick Start

Compute the first coefficients of the weight-four Eisenstein series and the modular discriminant. The series store powers as integer multiples of $1/24$ so that forms with fractional powers of $q$ use the same representation.

```python
from symrs.string import amplitudes

e4 = amplitudes.eisenstein_qseries(4, 48)
delta = amplitudes.modular_discriminant(48)
assert e4.terms() == [(0, 1), (24, 240), (48, 2160)]
assert delta.terms() == [(24, 1), (48, -24)]
```

$$
q=e^{2\pi i\tau},\qquad E_4(\tau)=1+240q+2160q^2+O(q^3),
\qquad \Delta(\tau)=q-24q^2+O(q^3).
$$

![The weight-four Eisenstein series and the normalized modular discriminant on the imaginary tau axis](../assets/figures/string.svg){ .domain-figure }

*The two panels evaluate $E_4(iy)$ and $\Delta(iy)/q$ from their exact $q$-series at $q=e^{-2\pi y}$. Both tend to one as $y$ increases, but their leading corrections have opposite signs.*

## Core Workflows

### Check a free-boson OPE and the bosonic BRST charge

Install the free current $J$ in an operator-product algebra. The keys of `ope` are pole orders. To test BRST nilpotency, construct the bosonic charge with matter central charge $c_m=26$ and check its residual.

```python
from symrs.string import cft

algebra = cft.OpeAlgebra()
current = cft.install_free_boson(algebra).field()
assert algebra.ope(current, current) == {2: cft.Field.one()}

brst_algebra = cft.OpeAlgebra()
brst = cft.bosonic_brst(brst_algebra, 26)
assert cft.brst_nilpotency_residual(brst_algebra, brst.charge).is_zero()
```

$$
J(z)J(w)\sim\frac{1}{(z-w)^2},\qquad
c_{\mathrm{tot}}=c_m-26=0\quad\Longrightarrow\quad Q_{\mathrm{BRST}}^2=0.
$$

### Compare open- and closed-string form factors

Generate the normalized Veneziano and Virasoro–Shapiro form factors as formal series. Each term records the two Mandelstam powers, a multiple-zeta index tuple, and a rational coefficient. `single_valued()` acts on those coefficients; it is not numerical analytic continuation.

```python
from fractions import Fraction
from symrs.string import amplitudes

open_string = amplitudes.veneziano(8)
closed_string = amplitudes.virasoro_shapiro(8)
assert open_string.terms(2) == [(1, 1, (2,), Fraction(-1))]
assert closed_string.terms(2) == []
assert open_string.single_valued() == closed_string
```

$$
F_{\mathrm{open}}(s,t;\alpha\prime)=1-\zeta(2)\,(\alpha\prime)^2st+O((\alpha\prime)^3),
\qquad \operatorname{sv}(\zeta(2))=0.
$$

### Compute periods and Hodge numbers for the quintic

Use the built-in reflexive polytope to compute $(h^{1,1},h^{2,1})$. The quintic Picard–Fuchs solver also gives the fundamental period around the large-complex-structure point $z=0$, with the constant term normalized to one.

```python
from symrs.string import geometry

quintic = geometry.LatticePolytope.quintic()
assert quintic.batyrev_hodge_numbers() == (1, 101)
assert quintic.polar_dual().batyrev_hodge_numbers() == (101, 1)
assert geometry.PicardFuchs.quintic().fundamental_period(3) == [1, 120, 113_400, 168_168_000]
```

$$
\varpi_0(z)=\sum_{n\geq 0}\frac{(5n)!}{(n!)^5}z^n.
$$

The `sugra`, `anomaly`, and `bootstrap` namespaces cover spinor and duality identities, Green–Schwarz factorization, and conformal-block or crossing checks. The module map below includes entry points for those calculations.

## Module Map & Reference

| Module | Python Namespace | Rust Source | Highlights |
| :--- | :--- | :--- | :--- |
| **Worldsheet CFT / VOA & BRST** | `cft` | `crates/physics/string/src/cft/` | Right-nested PBW normal-ordered products (`NO`), exact rearrangement & non-associativity defect, composite OPE engine, Jacobi checker, free boson/fermion, $bc$/$\beta\gamma$ ghosts (symbolic $\lambda$), Virasoro, $\mathcal{N}=1$ super-Virasoro, $W_3$, affine Kac–Moody + Sugawara, bosonic ($c_m=26$) & RNS ($c_m=15$) BRST nilpotency and finite-sector cohomology |
| **String Amplitudes, MZV & Modular Forms** | `amplitudes` | `crates/physics/string/src/amplitudes/` | Field-theory & $\alpha'$-deformed KLT momentum kernels, BCJ/KK relations, 4/5-point CHY scattering equations & residues, arbitrary-order Veneziano & Virasoro–Shapiro expansions, exact MZV shuffle/stuffle reduction (weight $\le 8$, depth $\le 2$ at 9–10), motivic $f$-alphabet coaction & single-valued projection $\mathrm{sv}$, $SL(2,\mathbb{Z})$ modular $q$-series ($E_2$–$E_{10}, \eta, \Delta, j, \theta_{2,3,4}$), Fay trisecant checker, and Modular Graph Forms ($C_{1,1,1}, C_{2,1,1}$) Laplace & cusp Laurent algebra |
| **10D/11D SUGRA, Clifford & Dualities** | `sugra` | `crates/physics/string/src/sugra/` | Arbitrary-$D$ antisymmetrized $\Gamma^{(p)}$ Wick products, traces & Hodge duality, $D \bmod 8$ spinor/charge-conjugation classification, general two-blade & contracted Fierz recoupling, explicit $16\times 16$ ($D=10$) and $32\times 32$ ($D=11$) matrix certifiers, 10D pure-spinor quadrics & Hilbert series, $t_8 F^4$ / $t_8 t_8 R^4$ contractions, Buscher T-duality / $O(d,d)$ (with native `symrs-diffgeom` adapter), and Type IIB $SL(2,\mathbb{R})$ S-duality |
| **Toric & Calabi–Yau Geometry** | `geometry` | `crates/physics/string/src/geometry/` | Reflexive lattice polytopes, polar duals, Batyrev Hodge numbers ($h^{1,1}, h^{2,1}, \chi$), star triangulations, Stanley–Reisner & Mori cones, triple intersection numbers $\kappa_{ijk}$ & $c_2 \cdot D_i$, 1-parameter Picard–Fuchs periods, mirror map, Yukawa couplings, and Gopakumar–Vafa instanton invariants ($n_1=2875, n_2=609250, \dots$) |
| **Green–Schwarz Anomalies** | `anomaly` | `crates/physics/string/src/anomaly/` | Exact $\hat{A}$, Hirzebruch $L$, and Chern character polynomials to degree 12, trace reductions for $SO/SU/Sp/E_6/E_7/E_8$, 10D Green–Schwarz $I_{12} = X_4 X_8$ certification ($SO(32)$, $E_8 \times E_8$), Type IIB gravitational anomaly cancellation, and 6D $\mathcal{N}=(1,0)$ anomaly factorization |
| **Conformal Bootstrap & Holography** | `bootstrap` | `crates/physics/string/src/bootstrap/` | Exact 1D/2D/4D Dolan–Osborn blocks, arbitrary-$d$ radial/Casimir expansions, crossing derivatives, Mellin amplitudes & Mack polynomials, GFF OPE sum rules, Fefferman–Graham $\mathrm{AdS}_{d+1}$ expansion & holographic Weyl anomaly ($d=2$ Brown–Henneaux, $d=4$ $a=c$), and polynomial-matrix SDP with certified 1D gap bound |

[Documentation index](../README.md) · [Rust crate](../../crates/physics/string/Cargo.toml) · [Python facade](../../python/symrs/string.py) · [Native binding](../../crates/python/src/domains/physics/string/mod.rs) · [Python tests](../../python/tests/test_string.py)

## Companion Upgrades

- **`symrs-tensor`**: $\mathbb{Z}_2$ Grassmann grading (`Grading::Bosonic`/`Fermionic`) with Koszul signs in Butler–Portugal canonicalization, plus `CovariantConnection` / `CovariantExpr` supporting torsionful $[\nabla_a, \nabla_b]$ commutators, Levi-Civita differential Bianchi, and manifold integration by parts (`integrate_by_parts`, `normalize_ibp`).
- **`symrs` Lie representations**: maximal regular embeddings `e7_to_e6_u1`, `e8_to_e7_su2`, `e8_to_e6_su3`, `e8_to_so16`, and `so10_to_pati_salam`.
- **`symrs-diffgeom`**: `DifferentialForm::require_metric(&MetricTensor)` semantic chart compatibility check.
