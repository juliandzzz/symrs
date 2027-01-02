# Statistical Mechanics

Use `symrs.statmech` to compute equilibrium observables of integrable lattice models, expand perturbative renormalization-group flows, and analyze steady-state thermodynamics of finite Markov chains. Coefficients and symbolic identities are exact for the supported models; truncated series still omit higher orders and do not require Monte Carlo sampling.

## Quick Start

Compute the positive-branch spontaneous magnetization of the zero-field, ferromagnetic square-lattice Ising model in the thermodynamic limit. Pass the rational variable $s=\sinh(2J/(k_{\mathrm B}T))$, not the temperature or coupling itself. This makes the critical point $s=1$ exact.

```python
from fractions import Fraction
from symrs import rational
from symrs.statmech import integrable

assert integrable.spontaneous_magnetization(1).is_zero()
ordered = integrable.spontaneous_magnetization(2)
expected = rational(15, 16) ** Fraction(1, 8)
assert ordered.without_conditions() == expected.without_conditions()
```

$$
m(s)=\begin{cases}
0 & 0\le s\le 1,\\
(1-s^{-4})^{1/8} & s>1.
\end{cases}
$$

![Spontaneous magnetization of the zero-field square-lattice Ising model versus the hyperbolic-sine coupling](../assets/figures/statmech.svg){ .domain-figure }

*The curve is zero on the disordered side and rises continuously past the critical value $s=1$. Larger $s$ corresponds to lower temperature, where the magnetization tends to one.*

## Core Workflows

### Check the commuting transfer matrices of a spin chain

Use the XXX model’s rational vertex weights to check the Yang–Baxter equation. Then check transfer-matrix commutation on a periodic three-site chain, whose spin-$1/2$ Hilbert space has dimension eight.

```python
from symrs.statmech import integrable

model = integrable.VertexModel.Xxx
assert model.verify_yang_baxter()
assert model.verify_transfer_commutation(3)
assert [len(row) for row in model.transfer_matrix(3)] == [8] * 8
```

$$
R_{12}(u-v)R_{13}(u)R_{23}(v)=R_{23}(v)R_{13}(u)R_{12}(u-v),
\qquad [T(u),T(v)]=0.
$$

### Read a Wilson–Fisher epsilon expansion

Choose $n=1$ for the Ising universality class of the $O(n)$ model. In the library’s coupling normalization, the fixed-point expansion supplies the coefficients from $\epsilon^0$ upward, with $\epsilon=4-d$. Use the corresponding $\eta$ series to distinguish a perturbative estimate at $d=3$ from an exact three-dimensional exponent.

```python
from fractions import Fraction
from symrs.statmech import rg

point = rg.wilson_fisher().coordinates[0]
assert [c.subs({"n": 1}).as_rational() for c in point.coefficients] == [
    0, Fraction(1, 3), Fraction(17, 81),
]
eta = rg.wilson_fisher_exponents().eta
assert eta.to_expr("eps").subs({"n": 1, "eps": 1}).as_rational() == Fraction(1, 54)
```

$$
g_* = \frac{\epsilon}{3}+\frac{17\epsilon^2}{81}+O(\epsilon^3),
\qquad \eta = \frac{\epsilon^2}{54}+O(\epsilon^3).
$$

### Check detailed balance in a two-state jump process

Give the forward and reverse rates on one edge, from state $0$ to $1$ and back. The row-generator convention uses $\pi Q=0$ at stationarity. Here, the two stationary probability currents cancel and the entropy production vanishes.

```python
from fractions import Fraction
from symrs.statmech import noneq

chain = noneq.MarkovChain(2, [noneq.JumpChannel(0, 1, 2, 3)])
assert [p.as_rational() for p in chain.stationary_distribution()] == [Fraction(3, 5), Fraction(2, 5)]
assert chain.detailed_balance() == noneq.DetailedBalance.Satisfied
assert chain.stationary_entropy_production().total.is_zero()
```

$$
Q=\begin{pmatrix}-2&2\\3&-3\end{pmatrix},\qquad
\pi=\left(\frac35,\frac25\right),\qquad \pi_0Q_{01}=\pi_1Q_{10}.
$$

### Chemical Thermodynamics & Phase Stability

Use `thermodynamics.CubicEos` for exact van der Waals, Redlich–Kwong, Soave–Redlich–Kwong, and Peng–Robinson models. At fixed temperature, pressure, and composition, compare the real compressibility roots with $Z>B$ using outward bounds on their residual Gibbs energies. Root isolation alone does not establish a stable phase branch.

```python
from fractions import Fraction as F

from symrs import S
from symrs.numerics import RealBall
from symrs.statmech import thermodynamics as th

eos = th.CubicEos.VanDerWaals
branch = th.select_minimum_gibbs_root(eos, F(686, 2025), F(4, 45))
assert len(branch.alternatives) == 2
assert all(branch.minimum.gibbs_over_rt.upper < r.gibbs_over_rt.lower
           for r in branch.alternatives)

x = S("x")
model = th.ActivityModel.margules_two_suffix(1)
f = model.excess_gibbs_over_rt([x, 1 - x])
assert th.certify_binary_tpd(f, x, F(1, 2)).is_stable

solid = th.FusionProperties(500, 1200)  # T_m and fusion enthalpy / R, both in K
bracket = RealBall.from_bounds(F(49, 100), F(51, 100), precision=96)
eutectic = th.certify_binary_eutectic((solid, solid), x, f, bracket)
assert eutectic.mole_fraction.contains(F(1, 2))
assert eutectic.temperature.upper < solid.melting_temperature
```

For activity coefficients and Gibbs–Duhem, supply **all** ambient symbols before imposing normalization: with $f=g^E/(RT)$,

$$
\ln \gamma_i = f + \partial_i f - \sum_j x_j\partial_j f.
$$

For tangent-plane distance (TPD), instead eliminate the last mole fraction and pass the full normalized reference composition. A stable result covers the closed simplex; an unstable result provides an exact trial composition and a strictly negative TPD enclosure. An inconclusive calculation raises `ValueError` rather than reporting stability.

Eutectic certification requires a dimensionless excess model with fixed, temperature-independent parameters and a bracket on the first liquid mole fraction. The cocrystal variant also verifies undersaturation of the other pure solid. These models do not account for solid solutions, other compounds, or heat-capacity corrections.

## Module Map & Reference

| Module | Python Namespace | Rust Source | Highlights |
| :--- | :--- | :--- | :--- |
| **Integrable Lattice Models** | `integrable` | `crates/physics/statmech/src/integrable/` | Symbolic/rational Yang–Baxter equation checker (`yang_baxter`), XXX/XXZ vertex models and transfer-matrix commutation (`vertex`), coordinate/rapidity Bethe Ansatz equations, string states, small-chain exact diagonalization & finite-size gaps (`bethe`), and exact Onsager 2D Ising high/low-temperature series and spontaneous magnetization (`ising`) |
| **Perturbative RG & Landau Theory** | `rg` | `crates/physics/statmech/src/rg/` | Multi-coupling RG beta functions ($O(N)$, cubic, Gross–Neveu, Potts) (`flow`), fixed-point stability matrices (`stability`), $\epsilon$-expansion critical exponents (`critical`), and homogeneous sextic Landau free-energy / phase-boundary analysis (`landau`) |
| **Non-Equilibrium & Stochastic Thermodynamics** | `noneq` | `crates/physics/statmech/src/noneq/` | Finite-state Markov jump generators, Schnakenberg entropy production & tilted scaled cumulant generating functions (`markov`), Jarzynski/Crooks driven work relations (`work`), and Martin–Siggia–Rose–Janssen–De Dominicis (MSRJD) response actions via `symrs-sde` (`response`) |
| **Chemical Thermodynamics** | `thermodynamics` | `crates/physics/statmech/src/thermodynamics/` | Cubic EOS, fugacity coefficients, exact compressibility roots, certified Gibbs ordering, and liquid activity models with Gibbs–Duhem checks |
| **Phase Stability & Eutectics** | `thermodynamics` | `crates/physics/statmech/src/thermodynamics/phase_stability.rs` | Closed-simplex TPD proofs or strict negative witnesses, binary solid–liquid equations, and certified pure-solid and cocrystal eutectics |

[Documentation index](../index.md) · [Rust crate](../../crates/physics/statmech/Cargo.toml) · [Python facade](../../python/symrs/statmech.py) · [Native binding](../../crates/python/src/domains/physics/statmech/mod.rs) · [Python tests](../../python/tests/test_statmech.py) · [Thermodynamics tests](../../python/tests/test_thermodynamics.py)
