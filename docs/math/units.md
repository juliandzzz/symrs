# Dimensional Analysis & Natural Units

Use `symrs.units` to check a model before substituting numbers. Dimensions live in a separate environment: ordinary `Expr` arithmetic pays no per-operation cost for unit checks. Use `Quantity` instead when a value needs a unit and a conversion factor.

## Quick Start

A vehicle starts from rest and travels a distance $x$ in time $t$. Give the checker just the dimensions of distance and time. It can infer the missing dimension of the constant acceleration $a$ without changing the environment.

```pycon
>>> from symrs import Eq, Q, pi, symbols, units as u
>>> x, t, a = symbols("x t a")
>>> env = u.DimensionEnv({"x": u.LENGTH, "t": u.TIME})
>>> u.infer_dimension(x / t, env).resolved() == u.SPEED
True
>>> result = u.check_equation(x, a * t**2 / 2, env)
>>> result.inferred["a"].resolved() == u.ACCELERATION
True
>>> env.get("a") is None
True
```

$$
x=\tfrac12 at^2 \quad\Longrightarrow\quad [a]=\mathsf{L}\,\mathsf{T}^{-2}.
$$

The same calculation can recover powers of physical constants omitted in natural units. For a nonrotating, uncharged black hole, doubling the mass doubles the Schwarzschild radius and halves the Hawking temperature.

![Radius in metres rises with mass while temperature in kelvin falls on logarithmic axes](../assets/figures/units.svg){ .domain-figure }

Both curves use the restored expressions below with CODATA 2022 central values.

## Core Workflows

### Find dimensionless products with Buckingham $\Pi$

Give `buckingham_pi` the quantities in the order you want their exponents reported. Each column of the dimension matrix $D$ describes one quantity. A vector $p$ with $Dp=0$ gives a dimensionless product $\prod_i q_i^{p_i}$. Here each input set has just one independent group.

```pycon
>>> heat_capacity = u.SPEED**2 / u.TEMPERATURE
>>> conductivity = u.POWER / (u.LENGTH * u.TEMPERATURE)
>>> rho, v, L, mu, c, cp, k = symbols("rho v L mu c cp k")
>>> reynolds, = u.buckingham_pi([
...     (rho, u.MASS / u.VOLUME), (v, u.SPEED), (L, u.LENGTH), (mu, u.VISCOSITY)
... ])
>>> mach, = u.buckingham_pi([(v, u.SPEED), (c, u.SPEED)])
>>> prandtl, = u.buckingham_pi([(mu, u.VISCOSITY), (cp, heat_capacity), (k, conductivity)])
>>> reynolds.exponents, mach.exponents, prandtl.exponents
([1, 1, 1, -1], [1, -1], [1, 1, -1])
```

$$
\mathrm{Re}=\frac{\rho vL}{\mu},\qquad
\mathrm{Ma}=\frac{v}{c},\qquad
\mathrm{Pr}=\frac{\mu c_p}{k}.
$$

Read `reynolds.expression` to reuse the monomial. If you supply all seven quantities together, the returned basis need not use the familiar names or groupings.

### Scale a residual

Write $x=Xy$ and $t=\tau s$ in the constant-speed equation $x-vt=0$. Divide the residual by $X$, a length. The remaining coefficient $v\tau/X$ is dimensionless.

```pycon
>>> X, tau, y, s = symbols("X tau y s")
>>> env = u.DimensionEnv({"x": u.LENGTH, "X": u.LENGTH, "v": u.SPEED, "t": u.TIME, "tau": u.TIME})
>>> scales = [u.CharacteristicScale("x", "y", X), u.CharacteristicScale("t", "s", tau)]
>>> residual = u.nondimensionalize(Eq(x, v*t), scales, env, X)
>>> residual.conditions
['nonzero(X)', 'nonzero(tau)']
>>> residual.without_conditions().equals((y - v*tau*s/X).without_conditions())
True
```

The comparison checks the algebraic part only. Keep the original residual and its nonzero scale conditions for further calculations.

For a system, `nondimensionalize` checks all rows together and returns residuals in order. Pass a common `residual_scale` for equations with the same units, or pair each equation with its own scale:

```pycon
>>> rows = u.nondimensionalize([(Eq(x), X), (t, tau)], scales, env)
>>> [row.without_conditions() for row in rows] == [y, s]
True
```

### Convert quantities and distinguish measured constants

A `Unit` scale is relative to coherent SI. CODATA 2022 lookups return a `Quantity` or `None` for an unknown name. An exact representation of a measured central value does not make the measurement exact.

```pycon
>>> cm = u.Unit("cm", u.LENGTH, 1, 100)
>>> u.Quantity(150, cm).si_value == Q(3, 2)  # 1.5 metres
True
>>> u.codata("c").si_value == 299792458
True
>>> u.codata("c", uncertainty=True).si_value == 0
True
>>> u.codata("G", uncertainty=True).si_value != 0
True
```

### Restore constants in a natural-unit formula

Start with $2M$ and $1/(8\pi M)$, declaring only the dimension of $M$. The target dimension determines which powers of the allowed constants to insert.

```pycon
>>> M, G, hbar, k_B = symbols("M G hbar k_B")
>>> env = u.DimensionEnv({"M": u.MASS})
>>> constants = ["hbar", "c", "G", "k_B"]
>>> radius = u.restore_natural_units(2*M, u.LENGTH, env, constants)
>>> hawking = u.restore_natural_units(1/(8*pi*M), u.TEMPERATURE, env, constants)
>>> radius.without_conditions().equals((2*G*M/c**2).without_conditions())
True
>>> expected = hbar*c**3 / (8*pi*G*k_B*M)
>>> hawking.without_conditions().equals(expected.without_conditions())
True
```

$$
r_s=\frac{2GM}{c^2},\qquad T_H=\frac{\hbar c^3}{8\pi G k_B M}.
$$

Restoration requires a unique solution for the powers. Dimensions alone cannot recover the factor $2$ or $8\pi$, so keep dimensionless factors in the input.

## Module Map & Reference

| Task | `symrs.units` entry points |
| :--- | :--- |
| Use immutable `Dimension` values | `DIMENSIONLESS`, `LENGTH`, `MASS`, `TIME`, `CURRENT`, `TEMPERATURE`, `AMOUNT`, `LUMINOUS_INTENSITY`. |
| Use derived dimensions | `AREA`, `VOLUME`, `SPEED`, `ACCELERATION`, `FORCE`, `ENERGY`, `POWER`, `PRESSURE`, `FREQUENCY`, `VISCOSITY` (dynamic viscosity). |
| Define axes | `Dimension.base`, `Dimension.custom`, `Dimension.dimensionless`; exponents are exact rationals. |
| Check an expression or equation | `DimensionEnv`, `infer_dimension`, `check_equation`. Inspect `DimensionInference.dimension.parameters` before calling `resolved()` on an underdetermined result. |
| Diagnose incompatible terms | `DimensionMismatch.expression`, `.expected`, `.actual` identify the conflicting constraint. |
| Change scales | `buckingham_pi`, `CharacteristicScale`, `nondimensionalize(target, scales, env, ...)`. |
| Work in SI | `Unit`, `Quantity.in_unit`, `codata(name, *, uncertainty=False)`, `restore_natural_units`. |

[Python API](../reference/units/index.md) · [Rust dimensional analysis](../../crates/symrs/src/math/structures/units/mod.rs) · [Python examples and tests](../../python/tests/test_units.py)

[Documentation Index](../index.md)
