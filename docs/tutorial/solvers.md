# Solvers

Sometimes you know an equation and want the values that make it true.
Choose a solver based on what you need back: separate assignments, a set of
real solutions, or an exact description of polynomial roots.

## Equations, sets, and roots

Use `Eq(left, right)` to write an equation. Python’s `==` compares two
expressions instead of building an equation. By default, `solve` returns a list of
dictionaries, one per solution. When you pass a bare expression, `solve`
sets it equal to zero.

```pycon
>>> import symrs as sr
>>> x, y = sr.symbols("x y")
>>> sr.solve(sr.Eq(x**2, 4), x)
```

$$
\bigl\{\, x = -2,\quad x = 2 \,\bigr\}
$$

For one equation in one variable, pass `values=True` to get the roots directly.
Use `radical_roots` for roots paired with their multiplicities. It takes
coefficients in ascending degree order, or an expression and variable. Explicit
facts passed through `assumptions=` take precedence over a surrounding `assuming` block.

```pycon
>>> sr.solve(x**2 - 4, x, values=True) == [-2, 2]
True
>>> sr.radical_roots([1, -2, 1]) == [(1, 2)]
True
```

For systems, keep the default dictionaries:

```pycon
>>> sr.solve([sr.Eq(x + y, 4), x - y], [x, y])
```

$$
\bigl\{\, x = 2,\; y = 2 \,\bigr\}
$$

Use `solveset` for a supported equation or inequality in one real variable
when its solution is best described as a set. Instead of listing numbers, this
example returns the open interval $(-2, 2)$. Ask the set directly whether
it contains a value.

```pycon
>>> interval = sr.solveset(x**2 < 4, x)
>>> interval.as_dict()["kind"]
'interval'
>>> interval.contains(0), interval.contains(2)
(True, False)
```

Likewise, `solveset` can represent a periodic family without enumerating it:
$\{n\pi : n \in \mathbb{Z}\}$.

```pycon
>>> zeros = sr.solveset(sr.Eq(sr.sin(x), 0), x)
>>> zeros.contains(sr.pi)
True
```

For a univariate polynomial with rational coefficients, `real_roots` isolates
the distinct real roots in increasing order and records their multiplicities.
Each root has an exact rational `interval`; here we round to three decimal
places only for display.

```pycon
>>> roots = sr.real_roots((x**2 - 2)**2 * (x + 1), x)
>>> [(round(float(root), 3), root.multiplicity) for root in roots]
[(-1.414, 2), (-1.0, 1), (1.414, 2)]
```

## Differential equations

For a supported linear ODE, write the unknown function as
`y(x)` and use [`diff`](calculus.md#derivatives) to form its derivative. Pass
the equation first and the applied function second. The `ics` mapping fixes
the initial value and, with it, the integration constant.

```pycon
>>> f = y(x)
>>> ode = sr.Eq(sr.diff(f, x) + f, 0)
>>> solution = sr.dsolve(ode, f, ics={y(0): 3})
>>> sr.simplify(solution.expr)
```

$$
3e^{-x}
$$

```pycon
>>> solution.verify()
True
```

`pdsolve` uses the same equation-first pattern. It supports unforced
constant-coefficient transport–reaction equations with initial data at time
zero of the form $A e^{k x}$, where $A$ and $k$ are exact rationals. The
unknown function takes space first and time second.

```pycon
>>> t, u = sr.symbols("t u")
>>> field = u(x, t)
>>> pde = sr.Eq(sr.diff(field, t) + 2*sr.diff(field, x) + 3*field, 0)
>>> solution = sr.pdsolve(pde, field, ics={u(x, 0): 5*sr.exp(x)})
>>> solution.expr
```

$$
5e^{x - 5t}
$$

```pycon
>>> solution.verify()
True
```

The equation-first solvers do not dispatch to the specialized methods. For
$y''+ay'+by=0$ with $a,b\in\mathbb{Q}(x)$, call
`symrs.ode.kovacic(a, b, x)` for a Liouvillian classification and,
when one exists, a local solution by quadrature. For example:

```pycon
>>> from symrs.ode import kovacic
>>> airy = kovacic(0, "-x", "x")
>>> airy.is_liouvillian, airy.solution is None
(False, True)
```

This says that the Airy equation has no Liouvillian solution, not that it has
no solutions. The [ODE guide](../math/ode.md) shows a local series for this
equation and explains how to use bounded Lie point-symmetry searches for
local first integrals and order reduction.

For PDE analysis, the [PDE guide](../math/pde.md) shows how to verify
a proposed density and flux on a solved PDE, construct a Noether current
from a first-jet Lagrangian and a proposed point symmetry, or build Hirota
tau terms for KdV and good Boussinesq. These are separate `symrs.pde` APIs,
not extra equation families accepted by `pdsolve`.

## Formulas and quantifiers

`Eq` means “equal to” and `Ne` means “not equal to”. Use `<` and `>` for
order comparisons, and `&` for “and”, `|` for “or”, and `~` for “not”. Put
parentheses around comparisons before combining them. A formula is not a
Python Boolean: `.solve()` asks whether a supported quantifier-free formula
has a satisfying real assignment.

```pycon
>>> outside = (x < -1) | (x > 1)
>>> candidate = sr.Eq(x**2, 1) & ~outside
>>> candidate.solve().status
'sat'
```

Use `forall` to ask whether a formula holds for every real value of a
variable. With no free variables left, `.decide()` can check its truth.

```pycon
>>> sr.forall(x, sr.Ne(x**2 + 1, 0)).decide().is_true
True
```

Use `exists` to ask whether some real value works. If a parameter remains
free, `.eliminate_quantifiers()` returns a condition on that parameter. Here
a real $x$ with $x^2 = a$ exists if and only if $a \ge 0$.

```pycon
>>> a = sr.S("a")
>>> condition = sr.exists(x, sr.Eq(x**2, a)).eliminate_quantifiers()
>>> condition.evaluate({a: -1}), condition.evaluate({a: 0})
(False, True)
```

Previous: [Calculus](calculus.md) · Next:
[Matrices and Numerics](matrices_numerics.md)
