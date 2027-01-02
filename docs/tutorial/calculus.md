# Calculus

In [Basic Operations](basic_ops.md), you rewrote expressions without changing
their meaning. Now you can use those expressions to describe rates of change,
accumulated quantities, and behavior near a point.

## Derivatives

Pass the expression and the variable to `diff`. For a higher derivative, give
the order as well.

```pycon
>>> import symrs as sr
>>> x = sr.S("x")
>>> f = x**3 + sr.sin(x)
>>> sr.diff(f, x)
```

$$
3x^2 + \cos(x)
$$

```pycon
>>> sr.diff(f, x, order=2)
```

$$
6x - \sin(x)
$$

## Integrals

Give `integrate` a variable to find a certified local antiderivative. SymRS
returns an expression without the arbitrary constant.

```pycon
>>> primitive = sr.integrate(x**2, x)
>>> primitive
```

$$
\frac{x^3}{3}
$$

```pycon
>>> primitive == sr.Q(1, 3) * x**3
True
>>> sr.diff(primitive, x) == x**2
True
```

`sr.Q(1, 3)` constructs an exact rational. For a definite integral, pass the
variable and both bounds together so SymRS checks the interval. Here `sr.pi`
keeps the upper bound exact.

```pycon
>>> sr.integrate(sr.sin(x), (x, 0, sr.pi))
```

$$
2
$$

To work on the positive half-line, simplify the integrand under a local
assumption first. `assuming` restores the previous facts on exit. Use this
primitive on $x>0$; for $x<0$ the integrand would simplify to $-x$.

```pycon
>>> with sr.assuming(x > 0):
...     positive_branch = sr.simplify(sr.sqrt(x**2))
>>> positive_branch == x
True
>>> sr.integrate(positive_branch, x) == x**2 / 2
True
```

For integration by parts, choose $u=x$ and pass $dv/dx=e^x$ as the second
argument. For a substitution, give the new variable a fresh name.

```pycon
>>> F = sr.integrate_by_parts(x, sr.exp(x), x)
>>> sr.diff(F, x).equals(x * sr.exp(x))
True
>>> u = sr.S("u")
>>> sr.substitute_integral(2*x * sr.cos(x**2), x, x**2, u) == sr.sin(x**2)
True
```

Use [`risch`](../math/calculus.md#distinguish-an-elementary-obstruction-from-a-missing-answer)
to tell a proof of non-elementarity from an unsupported input.

## Limits and series

A limit asks what an expression approaches, even when direct substitution is
not possible. Use `sr.oo` for $+\infty$.

```pycon
>>> sr.limit(sr.sin(x) / x, x, 0)
```

$$
1
$$

```pycon
>>> sr.limit((2*x + 1) / (x + 1), x, sr.oo)
```

$$
2
$$

`series` returns a Taylor polynomial, keeping terms through the requested
degree. It does not attach a remainder term.

```pycon
>>> sr.series(sr.sin(x), x, point=0, order=3)
```

$$
x - \frac{x^3}{6}
$$

Use `AsymptoticSeries` for a formal expansion around zero that can retain both
negative powers and a remainder. Here $O(x^2)$ marks where the omitted terms
begin.

```pycon
>>> expansion = sr.AsymptoticSeries.from_expr(sr.exp(x) / x, x, order=1)
>>> expansion.to_expr()
```

$$
\frac{1}{x} + 1 + \frac{x}{2} + O(x^2) \qquad (\text{where } x \neq 0)
$$

## Sums and transforms

`summation` takes a tuple like the one you used for integration, but its
integer bounds are both included. This adds the first four squares.

```pycon
>>> k = sr.S("k")
>>> sr.summation(k**2, (k, 1, 4))
```

$$
30
$$

A Laplace transform converts a time-domain expression to one in the transform
variable $s$. SymRS uses the one-sided transform and keeps its convergence
condition in the result. For this decaying exponential, convergence requires
$\operatorname{Re}(s) > -2$.

```pycon
>>> t, s = sr.symbols("t s")
>>> sr.laplace_transform(sr.exp(-2*t), t, s)
```

$$
\frac{1}{s + 2} \qquad \bigl(s + 2 \neq 0,\; \operatorname{Re}(s) > -2\bigr)
$$

The Fourier transform uses the kernel $e^{-2\pi i k x}$. With this
normalization, the Gaussian below transforms to a Gaussian of the same form.

```pycon
>>> sr.fourier_transform(sr.exp(-sr.pi*x**2), x, k)
```

$$
e^{-\pi k^2}
$$

Next: [Solvers](solvers.md), where you can use a derivative to write a
differential equation and solve it.
