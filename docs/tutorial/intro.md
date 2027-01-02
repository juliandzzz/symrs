# Introduction and Gotchas

With ordinary numerical code, you give variables numbers before you
calculate. With SymRS, you can leave a quantity unknown and work with the
expression it appears in. Let’s create two symbols:

```pycon
>>> import symrs as sr
>>> x, y = sr.symbols("x y")
>>> x + 2*y
```

$$
x + 2y
$$

```pycon
>>> sr.S("x", "y") == sr.symbols("x y") == (x, y)
True
```

`S("x")` creates a single `Symbol` without splitting, and `S("x", "y")`
creates a fixed-arity tuple. `symbols("x y")` splits whitespace- or
comma-separated names and always returns a tuple.
Use `**` for powers in Python expressions (and `^` or `**` inside `E(...)`).

### Interactive Shorthands

For concise REPL and notebook work, SymRS exports short top-level aliases alongside the standard PEP 8 names:

| Shorthand | Full Name | Example |
| :--- | :--- | :--- |
| `S(...)` | `Symbol(...)` / fixed-arity tuple | `x = S("x", positive=True)` or `x, y = S("x", "y")` |
| `E(...)` | `Expr(...)` / `parse(...)` | `E("x^2 + sin(x)/3")` |
| `Q(p, q)` | `rational(p, q)` | `x**2 + Q(1, 3)` |
| `M(...)` | `Matrix(...)` | `M([[x, Q(1, 2)], [0, y]])` |
| `N(val)` | exact float-to-rational coercion | `N(0.25)` |
| `T()` | `Transformer()` | `T().expand().replace(...)` |
| `from symrs.abc import ...` | predefined Latin & Greek `Symbol`s | `from symrs.abc import x, y, alpha, theta` |

## Keep numbers exact

Python evaluates the arguments to a function before it calls the function.
If you write `1 / 3` in Python, you already have a float. For an exact third,
use `Q(1, 3)` or put the fraction in a string for `E(...)` to parse:

```pycon
>>> 1 / 3
0.3333333333333333
>>> sr.Q(1, 3)
```

$$
\frac{1}{3}
$$

```pycon
>>> sr.E("1/3")
```

$$
\frac{1}{3}
$$

```pycon
>>> sr.E(1 / 3)
Traceback (most recent call last):
    ...
TypeError: cannot convert float to an expression
```

`E()` builds an expression from an exact number or parses an expression
string. `N()` also accepts a Python float. It records the exact binary
rational stored in the IEEE-754 float; it does not recover the decimal you
originally typed or turn a symbolic result into a float. Use a string when
the written decimal is the value you intend:

```pycon
>>> sr.E("0.1")
```

$$
\frac{1}{10}
$$

```pycon
>>> sr.N(0.1)
```

$$
\frac{3602879701896397}{36028797018963968}
$$

```pycon
>>> sr.E("0.1") + sr.E("0.2")
```

$$
\frac{3}{10}
$$

## Compare expressions or write equations

`==` asks whether two expressions have the same structure as SymRS represents
it. It returns a Python Boolean; it does not try every way of rewriting the
expressions to check whether they are mathematically equivalent. To write an
equation that you can pass to a solver, use `Eq()`:

```pycon
>>> left = (x + 1)**2
>>> right = x**2 + 2*x + 1
>>> left == right
False
>>> sr.Eq(left, right)
```

$$
(x + 1)^2 = x^2 + 2x + 1
$$

The operators `<`, `<=`, `>`, and `>=` build symbolic inequalities. Like an
equation, an inequality involving `x` is a statement to reason about, not a
Boolean to use directly in `if`:

```pycon
>>> bound = x < 3
>>> bound
```

$$
x < 3
$$

```pycon
>>> (x <= 3).op, (x > 3).op, (x >= 3).op
('<=', '>', '>=')
>>> bool(bound)
Traceback (most recent call last):
    ...
TypeError: a symbolic formula has no truth value; use &, |, ~, or decide()
```

## Constants

Use `pi` for $\pi$, `exp(1)` for Euler’s number $e$, and `I` for the
imaginary unit $i$. These are exact expressions, not Python floats or complex
numbers. Use `oo` and `-oo` for $+\infty$ and $-\infty$ in limits.

```pycon
>>> sr.simplify(sr.sin(sr.pi / 2))
```

$$
1
$$

```pycon
>>> e = sr.exp(1)
>>> sr.simplify(sr.log(e))
```

$$
1
$$

```pycon
>>> sr.complex_expand((1 + 2*sr.I) * (3 - 4*sr.I))
```

$$
11 + 2i
$$

```pycon
>>> sr.limit(1 / x, x, sr.oo)
```

$$
0
$$

## Watch for domain conditions

Dividing $x$ by $x$ gives $1$ only where $x \neq 0$. SymRS attaches a
domain condition (`DomainCondition`) to the result to record that restriction.
Read `.conditions` to inspect the restrictions programmatically:

```pycon
>>> ratio = x / x
>>> ratio
```

$$
1 \qquad (\text{where } x \neq 0)
$$

```pycon
>>> ratio.conditions
['nonzero(x)']
>>> ratio == 1
False
```

`without_conditions()` returns an expression without those restrictions; it
does not prove they are satisfied. Only drop them if you need the bare
formula and are keeping track of its domain separately.

```pycon
>>> bare = ratio.without_conditions()
>>> bare
```

$$
1
$$

```pycon
>>> bare.conditions
[]
>>> ratio.conditions
['nonzero(x)']
```

[Tutorial home](index.md) · Next: [Basic Operations](basic_ops.md)
