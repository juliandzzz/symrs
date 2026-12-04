# Basic Operations

Once you have an expression, you can plug in values, change its form, or
apply rules of your own. Let’s start with two symbols:

```pycon
>>> import symrs as sr
>>> x, y = sr.symbols("x y")
```

## Substitution

Give `subs()` a dictionary mapping each symbol to its replacement. A
replacement can be a number or another expression. Substitution returns a
new expression without changing the original:

```pycon
>>> expr = x**2 + y
>>> sr.subs(expr, {x: 2, y: 1})
```

$$
5
$$

```pycon
>>> expr
```

$$
x^2 + y
$$

The replacements in a single dictionary happen simultaneously. Here $x$
becomes $y$, and the original $y$ becomes $1$. The newly inserted $y$ is
not replaced again:

```pycon
>>> sr.subs(x + y, {x: y, y: 1})
```

$$
y + 1
$$

## Simplification

What counts as simpler depends on what you want to do next. `simplify()`
is a good first try. `simplify_full()` tries more kinds of rewrites; here
it rationalizes a radical denominator that `simplify()` leaves in place:

```pycon
>>> sr.simplify((x + 1)**2 - x**2)
```

$$
2x + 1
$$

```pycon
>>> inverse_root = 1 / sr.sqrt(3)
>>> sr.simplify(inverse_root)
```

$$
\frac{1}{\sqrt{3}} \qquad (\text{where } \sqrt{3} \neq 0)
$$

```pycon
>>> sr.simplify_full(inverse_root)
```

$$
\frac{\sqrt{3}}{3} \qquad (\text{where } \sqrt{3} \neq 0)
$$

When you know what form you want, choose a more specific operation.

## Polynomials and fractions

Use `expand()` to multiply out a product or power. Use `factor()` to write a
polynomial as a product of factors; this can make its roots easier to see.

```pycon
>>> sr.expand((x + 1)**2)
```

$$
x^2 + 2x + 1
$$

```pycon
>>> sr.factor(x**2 - 1)
```

$$
(x - 1)(x + 1)
$$

For rational expressions, `together()` combines terms over a common
denominator, `cancel()` removes common factors, and `apart()` splits a
fraction into partial fractions in a chosen symbol:

```pycon
>>> sr.together(1/x + 1/y)
```

$$
\frac{x + y}{x y} \qquad (\text{where } xy \neq 0)
$$

```pycon
>>> cancelled = sr.cancel((x**2 - 1) / (x - 1))
>>> cancelled
```

$$
x + 1
$$

```pycon
>>> cancelled.conditions
[]
>>> sr.apart("1 / (x * (x + 1)**2)", x)
```

$$
\frac{1}{x} - \frac{1}{x + 1} - \frac{1}{(x + 1)^2} \qquad (\text{where } x \neq 0,\; x + 1 \neq 0)
$$

The original fraction in the `cancel()` example is undefined at $x = 1$.
The returned $x + 1$ does not record that exclusion. If the original domain
matters, keep track of it when you choose a transformation.

## Trigonometric expressions and radicals

Use `trigsimp()` for trigonometric identities and `radsimp()` to rationalize
radical denominators:

```pycon
>>> sr.trigsimp(sr.sin(x)**2 + sr.cos(x)**2)
```

$$
1
$$

```pycon
>>> sr.radsimp(1 / (sr.sqrt(2) + sr.sqrt(3)))
```

$$
\sqrt{3} - \sqrt{2} \qquad (\text{where } \sqrt{2} + \sqrt{3} \neq 0)
$$

## Local assumptions

You can give `simplify()` facts that hold for the calculation at hand. For
example, $|x| = x$ when $x > 0$. Put that fact in an `Assumptions` object
and pass it to the call that needs it:

```pycon
>>> magnitude = sr.abs(x)
>>> sr.simplify(magnitude)
```

$$
|x|
$$

```pycon
>>> facts = sr.Assumptions()
>>> facts.positive(x)
>>> sr.simplify(magnitude, assumptions=facts)
```

$$
x
$$

```pycon
>>> sr.simplify(magnitude)
```

$$
|x|
$$

The fact belongs to `facts`, not to `x`. A call without `facts` still has no
reason to assume $x$ is positive.

## Pattern rewriting

Use `replace()` when you want to replace parts of an expression that match
a pattern, rather than substitute a particular symbol. A symbol ending in
`_` acts as a wildcard in the pattern. In this example `u_` matches the
argument of each $f$ and carries it over to $g$:

```pycon
>>> f, g, u_ = sr.S("f g u_")
>>> expr = f(x) + f(x + 1) + y
>>> expr.replace(f(u_), g(u_))
```

$$
g(x) + g(x + 1) + y
$$

Use a `Transformer` to put several steps in order and reuse them. This one
expands first and then replaces calls to $f$:

```pycon
>>> rewrite = sr.Transformer().expand().replace(f(u_), g(u_))
>>> rewrite.apply((f(x) + 1)**2)
```

$$
g(x)^2 + 2g(x) + 1
$$

```pycon
>>> rewrite.apply(f(y) + x)
```

$$
x + g(y)
$$

Previous: [Introduction and Gotchas](intro.md) · Next: [Calculus](calculus.md)
