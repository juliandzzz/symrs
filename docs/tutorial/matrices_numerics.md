# Matrices and Numerics

SymRS can keep a matrix or polynomial exact while you work on the algebra.
When you need numerical values instead, you can compile an expression once
and then evaluate it at many points.

## Exact matrices

Build a `Matrix` (or shorthand `M`) from its rows. The entries can be symbolic
expressions as well as numbers. Notice that an inverse with rational entries
stays exact.

```pycon
>>> import symrs as sr
>>> A = sr.Matrix([[0, 2], [1, 3]])
>>> A.det()
```

$$
-2
$$

```pycon
>>> A.inv()
```

$$
\begin{bmatrix} -\frac{3}{2} & 1 \\ \frac{1}{2} & 0 \end{bmatrix}
$$

`rref` returns the reduced row-echelon form and a tuple of zero-based pivot
columns. The second row here reduces to zero, leaving only one pivot.

```pycon
>>> reduced, pivots = sr.Matrix([[1, 2, 3], [2, 4, 6]]).rref()
>>> reduced
```

$$
\begin{bmatrix} 1 & 2 & 3 \\ 0 & 0 & 0 \end{bmatrix}
$$

```pycon
>>> pivots
(0,)
```

`lu` returns two triangular factors and a row permutation. The product
`lower @ upper` recovers the rows of `A` in that order, not necessarily in
the original order.

```pycon
>>> lower, upper, permutation = A.lu()
>>> permutation
(1, 0)
>>> (lower @ upper).to_list() == [A.to_list()[i] for i in permutation]
True
```

`eigenvals` maps each exact eigenvalue to its algebraic multiplicity.

```pycon
>>> sr.Matrix.diag(2, 2, -1).eigenvals()
```

$$
\bigl\{\, -1 : 1,\quad 2 : 2 \,\bigr\}
$$

`N.exp(t)` computes the matrix exponential $e^{t N}$, not an entrywise
exponential. In this example $N^2 = 0$, so only the identity and the linear
term remain.

```pycon
>>> t = sr.symbols("t")
>>> N = sr.Matrix([[0, 1], [0, 0]])
>>> N.exp(t)
```

$$
\begin{bmatrix} 1 & t \\ 0 & 1 \end{bmatrix}
$$

## Polynomials and Gröbner bases

Use `polynomial` to turn an expression into a `Polynomial` in specified
variables. You can ask for its degree in a particular variable, and use
`to_expr()` when you want an ordinary expression again.

```pycon
>>> x, y = sr.symbols("x y")
>>> p = sr.polynomial(x**2 + x*y + 1, [x, y])
>>> p.degree(x), p.degree(y)
(2, 1)
>>> p.diff(x)
```

$$
2x + y
$$

For a system of polynomial equations, a Gröbner basis can make elimination
easier. The lexicographic order with $x$ first exposes a polynomial in $y$
alone. The original equations and the basis have the same common zeros.

```pycon
>>> basis = sr.groebner([x + y - 3, x*y - 2], [x, y], order="lex")
>>> basis
```

$$
\bigl[\, y^2 - 3y + 2,\quad x + y - 3 \,\bigr]
$$

## Repeated numerical evaluation

For one expression, `.compile([x, y])` creates a `CompiledExpr` for
double-precision evaluation. The order you declare is the order of the
coordinates in `eval_point` and in each row passed to `eval_rows`.

```pycon
>>> f = x**2 + 2*y
>>> compiled = f.compile([x, y])
>>> compiled.eval_point([3, 4])
17.0
>>> compiled.eval_rows([[0, 1], [3, 4]])
[2.0, 17.0]
```

If you need several outputs at each point, build an `Evaluator` with
`Expr.evaluator_multiple`. It can share common subexpressions across outputs.

```pycon
>>> evaluator = sr.Expr.evaluator_multiple([f, f - x], [x, y])
>>> [float(value) for value in evaluator([3, 4])]
[17.0, 14.0]
```

## Batch symbolic operations

One expression at many points is a numerical batch. For one symbolic
operation on many expressions, use functions such as `batch_diff` and
`batch_expand`. They release Python’s global interpreter lock (GIL) during
computation and use Rayon for large batches, while keeping results in input
order. Small batches run serially.

```pycon
>>> powers = [x**n for n in range(1, 129)]
>>> derivatives = sr.batch_diff(powers, x)
>>> len(derivatives)
128
>>> derivatives[:3]
```

$$
\bigl[\, 1,\quad 2x,\quad 3x^2 \,\bigr]
$$

## Working with SymPy

With SymPy installed, use `from_sympy` and `to_sympy` to move supported
expressions between the libraries. The rational number and the symbol’s
declared assumption survive this round trip. Other domain conditions carried
by SymRS expressions are not encoded in the returned SymPy expression.

```pycon
>>> import sympy as sp
>>> z = sp.Symbol("z", positive=True)
>>> original = z + sp.Rational(1, 3)
>>> converted = sr.from_sympy(original)
>>> sr.to_sympy(converted) == original
True
```

Previous: [Solvers](solvers.md) · Back to the [Tutorial overview](index.md)
