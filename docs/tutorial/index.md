# Tutorial

SymRS lets you do mathematics in Python with symbols as well as numbers. You
can keep a fraction exact, expand a polynomial, or solve an equation without
choosing a numeric value for every variable first. This tutorial starts with
expressions and builds up to calculus, solving, and numerical work.

## Installation

Install the version of SymRS that goes with this tutorial. From a local
checkout, with Rust and `maturin` installed and a Python virtual environment
active, run:

```sh
maturin develop --release
```

To install the version currently on GitHub, you’ll need Git and a Rust
toolchain. Use pip, or use uv from your Python project:

```sh
pip install git+https://github.com/juliandzzz/symrs.git
```

```sh
uv add git+https://github.com/juliandzzz/symrs.git
```

The name `symrs` on public PyPI points to a different project. Plain
`pip install symrs` and `uv add symrs` do not install the package used here.

To try your installation, open Python and factor a polynomial:

```pycon
>>> import symrs as sr
>>> x = sr.symbols("x")
>>> sr.factor(x**2 - 1)
```

$$
(x - 1)(x + 1)
$$

## Where to go next

1. [Introduction and Gotchas](intro.md): create expressions and avoid common
   surprises with exact numbers and comparisons.
2. [Basic Operations](basic_ops.md): substitute, simplify, and rewrite expressions.
3. [Calculus](calculus.md): differentiate, integrate, and work with limits and series.
4. [Solvers](solvers.md): find solutions to equations and inequalities.
5. [Matrices and Numerics](matrices_numerics.md): work with matrices and evaluate
   symbolic results numerically.

To follow along, start at the top of each chapter and enter the lines marked
`>>>` into a Python or Jupyter session. Mathematical results are rendered
directly below each code cell in LaTeX (matching Jupyter’s `_repr_latex_()`
output); plain Python values (`True`, numbers, lists, exceptions) appear inline.
