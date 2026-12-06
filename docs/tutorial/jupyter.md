# Jupyter & Interactive Use

SymRS is designed to be read as well as run. Expressions render as LaTeX in
Jupyter, matrices and solution containers follow the same display, and the
domain objects that describe graphs or proofs render as SVG or HTML. This
chapter shows the display controls, then walks through the
[flagship notebook](https://github.com/juliandzzz/symrs/blob/main/demos/symrs_demo.ipynb)
that combines exact algebra, integration, plotting, logic, quantum
circuits, reaction networks, and local distributed sweeps.

## Quick Start

Install the package in the kernel you will use, then start Jupyter from the
repository root:

```sh
maturin develop --release
uv run --group demos jupyter lab
```

Create a notebook and import SymRS. Call `init_printing()` once near the top.
It installs the rich display formatters for expressions, matrices, and the
containers returned by `solve` and `groebner`:

```python
import symrs as sr
from symrs import E, Eq, symbols

sr.init_printing()
x, y = symbols("x y")
(x + y) ** 3
```

$$
x^{3} + 3x^{2}y + 3xy^{2} + y^{3}
$$

The same expression can be formatted explicitly. `latex()` returns the LaTeX
string, `pretty()` returns a plain-text rendering, and `pprint()` writes that
rendering to standard output:

```python
print(sr.latex((x + 1) ** 3))
sr.pprint((x + 1) ** 3)
```

In a terminal, only the text form is shown. `init_printing()` changes nothing
about the mathematics; it selects how a rich front end displays the result.

## Algebra and LaTeX containers

`solve` returns one dictionary per solution. A system with two variables
therefore renders as a list of assignment mappings, not as a printed Python list:

```python
solutions = sr.solve([x + y - 3, x * y - 2], [x, y])
solutions
```

$$
\left[\,\{x: 1,\; y: 2\},\quad \{x: 2,\; y: 1\}\,\right]
$$

The result is an ordinary Python list of dictionaries, so it can be inspected
directly. With printing initialized, each expression in the mapping is
converted through the same LaTeX pipeline:

```python
solutions[0][x] + solutions[0][y]
```

$$
3
$$

A Gröbner basis is also container-shaped: a list of exact polynomials. Lex
order exposes a univariate eliminant first, followed by the relation that
recovers `x`:

```python
basis = sr.groebner([x**2 + y**2 - 5, x * y - 2], [x, y], order="lex")
basis
```

$$
\left[\,y^{4} - 5y^{2} + 4,\; x + \tfrac12 y^{3} - \tfrac52 y\,\right]
$$

Pass the same list to `sr.latex()` when you need the markup for a slide or a
paper instead of the notebook renderer:

```python
markup = sr.latex(basis)
```

## Step-by-step integration

Requesting `trace=True` changes `integrate` from returning a bare expression
to returning a `RuleIntegrateResult`. Its `trace` records the rule name, the
input expression, and the output of every successful step. `verify="both"`
certifies the final primitive by differentiation and by numerical sampling:

```python
result = sr.integrate(E("x^2 * exp(x)"), x, verify="both", trace=True)
result.expr
```

$$
e^{x}\left(x^{2} - 2x + 2\right)
$$

```python
[(step["rule"], step["input"], step["output"]) for step in result.trace]
```

The trace has two `monomial-times-exp-affine` steps followed by the
`exp-affine` exponential rule. The result object keeps the evidence
separate from the answer: `result.solved` says whether a primitive was
found, and `result.verified` says whether the requested checks passed.
A notebook can render the result object itself; it carries both LaTeX
and an HTML trace.

## Lambdify and plots

`lambdify(variables, expression)` compiles an exact expression to a NumPy
callable. The expression stays symbolic until the callable is invoked:

```python
from symrs import lambdify

T = sr.Symbol("T")
magnetization = E("(1 - sinh(2/T)^(-4))^(1/8)").without_conditions()
f = lambdify([T], magnetization)
f(2.0)
```

This is the Yang formula for the spontaneous magnetization of the
two-dimensional Ising model with unit coupling,

$$
m(T)=\left(1-\sinh(2/T)^{-4}\right)^{1/8},
\qquad T < T_c = \frac{2}{\operatorname{arsinh}(1)} \approx 2.269 ,
$$

and `m(T)=0` above `T_c`. The fractional power is evaluated on the real
branch; keep the plotting interval below `T_c` so the radicand stays
nonnegative.

`plot` accepts one expression or a list of expressions. It returns a
(figure, axes) pair; display the figure when `show=False`:

```python
fig, ax = sr.plot(
    magnetization,
    (T, 0.75, 2.26),
    points=400,
    title="2D Ising spontaneous magnetization",
    xlabel="T",
    ylabel="m(T)",
)
ax.set_ylim(0, 1.02)
fig
```

Pass `show=True` when you want SymRS to display the figure for you. Two
related helpers cover parametric curves and filled contours:

```python
import math
t = sr.Symbol("t")
fig, _ = sr.plot_parametric(
    sr.cos(t), sr.sin(t), (t, 0, 2 * math.pi),
    points=400, title="Unit circle",
)
fig

fig, _ = sr.plot_contour(
    x**2 - y**2, (x, -2, 2), (y, -2, 2),
    grid=120, levels=20, filled=True,
    title="Saddle contour",
)
fig
```

The plotting helpers require NumPy and Matplotlib. `lambdify` also
accepts a sequence of expressions and returns one callable result per
expression. Plotting does not affect the exact result: the symbolic
expression remains the source of truth.

## Gentzen proof trees and automata

Gentzen sequent proofs and automata are structural objects, so they render
as structure rather than as algebra. A `ProofTree` is a nested HTML
derivation; a `Dfa` is an SVG transition diagram:

```python
from symrs.logic import automata, sequent

F, L = sequent.Formula, sequent.SequentLogic
p = F.atom("p")
goal = sequent.Sequent.goal(F.imp(F.box(p), p))
proof = sequent.prove(goal, L.T)
proof
```

The proof object exposes `conclusion`, `rule`, and `premises`, so a notebook
can display the full derivation and a script can walk it:

```python
proof.rule, [premise.rule for premise in proof.premises]
```

Regular-language derivatives produce a reachable DFA. This language accepts
any number of `a` characters followed by one `β`:

```python
R = automata.Regex
language = R.concat([R.literal("a").star(), R.literal("β")])
dfa = language.to_dfa()
dfa
```

```python
dfa.state_count, dfa.is_match("aaaβ"), dfa.is_match("aaa")
# (3, True, False)
```

## Quantum circuits and ZX diagrams

`Circuit` and `ZxDiagram` both render as SVG. Build a Bell pair, inspect its
state, then translate it to ZX and simplify without changing its matrix:

```python
from symrs.quantum import Circuit

bell = Circuit(2)
bell.h(0)
bell.cnot(0, 1)
bell
```

$$
\lvert\Phi^{+}\rangle =
\frac{\lvert 00\rangle + \lvert 11\rangle}{\sqrt{2}}
$$

```python
diagram = bell.to_zx()
diagram.simplify()
diagram
```

```python
diagram.to_matrix() == bell.unitary()
# True
```

## Reaction networks

A mass-action network renders as a species–reaction graph. The example below
is abstract chemistry: species `A`, `B`, and `C` combine reversibly, so the
display shows the reaction edges and the exact rate equations:

```python
from symrs.crnt import ReactionNetwork

network = ReactionNetwork([("A+B -> C", "6/5"), ("C -> A+B", "1/2")])
network
```

```python
network.species
# ['A', 'B', 'C']

network.mass_action_odes()
# [Expr(-6/5*A*B + C/2), Expr(-6/5*A*B + C/2), Expr(6/5*A*B - C/2)]

network.conservation_laws()
# [Expr(B - A), Expr(A + C)]
```

The SVG is a view of the network, not a separate model. The same object
answers stoichiometric and steady-state questions through
`stoichiometric_matrix()`, `deficiency()`, and `conservation_laws()`.

## LocalCluster distributed sweeps

The batch functions in `symrs.distributed` run workloads on local Rust ranks.
They are the Python entry point to the same `LocalCluster` scheduler used by
the Rust examples, and they always return results in input order. Use
`ranks` for the number of workers and `chunk_size` for the number of items
assigned at a time:

```python
from symrs import distributed as dist

derivatives = dist.distributed_diff_batch(
    [x**3, x**2 + 1, sr.sin(x)], x, ranks=4, chunk_size=2
)
```

```python
derivatives
# [Expr(3*x**2), Expr(2*x), Expr(cos(x))]
```

A numerical sweep uses the same scheduler. Each rank compiles the expression
once and evaluates independent rows of the grid:

```python
temperatures = [[0.8], [1.2], [1.8], [2.2]]
values = dist.distributed_eval_grid(sr.exp(-T), [T], temperatures, ranks=4, chunk_size=1)
```

```python
values
# [0.44932896411722156, 0.30119421191220214, 0.16529888822158653, 0.11080315836233387]
```

For a sweep made of independent integrals, use
`distributed_integrate_batch`; partial and unsolved results are returned in
place rather than raised as transport errors. Keep the rank count and chunk
size positive, and choose chunks large enough to amortize rank-to-rank
transfers. A single rank performs the same operations without transfers.

## Display limits and troubleshooting

- `init_printing()` configures a rich front end. It does not change `str()`
  output or terminal sessions.
- `latex()` returns markup; wrap it in `IPython.display.Math` only when you
  need to render it inside your own layout. Bare SymRS objects already
  provide their LaTeX form.
- `ProofTree` renders as HTML. `Dfa`, `Circuit`, `ZxDiagram`, and
  `ReactionNetwork` render as SVG.
- Plotting needs NumPy and Matplotlib in the same environment as the kernel.
  In a headless session, select a non-interactive backend before importing
  `matplotlib`, or keep `show=False` and display or save the returned
  figure.
- The distributed functions are in-process local ranks. For multi-process
  work, use the `mpi_*` helpers with an existing mpi4py communicator.

Previous: [Matrices and Numerics](matrices_numerics.md) · Back to the
[Tutorial overview](index.md)
