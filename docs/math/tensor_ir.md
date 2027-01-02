# Symbolic Tensor Shapes & Automatic Differentiation

Use `symrs.tensor_ir` to contract and differentiate arrays before choosing their sizes. A `DimExpr` describes an axis length, not a physical [dimension](units.md). For index symmetries such as antisymmetry or the Bianchi identity, use [abstract-index tensor algebra](tensor_algebra.md).

## Quick Start

Form a Gram matrix for $n$ observations with two features each. The two factors share label `2`, the feature axis. Omit it from the output to sum over features. Bind $n$ and the entries only when you want a concrete answer.

```pycon
>>> from symrs.tensor_ir import DimExpr, TensorBindings, TensorExpr
>>> n = DimExpr("n")
>>> X = TensorExpr.variable("X", [n, 2])
>>> gram = TensorExpr.einsum([(X, [0, 2]), (X, [1, 2])], [0, 1])
>>> gram.axes == [n, n]
True
>>> env = TensorBindings({"n": 2})
>>> env.bind_matrix(X, [[1, 2], [3, 4]])
>>> env.matrix(gram) == [[5, 11], [11, 25]]
True
>>> env.matrix(gram) == env.matrix(X.matmul(X.transpose()))
True
```

$$
G_{ij}=\sum_{k=1}^2 X_{ik}X_{jk},\qquad G=XX^{\mathsf T}.
$$

A tensor derivative adds axes to the output. For a three-class softmax $p$, the first column of its Jacobian tells you how **all three** probabilities change as you vary only the first logit.

![Softmax probabilities and their derivatives as the first logit varies, with the other logits fixed at zero and minus one](../assets/figures/tensor_ir.svg){ .domain-figure }

The derivative curves sum to zero at every point because the probabilities sum to one.

## Core Workflows

### Differentiate a matrix expression

For a square matrix with positive determinant, $\nabla_X\log\det X=X^{-\mathsf T}$. Check this identity at the positive definite Gram matrix above. Differentiate with respect to a **variable**, then supply the entries through the bindings.

```pycon
>>> A = TensorExpr.variable("A", [n, n])
>>> env.bind_matrix(A, env.matrix(gram))
>>> grad = A.logdet().gradient(A)
>>> env.matrix(grad) == env.matrix(A.inverse().transpose())
True
>>> env.matrix(A.matmul(A.inverse())) == [[1, 0], [0, 1]]
True
```

`inverse()` requires a nonsingular matrix. A Gram matrix is singular if its rows of observations are linearly dependent; shape compatibility alone does not establish invertibility.

### Choose a Jacobian or a directional product

For a residual $r_i=x_i^2-1$ and loss $f=\sum_i r_i^2$, the gradient has the shape of $x$. The Hessian adds a second copy of those axes. Use `hvp` when you only need $H v$.

```pycon
>>> x = TensorExpr.variable("x", [n])
>>> v = TensorExpr.ones(x.axes)
>>> r = x.hadamard(x) - v
>>> loss = r.squared_norm()
>>> env.bind(x, [2, 3])
>>> env.matrix(r.jacobian(x)) == [[4, 0], [0, 6]]
True
>>> env.evaluate(loss.gradient(x)) == [24, 96]
True
>>> env.evaluate(loss.hvp(x, v)) == [44, 104]
True
>>> env.matrix(loss.hessian(x)) == [[44, 0], [0, 104]]
True
>>> planned, cost = r.cross_country(x, {"n": 2})
>>> env.matrix(planned) == env.matrix(r.jacobian(x))
True
```

`cross_country` uses concrete sizes to choose an order for composing local Jacobians. `cost.work` estimates multiply-adds for that composition, excluding the local derivatives. It is not a timing measurement.

### Differentiate a classification loss

`softmax(1)` normalizes each row. Here two observations have equal logits and opposite labels. `categorical_cross_entropy` sums the losses, so the logit gradient is the probability matrix minus the one-hot targets, without a batch divisor.

```pycon
>>> from symrs import Q, ml
>>> logits = TensorExpr.variable("L", [2, 2])
>>> env.bind(logits, [0, 0, 0, 0])
>>> half = Q(1, 2)
>>> env.evaluate(logits.softmax(1)) == [half] * 4
True
>>> loss = ml.categorical_cross_entropy(logits, TensorExpr.delta(2), class_axis=1)
>>> env.matrix(loss.gradient(logits)) == [[-half, half], [half, -half]]
True
```

### Keep attention heads independent

`batched_attention` matches the leading axes and contracts over the feature axis. With two heads, one query per head and zero query values, each output is the mean of that head’s two values.

```pycon
>>> query = TensorExpr.variable("Q", [2, 1, 1])
>>> key = TensorExpr.variable("K", [2, 2, 1])
>>> value = TensorExpr.variable("V", [2, 2, 1])
>>> env.bind(query, [0, 0])
>>> env.bind(key, [0, 2, 4, -2])
>>> env.bind(value, [1, 5, 7, 3])
>>> output = ml.batched_attention(query, key, value)
>>> env.evaluate(output) == [3, 5]
True
>>> env.evaluate(output.sum_all().gradient(query)) == [2, 6]
True
```

For a residual layer, `activation=2` squares each hidden entry. The output $X+(XU)^{\odot 2}D$ has the same shape as $X$.

```pycon
>>> up = TensorExpr.from_matrix([[1], [-1]])
>>> down = TensorExpr.from_matrix([[5, 7]])
>>> layer = ml.residual_mlp(X, up, down, activation=2)
>>> env.matrix(layer) == [[6, 9], [8, 11]]
True
```

## Module Map & Reference

| Task | Entry points |
| :--- | :--- |
| Describe shapes | `DimExpr`, also used by `symrs.ml.dims`. Scalars have no axes. |
| Contract axes | `TensorExpr.einsum`, `matmul`, `transpose`, `trace`. Every input label absent from the output is summed. |
| Differentiate | `gradient`, `jacobian`, `hessian`, `jvp`, `vjp`, `hvp`. Derivative axes follow output axes. |
| Plan and evaluate | `cross_country`, `ContractionCost`, `TensorBindings` (Rust also exposes `ContractionPlanner::pareto` / `::greedy` over `DimExpr`). `evaluate` returns a flat row-major list, even for a scalar; `matrix` returns rows. Rebind variables after changing their shapes. |
| Compose objectives | [Machine learning](../cs/ml.md): `batched_attention`, `categorical_cross_entropy`, `residual_mlp`. |

[Python API](../reference/tensor_ir/index.md) · [Rust tensor IR](../../crates/symrs/src/math/structures/tensor_ir/mod.rs) · [Python examples and tests](../../python/tests/test_tensor_ir.py)

[Documentation Index](../index.md)
