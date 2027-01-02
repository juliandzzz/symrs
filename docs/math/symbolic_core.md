# Symbolic Core

Use SymRS expressions to manipulate exact formulas without turning them into floating-point numbers. Rewrite a chosen pattern wherever it appears, keep track of where an expression is defined, or use the separate Boolean tools to check which combinations of true-or-false statements are possible.

## Quick Start

Expand the square and then rename every call to `f`. The wildcard `u_` stands for the argument, so the rule leaves that part unchanged.

```pycon
>>> from symrs import S
>>> x, f, g, u = S("x", "f", "g", "u_")
>>> source = (f(x) + 1)**2
>>> source.expand().replace(f(u), g(u))
```

$$
1+2g(x)+g(x)^2
$$

![Expression tree and shared expression graph, with a wildcard rewrite and a nonzero guard](../assets/figures/core_rewriting.svg){ .domain-figure }

The shared node represents both occurrences of $f(x)$ after expansion; the rewrite changes their head to $g$, and expressions can carry domain conditions independently.

## Core Workflows

### Keep track of where a formula is defined

Dividing a symbol by itself simplifies the value to one, but division by zero is still invalid. Check `.conditions` to see the restrictions that travel with the simplified expression. Removing them explicitly drops that information.

```pycon
>>> quotient = x / x
>>> quotient
```

$$
1\quad\text{provided }x\ne0
$$

```pycon
>>> quotient.conditions
['nonzero(x)']
>>> quotient.without_conditions() == 1
True
```

### Rationalize a denominator and find a minimal polynomial

Use `Q` to build exact rational powers. `radsimp` handles more than square roots: for $c=y^{1/3}$, multiply $x+c$ by $x^2-xc+c^2$ to obtain $x^3+y$. Inspect the conditions on the returned expression before using the rationalized denominator.

```pycon
>>> import symrs as sr
>>> a, b, x, y = sr.symbols("a b x y")
>>> c = y**sr.Q(1, 3)
>>> rationalized = sr.radsimp(a / (x + c))
>>> sr.denom(rationalized).without_conditions().equals(x**3 + y)
True
>>> "nonzero(x + y^(1/3))" in rationalized.conditions
True
```

`minimal_polynomial` treats the remaining symbols as parameters. Choose a fresh indeterminate: for $\sqrt a + \sqrt b$ the polynomial over $\mathbb{Q}(a,b)$ has degree four.

```pycon
>>> p = sr.minimal_polynomial(sr.sqrt(a) + sr.sqrt(b), x)
>>> p.expand() == (x**4 - 2*(a + b)*x**2 + (a - b)**2).expand()
True
```

See the [calculus tutorial](../tutorial/calculus.md) for local sign facts and [interactive use](../tutorial/jupyter.md) for cooperative deadlines.

### Match only the operands you want

A condition can select a positive numeric summand rather than any matching piece. The optional `rest_` capture lets the pattern also match when there is no other term.

```pycon
>>> from symrs.core import AtomType
>>> pack, fragment, rest = S("pack", "fragment_", "rest_")
>>> pattern = pack(fragment + rest.opt())
>>> positive = fragment.req_type(AtomType.Num) & fragment.req_gt(0)
>>> pack(x + 3).replace(pattern, pack(rest), cond=positive)
```

$$
\operatorname{pack}(x)
$$

```pycon
>>> pack(x - 3).replace(pattern, pack(rest), cond=positive) == pack(x - 3)
True
```

### Combine rewrites with symbol rules

Use a `Transformer` when the same sequence of steps should be applied to multiple expressions. Here a registry tells the pipeline that swapping the two arguments of `bracket` changes its sign.

```pycon
>>> from symrs.core import SymbolRegistry
>>> from symrs.simplification import T
>>> y, bracket = S("y", "bracket")
>>> registry = SymbolRegistry()
>>> registry.register("bracket", antisymmetric=True)
>>> pipeline = T().replace(f(u), u).canonicalize(registry)
>>> pipeline(bracket(f(y), x) + bracket(x, x))
```

$$
-\operatorname{bracket}(x,y)
$$

### Check a Boolean rule

Keep true-or-false variables separate from symbolic numbers. This policy allows exactly one of local or remote access and requires a token for remote access.

```pycon
>>> from symrs.logic import BoolExpr, all_models, entails
>>> local, remote, token = (BoolExpr.var(k) for k in ("local", "remote", "token"))
>>> policy = (local ^ remote) & remote.implies(token)
>>> len(all_models(policy))
3
>>> entails(policy & ~token, local)
True
```

<a id="python-api"></a>

## API at a Glance

| Python entry point | Use it to… |
| --- | --- |
| `symrs.S`, `symrs.symbols`, `symrs.Expr`, `symrs.Q`, `symrs.rational` | Create exact symbols, expressions, and rational numbers. |
| `symrs.Expr.subs`, `.simplify`, `.expand`, `.conditions` | Replace variables, simplify or expand an expression, and inspect its domain. |
| `symrs.Expr.match`, `.replace`, `.replace_multiple` | Find patterns or replace matching parts of an expression. |
| `symrs.core.SymbolRegistry`, `symrs.simplification.Transformer` | Declare symbol properties and build reusable transformation pipelines. |
| `symrs.Eq`, `symrs.Ne`, `symrs.exists`, `symrs.forall` | Build symbolic relations and quantified formulas; `==` still tests structural equality. |
| `symrs.logic.BoolExpr`, `.satisfiable`, `.all_models`, `.entails` | Check or enumerate Boolean assignments. |
| `symrs.logic.simplify_logic`, `.sop_form`, `.pos_form` | Minimize small formulas or build forms from truth-table rows. |

## Guarantees, Internals & Verification

The [`symrs-core` crate](../../crates/core/) owns exact expressions, rewriting, and pipelines; the [`symrs` facade](../../crates/symrs/) owns propositional logic.

??? info "Mathematical contracts and limits"

    **Exact values and domains.** `Expr` is an immutable reference-counted DAG; cloning
    an expression shares its node, but separately constructed equal expressions need not
    share storage. `ExprView` distinguishes reduced arbitrary-precision rationals, symbols,
    n-ary sums and products, integer and real rational powers, and function applications.
    Sums and products flatten, collect exact coefficients or exponents, and order operands
    deterministically. Normalization is not expansion or a general equality decision.

    `DomainCondition` is either `NonZero(expr)` or a named predicate with expression arguments.
    Constructors accumulate and deduplicate restrictions, including those of condition operands.
    For example, `x * x⁻¹` has value `1` subject to `x ≠ 0`; it is not structurally equal to
    unguarded `1`. An unknown base to the zero or a negative integer power requires a nonzero
    base; known `0` to a nonpositive power is an error. Real rational powers reduce the
    exponent before applying its branch restrictions: a negative base with an even reduced
    denominator is invalid, and nested powers are not blindly flattened. Core preserves named
    predicates but leaves their interpretation to the owning mathematical package.

    **Symbols and attributes.** `SymbolRegistry` resolves `namespace::name`, aliases, and tags.
    Unqualified lookup tries exact names/aliases, then ordered default namespaces, then a unique
    canonical identity among matching local names. Unknown or ambiguous names stay unchanged.
    Canonicalization flattens `Flat` heads, distributes `Linear` heads, extracts scalars, and
    normalizes symmetric, antisymmetric, or cyclic argument order. Antisymmetry applies
    permutation parity and vanishes on repeated arguments. The symmetry declarations are alternatives.

    **Search and rewrites.** Registry-aware occurrence matching treats sums and products as
    associative-commutative (AC), so a scalar capture can group operands. Conditions filter
    complete assignments, so a failed condition need not end the search. Repeated captures
    must agree; alternation tries branches in order. Sequence captures in argument lists use
    longest-first matching unless marked non-greedy. Optional captures bind a default for absent operands:
    the Rust helpers use `0` for addition and `1` for factors or exponents.

    `MatchLimits` defaults to 20,000 search states and depth 256 per attempt. Matching limits
    are separate from traversal levels (`min_level`, inclusive `max_level`, root zero). Rust reports
    `MatchError::ResourceLimit` rather than a miss; Python occurrence matching and rule-spec
    replacement surface exhaustion as `ValueError`.
    An exception is plain `Expr.replace` with default options, no condition and a non-sequence
    wildcard: its bottom-up compatibility path treats a matcher error as no replacement at that
    node. Supply a restriction or a nondefault level bound when exhaustion must be observable.

    The `RewriteRuleSpec` driver replaces outermost accepted sites; simultaneous rules are tried
    in their supplied order at each site. The lower-level `rewrite_bottom_up` preserves source
    guards but does not prove a caller-written rule is sound. `AlgebraicRewrite` explicitly strips
    guards throughout and leaves domain validity to the caller. Core `rewrite::simplify` reports
    `converged = false` if it uses all allowed passes without establishing a fixed point. Python
    `Expr.replace(..., repeat=True)` raises `RuntimeError` on its 1,024-pass nonconvergence
    guard; `Transformer.repeat` instead returns the last result at its configured cap.

    **Pipeline execution.** Transformers are immutable and compose in order.
    `map_terms` maps summands using Rayon from 32 terms by default, then rebuilds the sum in
    canonical order; non-sums are treated as one term. Use pure predicates for reproducible
    parallel mapping. Python `apply` releases the GIL for Rust execution; callbacks re-enter Python.

    **Boolean logic.** `BoolExpr` is separate from arithmetic `Expr`. SAT encodes the formula
    with Tseitin variables and solves by conflict-driven clause learning (CDCL) with watched
    literals, first-UIP learning, and backjumping. A model is total on the original variables
    only. Unsatisfiable is `None`, distinct from the empty model `{}` of a true constant.
    `all_models` blocks projected models and returns at most the requested number; that is an
    output cap, not a SAT timeout. Explicit distributed CNF and DNF can grow exponentially.

    Exact two-level minimization uses Quine–McCluskey prime implicants and a Petrick cover,
    preferring fewer terms (SOP) or clauses (POS), then fewer literals. The exact minimization
    cap is eight variables. Above it, `simplify_logic` returns the input unchanged; truth-table
    `sop_form` and `pos_form` still return equivalent, not necessarily minimal, forms on specified
    rows. Table indices are binary assignments with the first variable at the most significant
    bit; don’t-cares can take either value. Duplicate variable names, out-of-range rows, overlap
    between minterms and don’t-cares, and tables wider than the machine word are rejected.

??? info "Full Python reference"

    Import expression types from [`symrs.core`](../../python/symrs/core.py), patterns and pipelines from [`symrs.simplification`](../../python/symrs/simplification.py), and propositional logic from [`symrs.logic`](../../python/symrs/logic.py). Relations are defined in [`symrs.formula`](../../python/symrs/formula.py).

    **Classes**

    | Class | Constructors | Properties & Methods |
    | --- | --- | --- |
    | `Expr` | `Expr(value)` | `.conditions`, `.atom_type`, `.name`; `.is_zero()`, `.without_conditions()`, `.free_symbols()`, `.subs(mapping)`, `.simplify(assumptions=None, *, full=False)`, `.expand()`; `.match(pattern, ...)`, `.match_all(pattern)`, `.replace(pattern, replacement, ...)`, `.replace_multiple(replacements, ...)`, `.replace_iter(pattern, replacement, ...)`; wildcard `.opt()`, `.req_type(atom_type)`, `.req_tag(tag)`, `.req_len(min_len, max_len=None)`, `.req_gt(value, cmp_any_atom=False)`. The operators `<`, `<=`, `>`, and `>=` build `Relational` objects, while `==` remains structural equality. |
    | `Symbol` | `Symbol(name, ...)` accepts optional assumptions, metadata, and hooks; also returned by `S` and `symbols`. | `.assumptions`; call `symbol(*args)` to construct an application with that head. |
    | `Formula` | Abstract; combine relations with `&`, `\|`, `~` or use the quantifier functions. | `.implies(other)`, `.iff(other)`, `.to_real_formula()`, `.to_smt_formula()`, `.decide()`, `.eliminate_quantifiers()`, `.solve(max_theory_checks=256)`. A formula is not a Python truth value. |
    | `Relational` | `Relational(lhs, rhs, op)`; also returned by comparison operators and the relation functions below. | `.lhs`, `.rhs`, `.op`; `.to_real_formula()`, `.to_smt_formula()`. |
    | `Eq` | `Eq(lhs, rhs=0)` | `.as_expr()` returns `lhs - rhs`; inherits the relation properties. |
    | `Assumptions` | `Assumptions()` | `.positive(expr)`, `.nonnegative(expr)`, `.negative(expr)`, `.nonpositive(expr)`, `.equal(left, right)`, `.not_equal(left, right)`, `.decide(predicate, left, right=None)`. |
    | `SymbolRegistry` | `SymbolRegistry(namespaces=None)` | `.default_namespace`, `.default_namespaces`; `.register(name, attributes=None, **flags)`, `.alias(alias, canonical)`, `.add_tag(name, tag)`, `.add_tags(name, tags)`, `.canonical_name(name)`, `.canonicalize(expression)`, `.attributes(name)`, `.has_tag(name, tag)`, `.set_default_namespace(namespace)`, `.add_default_namespace(namespace)`, `.clear_default_namespace()`, `.is_empty()`. |
    | `SymbolAttribute` | Named values such as `SymbolAttribute.Flat`, `SymbolAttribute.Symmetric`, and `SymbolAttribute.Antisymmetric`. | Supports `int(attribute)`; form sets with `SymbolAttributes`. |
    | `SymbolAttributes` | `SymbolAttributes(attributes=None)`, `.all()`, `.empty()` | `.contains(attribute)`, `.is_empty()`; supports iteration and set operations. |
    | `AtomType` | Named values `Add`, `Fn`, `Mul`, `Num`, `Pow`, `Var`. | Supports `int(atom_type)`; each value can be used as a wildcard type criterion. |
    | `Replacement` | `Replacement(pattern, replacement)` | `.pattern`, `.replacement`. |
    | `PatternRestriction` | `PatternRestriction.req_matches(callback)`; wildcard restriction methods also return this type. | Combine restrictions with `&`, `\|`, and `~`. |
    | `Transformer` (alias `T`) | `Transformer()`, `Transformer.seq(transformers)` | `.replace(pattern, replacement)`, `.replace_multiple(rules)`, `.expand()`, `.canonicalize(registry)`, `.then(next)`, `.repeat(max_iters=64)`, `.map_terms(body)`, `.if_then(condition, body)`, `.if_changed(on_changed)`, `.apply(expression, registry=None)`. Pipelines are also callable. |
    | `BoolExpr` | `BoolExpr.var(name)`, `.true_()`, `.false_()` | `.implies(consequent)`, `.equivalent(other)`, `.to_nnf()`, `.to_cnf()`, `.to_dnf()`, `.eval(assignment)` (may return `None` for a partial assignment); supports `&`, `\|`, `~`, and `^`. |

    **Module Functions**

    | Function | Purpose |
    | --- | --- |
    | `symbols(*names, **assumptions)`, `S(*names, eval=None, **options)` | Build one symbol or a tuple; `symbols` splits space- or comma-separated names. |
    | `E(value)`, `integer(value)`, `rational(numerator, denominator)` | Use `E` for ergonomic parsing (including implicit products) or construct an exact number. |
    | `parse(text, mode=ParseMode.Standard)`, `symrs.interop.parse_mathematica(text)`, `func(name, *args)` | Standard syntax requires explicit operators and accepts `^` or `**`. Use `ParseMode.Mathematica` for inputs like `Sin[x]` or `func` to construct a named application. |
    | `subs(expr, mapping)`, `simplify(expr, assumptions=None, *, full=False)` | Simultaneous substitution or exact simplification; `full=True` enables a wider, bounded search. |
    | `set_namespace(namespace)` | Change the calling thread’s default namespace and return its previous value. |
    | `timeout(seconds)`, `with_cancellation(token)` | Set a cooperative deadline that raises `TimeoutError`, or activate a `CancellationToken` and call `token.cancel()` to request cancellation. Both are thread-local context managers. |
    | `Ne(lhs, rhs=0)`, `Lt(lhs, rhs=0)`, `Le(lhs, rhs=0)`, `Gt(lhs, rhs=0)`, `Ge(lhs, rhs=0)` | Construct symbolic relations explicitly. |
    | `exists(var, body)`, `forall(var, body)` | Bind a real variable in a formula. |
    | `satisfiable(expr)`, `all_models(expr, limit=None)`, `is_tautology(expr)`, `is_equivalent(left, right)`, `entails(premise, conclusion)` | Decide propositional formulas or enumerate projected models. |
    | `simplify_logic(expr)`, `sop_form(variables, minterms, dont_cares=None)`, `pos_form(variables, minterms, dont_cares=None)` | Compute small minimum two-level forms or construct forms from truth-table rows. |

    `pi` is an exact `Expr`, not a symbol named `pi`. `oo` and `-oo` are signed limit targets, not expressions.

### Rust API

??? info "Rust types and operations"

    **Types & Methods**

    | Type | Constructors | Key Methods |
    | --- | --- | --- |
    | [`Expr`](../../crates/core/src/expr/mod.rs) | `Expr::integer(value)`, `Expr::rational(numerator, denominator)`, `Expr::symbol(name)`, `Expr::exact_constant(constant)`, `Expr::apply(name, args)`, `Expr::add(terms)`, `Expr::mul(factors)` | `.view()`, `.children()`, `.as_rational()`, `.as_symbol()`, `.is_zero()`, `.domain_conditions()`, `.with_domain_condition(condition)`, `.without_conditions()`, `.pow_i64(exponent)`, `.div(rhs)`. |
    | `ExprView` | Produced by `Expr::view`. | Match atoms, sums, products, powers, and function applications. |
    | `DomainCondition` | `DomainCondition::NonZero(expr)`, `DomainCondition::predicate(name, args)` | Match the enum to read the required condition. |
    | `Symbol` | `Symbol::new(name)` | `.name()`. |
    | `IntoSymbol` | Implemented for `Symbol`, `&Symbol`, `&str`, `String`, and `&String`. | `.into_symbol()`; lets methods such as `.diff("x")` take a name directly. |
    | [`ExprExt`](../../crates/symrs/src/expr_ext.rs) | Extension trait implemented for `Expr`; import `symrs::prelude::*`. | `.expand()`, `.diff(variable)`, `.simplify()`, `.simplify_full()`, `.subs(pairs)`, `.substitute(&replacements)`, `.compile(variables)`. |
    | [`SymbolRegistry`](../../crates/core/src/attributes/registry.rs) | `SymbolRegistry::new()` | `.register(name, attributes)`, `.alias(alias, canonical)`, `.add_tag(name, tag)`, `.canonical_name(name)`, `.attributes(name)`, `.has_tag(name, tag)`, `.set_default_namespace(namespace)`, `.add_default_namespace(namespace)`. |
    | `SymbolAttribute` | Enum variants such as `Flat`, `Symmetric`, and `Antisymmetric`. | `.as_str()`. |
    | `SymbolAttributes` | `SymbolAttributes::NONE`, `SymbolAttributes::ALL`, `SymbolAttributes::empty()` | `.contains(attribute)`, `.insert(attribute)`, `.remove(attribute)`, `.union(other)`, `.intersection(other)`, `.iter()`. |
    | [`Pattern`](../../crates/core/src/pattern/mod.rs) | Variants including `Literal`, `Node`, `Alt`, `SeqOne`, and `SeqZero`; `Pattern::opt_wildcard(...)`, `::opt_add_term(...)`, `::opt_mul_factor(...)`, `::opt_pow_exp(...)`. | `.has_extended_matching()`. |
    | `ExprHead` | Enum variants, e.g. `ExprHead::Function(name)`. | Use in a `Pattern::Node`. |
    | `MatchLimits` | `MatchLimits::default()` or a struct literal. | Fields `.max_states`, `.max_depth`. |
    | `MatchOptions` | `MatchOptions::default()` or a struct literal. | Bounds search by level and limits. |
    | [`LocatedMatch`](../../crates/core/src/pattern/walk.rs) | Returned by site matching. | `.expression()`, `.path()`, `.bindings()`, `.scalar(name)`, `.sequence(name)`, `.sign()`. |
    | [`Replacement`](../../crates/core/src/replacement.rs) | `Replacement::from_fn(...)`, `::node(...)`, `::binding_transform(...)`; a literal template can be converted from `Expr`. | Use in a `RewriteRuleSpec`. |
    | `RewriteRuleSpec` | `RewriteRuleSpec::new(pattern, replacement)` | `.with_condition(condition)`. |
    | [`RewriteRule`](../../crates/core/src/rewrite.rs) | Implement the trait for a local rewrite. | `.apply(expr)`. |
    | `AlgebraicRewrite` | `AlgebraicRewrite` or `AlgebraicRewrite::default()` | `.rewrite(expr, rule)`, `.simplify(expr, rules, max_passes)` apply algebraic-only guard policy. |
    | [`Transformer`](../../crates/core/src/transformer.rs) | `Transformer::new()`, `::expand()`, `::replace(...)`, `::replace_multiple(rules, options)`, `::canonicalize_attributes(registry)`, `::seq(transformers)`, `::repeat(body, max_iters)`, `::map_terms(body)`, `::if_then(predicate, body)`, `::if_changed(step, on_changed)`, `::break_chain()` | `.then(next)`, `.apply(expr, registry)`; `Transformer::hold(inner)` returns a `HeldTransformer`. |
    | `HeldTransformer` | `Transformer::hold(inner)` | `.on_binding(name)` creates a `Replacement` that transforms the captured value. |
    | `Predicate` | `Predicate::contains(...)`, `::matches(...)`, `::matches_with(...)`, `::custom(...)` | Use as a pipeline condition. |
    | [`BoolExpr`](../../crates/symrs/src/math/reasoning/logic/expr.rs) | `BoolExpr::var(name)`, enum variants for constants and connectives. | `.and(other)`, `.or(other)`, `.xor(other)`, `.negated()`, `.implies(other)`, `.equivalent(other)`, `.eval(assignment)`, `.free_vars()`, `.to_nnf()`, `.to_cnf()`, `.to_dnf()`, `.to_tseitin_cnf()`. |
    | `TseitinCnf` | Returned by `BoolExpr::to_tseitin_cnf`. | `.clauses()`, `.variable_count()`, `.original_variables()`, `.variable_id(name)`. |

    **Free Functions**

    | Function | Module & Purpose |
    | --- | --- |
    | `sym(name)`, `int(value)`, `rat(numerator, denominator)` | [`symrs::prelude`](../../crates/symrs/src/prelude.rs): exact symbols and numbers. |
    | `sin(argument)`, `cos(argument)`, `exp(argument)`, `ln(argument)`, `sqrt(argument)`, `pi()` | `symrs::prelude`: named applications accept an owned or borrowed `Expr`; `pi()` constructs the exact circle constant. |
    | `free_symbols(expr)`, `substitute(expr, replacements)` | [`symrs_core::traversal`](../../crates/core/src/traversal.rs): inspect symbols or substitute expression values. |
    | `canonicalize_attributes(...)` | `symrs_core::attributes`: apply structural head metadata. |
    | `match_pattern(...)`, `match_at_site(...)`, `match_all_iter(...)`, `find_all_matches(...)` | `symrs_core::pattern`: search for pattern matches, including locations and captures. |
    | `match_assignments(...)`, `match_conditional(...)`, `match_conditional_detailed(...)`, `match_modulo(...)` | [`symrs_core::conditional_matching`](../../crates/core/src/conditional_matching.rs): enumerate assignments and filter by binding predicate or caller-supplied equivalence. |
    | `replace_once(...)`, `replace_all(...)`, `replace_multiple(...)`, `replace_iter(...)` | `symrs_core::replacement`: replace one site, rewrite across sites, apply simultaneous rules, or enumerate single-site alternatives. |
    | `rewrite_bottom_up(...)`, `simplify(...)` | `symrs_core::rewrite`: run local rules bottom-up with explicit guard policy and budgets. |
    | `satisfiable(...)`, `all_models(...)`, `is_tautology(...)`, `is_contradiction(...)`, `is_equivalent(...)`, `entails(...)`, `simplify_logic(...)`, `sop_form(...)`, `pos_form(...)` | [`symrs::math::logic`](../../crates/symrs/src/math/reasoning/logic/mod.rs): decide propositional formulas or compute minimum two-level forms. |

??? info "Rust examples"

    Import the facade prelude for exact constructors and the `ExprExt` methods. Use `&Expr` in
    arithmetic to reuse operands. Integer powers and division remain fallible: cancelling `x / x`
    does not discard the nonzero condition. Substitution also rewrites that condition.

    ```rust
    use symrs::prelude::*;
    use symrs_core::DomainCondition;

    fn main() -> Result<(), Box<dyn std::error::Error>> {
        let [x, y] = [sym("x"), sym("y")];
        let x_symbol = Symbol::new("x");
        let expression = (&x + 1) * (&x - int(1)) + rat(1, 2)?;
        let expanded = expression.expand()?;
        assert_eq!(expanded, x.pow_i64(2)? - rat(1, 2)?);
        assert_eq!(expanded.diff("x")?, 2 * &x);
        assert_eq!(-&x + &x, int(0));
        assert_eq!(expanded.simplify()?.simplify_full(), expanded);

        let guarded = x.div(&x)?;
        assert_eq!(guarded.domain_conditions(), &[DomainCondition::NonZero(x.clone())]);
        assert_eq!(guarded.subs([(&x, &y)])?, y.div(&y)?);
        let guarded_zero = &guarded - 1;
        assert!(guarded_zero.is_zero());
        assert!(!guarded_zero.domain_conditions().is_empty());
        assert_eq!(guarded_zero.without_conditions(), int(0));

        let f = sin(&x);
        assert_eq!(f.diff("x")?, cos(&x));
        assert_eq!(f.subs([(&x, pi())])?, sin(pi()));
        assert_eq!(exp(&x).diff("x")?, exp(&x));
        assert_eq!(ln(&x), Expr::apply("log", [x.clone()]));
        assert_eq!(sqrt(&x), Expr::apply("sqrt", [x.clone()]));

        let variables = [x_symbol];
        assert!(guarded.compile(&variables).is_err());
        let program = expanded.compile(&variables)?;
        assert_eq!(program.eval_point_f64(&[2.0])?, 3.5);
        Ok(())
    }
    ```

    `compile` builds an optimized binary64 program, not an exact symbolic evaluator. It rejects
    expressions with domain conditions; see [Numerics & Code Generation](../compute/compiled_evaluation.md)
    for the checked instruction-program path.

    Apply a root-only pattern with an explicit search budget, then expand the replacement.

    ```rust
    use symrs::prelude::*;
    use symrs_core::{
        ExprHead, MatchLimits, MatchOptions, Pattern, RewriteRuleSpec, SymbolRegistry, Transformer,
    };

    fn main() -> Result<(), Box<dyn std::error::Error>> {
        let x = sym("x");
        let f_of_x = Expr::apply("f", [x.clone()]);
        let pattern = Pattern::Node {
            head: ExprHead::Function("f".to_owned()),
            args: vec![Pattern::Literal(x.clone())],
        };
        let rhs = (&x + 1).pow_i64(2)?;
        let rule = RewriteRuleSpec::new(pattern, rhs);
        let opts = MatchOptions {
            max_level: Some(0),
            limits: MatchLimits { max_states: 128, max_depth: 16 },
            ..MatchOptions::default()
        };
        let pipeline = Transformer::replace_multiple([rule], opts).then(Transformer::expand());
        let expected = x.pow_i64(2)? + 2 * &x + 1;
        assert_eq!(pipeline.apply(&f_of_x, &SymbolRegistry::new())?, expected);
        Ok(())
    }
    ```

### Tests, benchmarks, and demos

- **Core Rust tests:** `cargo test -p symrs-core`; see [expression guards](../../crates/core/src/expr/tests.rs),
  [registry canonicalization](../../crates/core/src/attributes/canonicalize.rs),
  [conditional matching](../../crates/core/tests/conditional_matching.rs) and [extended patterns](../../crates/core/src/pattern/advanced_tests.rs),
  [bottom-up rewrites](../../crates/core/src/rewrite.rs) and [replacement](../../crates/core/tests/replacement.rs),
  and [pipelines](../../crates/core/tests/transformer.rs).
- **Boolean oracles:** `cargo test -p symrs --test logic_sat`. The
  [integration suite](../../crates/symrs/tests/logic_sat.rs) compares SAT and projected models
  with brute-force assignments, and checks minimum costs against a complete small-cover oracle.
- **Python tests:** [pattern restrictions](../../python/tests/test_pattern_restrictions.py),
  [attributes and pipelines](../../python/tests/test_attributes_and_transformer.py),
  [assumptions](../../python/tests/test_assumptions.py), and [Boolean logic](../../python/tests/test_ntheory_and_logic.py).
- **External comparison and demo:** [the SymPy comparison script](../../scripts/bench_sympy_vs_symrs.py)
  checks explicit expansion against SymPy before timing it; it does not benchmark CDCL or
  pattern matching. The [runnable demo notebook](../../demos/symrs_demo.ipynb) includes Boolean
  queries, guarded wildcards, and antisymmetric attributes.
- **Related contracts:** [domain and rewriting](../semantics/DOMAIN_AND_REWRITING.md) and [real rational powers](../semantics/RADICAL_SEMANTICS.md).

[Documentation Index](../index.md)